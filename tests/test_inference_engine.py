"""Unit, integration, parity and runtime-boundary tests for APP-01 inference engine."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    DigitalXRayImageStorageForPresentation,
    ExplicitVRLittleEndian,
    generate_uid,
)
from safetensors.torch import save_file
from starlette.testclient import TestClient
from torch import nn

from ribmapx.app.imaging import decode
from ribmapx.app.inference import SPLIT_SHA, Pipeline
from ribmapx.app.server import create_app
from ribmapx.association.matcher import MatcherConfig
from ribmapx.pipeline.inference import (
    RibMapXPipeline,
    load_frac04_config,
    prepare_seg_image,
    read_radiograph,
)
from ribmapx.pipeline.registry import (
    compute_sha256,
    normalize_model_id,
    resolve_device,
    resolve_model_artifact,
    resolve_operating_threshold,
)
from ribmapx.preprocessing.vindr import (
    LABELS,
    geometry,
    image_tensor,
    load_config,
    prepare_grayscale,
)
from ribmapx.uncertainty.abstention import (
    ASSIGNED_STATUS,
    UNDETERMINED_STATUS,
    AbstentionConfig,
)


class _DualFixtureSeg(nn.Module):
    """Emits clean R6 and overlapping R5/R6 in 512x512 letterbox space."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.full((x.shape[0], 20, 512, 512), -6.0, device=x.device)
        # Isolated R6 band (patient right = image left)
        logits[:, 5, 190:240, 70:170] = 6.0
        # Overlapping R5 & R6 region further right
        logits[:, 4, 290:350, 90:190] = 6.0
        logits[:, 5, 290:350, 90:190] = 6.0
        return logits


class _DualFixtureDet(nn.Module):
    """Emits one unambiguous R6 hit and one ambiguous R5/R6 hit in 2048 space."""

    def __init__(self, shape_hw: tuple[int, int]) -> None:
        super().__init__()
        self.meta = geometry(shape_hw, (2048, 2048))

    def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        nh, nw = self.meta["resized_shape"]
        top, _, left, _ = self.meta["padding"]
        # Map 512-space centers onto 2048 letterbox coordinates (exact same aspect ratio).
        scale = nh / 512.0 if nh == nw else 2048.0 / 512.0
        b1 = [75 * scale, 195 * scale, 145 * scale, 235 * scale]
        b2 = [100 * scale, 298 * scale, 175 * scale, 342 * scale]
        # Clamp inside valid content area so native coordinates remain strictly in-bounds.
        boxes = [
            [
                max(left + 1.0, b[0]),
                max(top + 1.0, b[1]),
                min(left + nw - 1.0, b[2]),
                min(top + nh - 1.0, b[3]),
            ]
            for b in (b1, b2)
        ]
        return [
            {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "scores": torch.tensor([0.84, 0.67], dtype=torch.float32),
                "labels": torch.tensor([1, 1], dtype=torch.int64),
            }
        ]


def _make_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_dicom_bytes(arr: np.ndarray) -> bytes:
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = DigitalXRayImageStorageForPresentation
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "DX"
    ds.ViewPosition = "PA"
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, 0
    ds.PixelData = arr.astype(np.uint16).tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def _assert_findings_js_contract(payload: dict) -> None:
    """Mirror frontend src/ribmapx/app/static/findings.js validation rules."""
    h, w = payload["height"], payload["width"]
    assert payload["original_shape_hw"] == [h, w]
    assert payload["detection"] in {"ok", "illustration", "unavailable", "failed"}
    assert payload["sample"] == (payload["detection"] == "illustration")
    assocs = payload.get("associations")
    boxes = payload.get("boxes")
    assert assocs is None or isinstance(assocs, list)
    assert boxes is None or isinstance(boxes, list)
    if payload["detection"] == "ok":
        assert assocs is not None or boxes is not None
    if assocs:
        assert payload["detection"] == "ok" and not boxes
        for a in assocs:
            assert a["status"] in {ASSIGNED_STATUS, UNDETERMINED_STATUS}
            if a["status"] == ASSIGNED_STATUS:
                assert a["rib_id"] in LABELS
                assert any(c["rib_id"] == a["rib_id"] for c in a["rib_candidates"])
            else:
                assert a["rib_id"] is None
            x1, y1, x2, y2 = a["bbox_xyxy"]
            assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
            assert 0.0 <= a["det_score"] <= 1.0


def test_registry_aliases_thresholds_and_device_validation() -> None:
    assert normalize_model_id("segmentation", "s1") == "SEG-S1"
    assert normalize_model_id("segmentation", "SEG-S0") == "SEG-S0"
    assert normalize_model_id("detection", "DET-F1-PROJECTED") == "F1-PROJECTED"
    assert normalize_model_id("detection", "f1") == "F1-PROJECTED"
    assert normalize_model_id("detection", "DET-F0") == "F0"
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_model_id("detection", "YOLO-X")

    assert resolve_operating_threshold("F0", "default") == pytest.approx(0.50)
    assert resolve_operating_threshold("F1-PROJECTED", "default") == pytest.approx(0.50)
    assert resolve_operating_threshold("F0", "val_fp_0.5") == pytest.approx(
        0.40163135528564453
    )
    assert resolve_operating_threshold("F1-PROJECTED", "val_fp_0.5") == pytest.approx(
        0.20162290334701538
    )
    with pytest.raises(ValueError, match="Unsupported score_mode"):
        resolve_operating_threshold("F1-PROJECTED", "custom_0.3")

    assert resolve_device("cpu") == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cpu", "cuda"}
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")


def test_prepare_seg_image_exact_parity_with_vindr_preprocessing() -> None:
    seg_cfg = load_config("configs/segmentation/s1_finetune.yaml")
    rng = np.random.default_rng(42)
    for shape in ((256, 384), (384, 256), (512, 512)):
        img = (rng.random(shape) * 4095.0).astype(np.float32)
        t_pipe, meta_pipe = prepare_seg_image(img, seg_cfg)
        gray_ref, meta_ref = prepare_grayscale(img, seg_cfg)
        t_ref = image_tensor(gray_ref, seg_cfg)
        assert meta_pipe == meta_ref
        torch.testing.assert_close(t_pipe, t_ref, rtol=0, atol=0)


def test_registry_hf_download_and_release_dir_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seg_cfg = load_config("configs/segmentation/s1_finetune.yaml")
    rel_dir = tmp_path / "seg_release"
    rel_dir.mkdir()
    w_path = rel_dir / "model.safetensors"
    save_file({"weight": torch.zeros(2, 2)}, str(w_path))
    w_sha = compute_sha256(w_path)
    (rel_dir / "config.json").write_text(
        json.dumps(
            {
                "architecture": "unetplusplus",
                "encoder": "efficientnet-b0",
                "in_channels": 3,
                "num_classes": 20,
                "label_order": list(LABELS),
                "output": "logits",
                "activation_for_inference": "sigmoid",
                "threshold": 0.5,
                "input_size": [512, 512],
                "preprocessing": seg_cfg["preprocessing"],
                "multi_label": True,
                "softmax_used": False,
                "weights_file": "model.safetensors",
            }
        ),
        encoding="utf-8",
    )
    (rel_dir / "experiment.json").write_text(
        json.dumps(
            {
                "experiment_id": "SEG-S1",
                "run_id": "SEG-S1-42-001",
                "seed": 42,
                "real_split_sha256": SPLIT_SHA,
                "release_checkpoint": {"safetensors_sha256": w_sha},
            }
        ),
        encoding="utf-8",
    )

    # Local directory passes metadata + local sha when verify_registry_sha=False,
    # and fails closed against pinned HF registry sha when verify_registry_sha=True.
    art = resolve_model_artifact(
        "segmentation", local_path=rel_dir, verify_registry_sha=False
    )
    assert art.model_id == "SEG-S1" and art.sha256 == w_sha and art.source == "local"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_model_artifact(
            "segmentation", local_path=rel_dir, verify_registry_sha=True
        )

    # Mock HF download with matching pinned config -> succeeds and verifies metadata.
    fake_cfg = load_frac04_config()
    fake_cfg["models"]["segmentation"]["SEG-S1"]["safetensors_sha256"] = w_sha

    def _fake_download(**kwargs):
        return rel_dir / kwargs["filename"]

    monkeypatch.setattr("ribmapx.pipeline.registry._download_hf_file", _fake_download)
    hf_art = resolve_model_artifact(
        "segmentation", "SEG-S1", frac04_config=fake_cfg, verify_registry_sha=True
    )
    assert hf_art.source == "huggingface" and hf_art.sha256 == w_sha

    # 401/403 from HF raises clear PermissionError.
    def _unauth(**kwargs):
        raise PermissionError("Authentication required for private Hugging Face repo")

    monkeypatch.setattr("ribmapx.pipeline.registry._download_hf_file", _unauth)
    with pytest.raises(PermissionError, match="Authentication required"):
        resolve_model_artifact("segmentation", "SEG-S1", frac04_config=fake_cfg)


def test_equivalence_between_research_pipeline_and_http_api(tmp_path: Path) -> None:
    """Verify exact equivalence between FRAC-04 RibMapXPipeline and APP-01 /api/analyze."""
    frac04 = load_frac04_config()
    seg_cfg = load_config("configs/segmentation/s1_finetune.yaml")
    det_cfg = {"model": {"input_size": 2048}}

    # Build both a 16-bit MONOCHROME1 DICOM and a PNG radiograph.
    raw_img = np.linspace(100, 3900, 300 * 300, dtype=np.uint16).reshape(300, 300)
    dcm_bytes = _make_dicom_bytes(raw_img)
    png_bytes = _make_png_bytes((raw_img // 16).astype(np.uint8))

    dcm_file = tmp_path / "dev_case.dcm"
    png_file = tmp_path / "dev_case.png"
    dcm_file.write_bytes(dcm_bytes)
    png_file.write_bytes(png_bytes)

    engine = RibMapXPipeline(
        seg_model=_DualFixtureSeg(),
        seg_config=seg_cfg,
        det_model=_DualFixtureDet((300, 300)),
        det_config=det_cfg,
        matcher_config=MatcherConfig.from_mapping(frac04["association"]),
        abstention_config=AbstentionConfig.from_mapping(frac04["abstention"]),
        device="cpu",
        seg_label="SEG-S1",
        det_label="F1-PROJECTED",
        seg_metadata={"name": "SEG-S1", "run": "SEG-S1-42-001", "sha256": "a" * 64},
        det_metadata={
            "name": "F1-PROJECTED",
            "run": "XRAYDAR-DET-F1-PROJECTED-42-001",
            "sha256": "b" * 64,
            "score_threshold": 0.50,
            "score_mode": "default",
        },
        default_score_threshold=0.50,
    )
    app = create_app(Pipeline.from_engine(engine), tmp_path / "absent")

    with TestClient(app, base_url="http://127.0.0.1") as client:
        status = client.get("/api/status").json()
        assert status["segmentation"]["name"] == "SEG-S1"
        assert status["detection_model"] == "F1-PROJECTED"
        assert status["detector"] == "b" * 64
        assert status["detector_info"]["score_threshold"] == 0.50
        assert status["device"] == "cpu" and status["detector_device"] == "cpu"

        for file_path, payload_bytes in ((dcm_file, dcm_bytes), (png_file, png_bytes)):
            # 1. Research pipeline via read_radiograph -> predict_image
            research_pixels = read_radiograph(file_path)
            app_pixels = decode(payload_bytes).pixels
            np.testing.assert_array_equal(research_pixels, app_pixels)

            research_out = engine.predict_image(
                research_pixels,
                image_id=file_path.stem,
                score_threshold=0.50,
                use_abstention=True,
            )

            # 2. HTTP /api/analyze
            resp = client.post(
                "/api/analyze",
                headers={"Content-Type": "application/octet-stream"},
                content=payload_bytes,
            )
            assert resp.status_code == 200
            body = resp.json()
            _assert_findings_js_contract(body)

            assert body["segmentation"] == "ok" and body["detection"] == "ok"
            assert body["segmentation_model"] == "SEG-S1"
            assert body["detection_model"] == "F1-PROJECTED"
            assert body["detector_sha256"] == "b" * 64
            assert body["boxes"] == []
            assert body["associations"] == research_out["associations"]
            assert len(body["associations"]) == 2
            assert body["associations"][0]["status"] == ASSIGNED_STATUS
            assert body["associations"][0]["rib_id"] == "R6"
            assert body["associations"][1]["status"] == UNDETERMINED_STATUS
            assert body["associations"][1]["rib_id"] is None
            assert body["associations"][1]["reason"] == "ambiguous_overlap"
            assert body["inference_ms"] is not None and body["inference_ms"] >= 0


def test_viewer_cli_startup_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.viewer as viewer_cli

    calls: list[dict] = []

    def _fake_from_registry(**kwargs):
        calls.append(kwargs)
        return Pipeline.local()

    monkeypatch.setattr(
        Pipeline,
        "from_registry",
        classmethod(lambda cls, **kw: _fake_from_registry(**kw)),
    )

    # 1. Viewer-only (--no-seg --no-det) does not hit registry.
    args = viewer_cli.build_parser().parse_args(
        ["--no-seg", "--no-det", "--device", "cpu"]
    )
    pipe = viewer_cli.resolve_startup_pipeline(args)
    assert pipe.model is None and pipe.det_model is None and not calls

    # 2. Explicit --release preserves check_viewer.py behavior (no detector unless requested).
    rel = tmp_path / "rel"
    rel.mkdir()
    args = viewer_cli.build_parser().parse_args(
        ["--release", str(rel), "--device", "cpu"]
    )
    viewer_cli.resolve_startup_pipeline(args)
    assert calls[-1]["seg_path"] == rel and calls[-1]["det_model"] is None

    # 3. Default startup loads SEG-S1 + F1-PROJECTED with locked score_mode.
    monkeypatch.setattr(viewer_cli, "DEFAULT_RELEASE", tmp_path / "missing_default")
    args = viewer_cli.build_parser().parse_args(
        ["--score-mode", "val_fp_0.5", "--device", "cpu"]
    )
    viewer_cli.resolve_startup_pipeline(args)
    assert calls[-1]["seg_model"] == "SEG-S1"
    assert calls[-1]["det_model"] == "F1-PROJECTED"
    assert calls[-1]["score_mode"] == "val_fp_0.5"


def test_runtime_imports_stay_isolated_from_training_drr_and_onnx() -> None:
    """Verify runtime inference/backend imports do not pull training, DRR, eval, or ONNX modules."""
    code = (
        "import sys; "
        "import ribmapx.pipeline.inference; "
        "import ribmapx.pipeline.registry; "
        "import ribmapx.app.inference; "
        "import ribmapx.app.server; "
        "forbidden = ["
        "'nibabel', 'onnxruntime', 'pytorch_lightning', 'monai', 'matplotlib', "
        "'pandas', 'albumentations', 'ribmapx.drr', 'ribmapx.evaluation', "
        "'ribmapx.segmentation.trainer', 'ribmapx.detection.trainer'"
        "]; "
        "loaded = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not loaded, f'Forbidden runtime imports pulled in: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
