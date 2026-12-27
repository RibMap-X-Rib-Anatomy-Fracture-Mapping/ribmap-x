"""Unit, integration, parity and runtime-boundary tests for APP-01 inference engine."""

from __future__ import annotations

import base64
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
from ribmapx.pipeline.inference import (
    main as inference_cli_main,
)
from ribmapx.pipeline.registry import (
    compute_sha256,
    load_yaml_or_json,
    normalize_model_id,
    resolve_device,
    resolve_model_artifact,
    resolve_operating_threshold,
    verify_detection_release_dir,
    verify_seg_s0_metadata_files,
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
    """Emits clean R6 and overlapping R5/R6 inside valid content region for any aspect ratio."""

    def __init__(self, shape_hw: tuple[int, int]) -> None:
        super().__init__()
        self.meta = geometry(shape_hw, (512, 512))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nh, nw = self.meta["resized_shape"]
        top, _, left, _ = self.meta["padding"]
        logits = torch.full((x.shape[0], 20, 512, 512), -6.0, device=x.device)
        # Isolated R6 band (patient right = image left, upper-middle band)
        y1a, y1b = top + int(nh * 0.25), top + int(nh * 0.42)
        x1a, x1b = left + int(nw * 0.14), left + int(nw * 0.38)
        logits[:, 5, y1a:y1b, x1a:x1b] = 6.0
        # Overlapping R5 & R6 region (lower-middle band)
        y2a, y2b = top + int(nh * 0.58), top + int(nh * 0.78)
        x2a, x2b = left + int(nw * 0.18), left + int(nw * 0.44)
        logits[:, 4, y2a:y2b, x2a:x2b] = 6.0
        logits[:, 5, y2a:y2b, x2a:x2b] = 6.0
        return logits


class _DualFixtureDet(nn.Module):
    """Emits one unambiguous R6 hit and one ambiguous R5/R6 hit in 2048 letterbox space."""

    def __init__(self, shape_hw: tuple[int, int]) -> None:
        super().__init__()
        self.meta = geometry(shape_hw, (2048, 2048))

    def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        nh, nw = self.meta["resized_shape"]
        top, _, left, _ = self.meta["padding"]
        b1 = [
            left + nw * 0.18,
            top + nh * 0.28,
            left + nw * 0.34,
            top + nh * 0.39,
        ]
        b2 = [
            left + nw * 0.22,
            top + nh * 0.62,
            left + nw * 0.40,
            top + nh * 0.74,
        ]
        return [
            {
                "boxes": torch.tensor([b1, b2], dtype=torch.float32),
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


def _write_seg_release(
    folder: Path, *, experiment_id: str = "SEG-S1"
) -> tuple[Path, str]:
    folder.mkdir(parents=True, exist_ok=True)
    cfg_file = (
        "configs/segmentation/s0.yaml"
        if experiment_id == "SEG-S0"
        else "configs/segmentation/s1_finetune.yaml"
    )
    seg_cfg = load_config(cfg_file)
    w_path = folder / "model.safetensors"
    save_file({"weight": torch.zeros(2, 2)}, str(w_path))
    w_sha = compute_sha256(w_path)
    (folder / "config.json").write_text(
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
    (folder / "experiment.json").write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "run_id": f"{experiment_id}-42-001",
                "seed": 42,
                "real_split_sha256": SPLIT_SHA,
                "release_checkpoint": {"safetensors_sha256": w_sha},
            }
        ),
        encoding="utf-8",
    )
    return folder, w_sha


def _write_det_release(
    folder: Path, *, model_id: str = "F1-PROJECTED"
) -> tuple[Path, str]:
    folder.mkdir(parents=True, exist_ok=True)
    det_cfg = load_yaml_or_json("configs/detection/frac03.yaml")
    frac04 = load_frac04_config()
    det_entry = frac04["models"]["detection"][model_id]
    w_path = folder / "model.safetensors"
    save_file({"weight": torch.zeros(2, 2)}, str(w_path))
    w_sha = compute_sha256(w_path)

    cfg_path = folder / "config.json"
    cfg_path.write_text(json.dumps(det_cfg), encoding="utf-8")
    exp_path = folder / "experiment.json"
    exp_path.write_text(
        json.dumps(
            {
                "repo_id": det_entry["hf_repo"],
                "safetensors_sha256": w_sha,
                "source_checkpoint_sha256": det_entry["checkpoint_sha256"],
                "training": {"run_id": det_entry["run_id"]},
            }
        ),
        encoding="utf-8",
    )
    sums = [
        f"{compute_sha256(cfg_path)}  config.json",
        f"{compute_sha256(exp_path)}  experiment.json",
        f"{w_sha}  model.safetensors",
    ]
    (folder / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return folder, w_sha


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


def test_registry_aliases_thresholds_and_device_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    with pytest.raises(ValueError, match="Unsupported device type"):
        resolve_device("meta")
    with pytest.raises(ValueError, match="Unsupported device type"):
        resolve_device("mps")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")

    # Mock CUDA device count validation.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert resolve_device("cuda:0") == torch.device("cuda:0")
    with pytest.raises(RuntimeError, match="out of range"):
        resolve_device("cuda:2")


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


def test_read_radiograph_rejects_exif_alpha_and_supports_extensionless_dicom(
    tmp_path: Path,
) -> None:
    # 1. Extensionless DICOM detected via Part 10 magic bytes ("DICM").
    arr = np.linspace(100, 3000, 64 * 80, dtype=np.uint16).reshape(64, 80)
    dcm_raw = _make_dicom_bytes(arr)
    extless = tmp_path / "study_blob"
    extless.write_bytes(dcm_raw)
    np.testing.assert_array_equal(read_radiograph(extless), decode(dcm_raw).pixels)

    # 2. EXIF rotated JPEG (orientation tag 274 = 6) is rejected.
    exif = Image.Exif()
    exif[274] = 6
    rot_jpg = tmp_path / "rotated.jpg"
    Image.fromarray(np.full((48, 48), 120, dtype=np.uint8)).save(
        rot_jpg, format="JPEG", exif=exif.tobytes()
    )
    with pytest.raises(ValueError, match="EXIF-rotated"):
        read_radiograph(rot_jpg)

    # 3. Non-opaque LA PNG is rejected.
    la_png = tmp_path / "alpha.png"
    la = np.zeros((48, 48, 2), dtype=np.uint8)
    la[..., 0] = 128
    la[..., 1] = 100
    Image.fromarray(la, mode="LA").save(la_png, format="PNG")
    with pytest.raises(ValueError, match="transparency"):
        read_radiograph(la_png)


def test_registry_det_release_s0_metadata_and_hf_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Segmentation release dir: local repackaged SHA strips HF provenance.
    seg_dir, seg_sha = _write_seg_release(tmp_path / "seg_rel", experiment_id="SEG-S1")
    art = resolve_model_artifact(
        "segmentation", local_path=seg_dir, verify_registry_sha=False
    )
    assert art.model_id == "SEG-S1" and art.sha256 == seg_sha and art.source == "local"
    assert art.repo_id is None and art.revision is None
    assert art.to_metadata()["verification"] == "local_metadata"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_model_artifact(
            "segmentation", local_path=seg_dir, verify_registry_sha=True
        )

    # The official S0 local export is pinned separately from the Hub best.pt.
    s0_dir, s0_sha = _write_seg_release(tmp_path / "s0", experiment_id="SEG-S0")
    model = {"hf_filename": "best.pt", "hf_repo": "team/s0", "hf_revision": "a" * 40}
    registry = {"models": {"segmentation": {"SEG-S0": model}}}
    with pytest.raises(ValueError, match="No pinned safetensors_sha256"):
        resolve_model_artifact(
            "segmentation", local_path=s0_dir, frac04_config=registry
        )
    model["safetensors_sha256"] = s0_sha
    local = resolve_model_artifact(
        "segmentation", local_path=s0_dir, frac04_config=registry
    )
    assert local.to_metadata()["verification"] == "registry"
    assert local.repo_id is None and local.revision is None

    # 2. Standalone file requires explicit model_id (never silently falls back to F0).
    standalone = tmp_path / "standalone.safetensors"
    standalone.write_bytes(b"stub")
    with pytest.raises(ValueError, match="Specify detection model_id explicitly"):
        resolve_model_artifact("detection", local_path=standalone)

    # 3. Detector release dir full contract + source_checkpoint_sha256 + SHA256SUMS.
    det_dir, det_sha = _write_det_release(tmp_path / "det_rel", model_id="F1-PROJECTED")
    mid, run_id, _, dig = verify_detection_release_dir(det_dir)
    assert mid == "F1-PROJECTED" and dig == det_sha and "F1-PROJECTED" in run_id

    # Tampering model.box_nms in config.json is caught.
    bad_cfg_dir = tmp_path / "det_bad_cfg"
    _write_det_release(bad_cfg_dir, model_id="F0")
    cfg_data = json.loads((bad_cfg_dir / "config.json").read_text(encoding="utf-8"))
    cfg_data["model"]["box_nms"] = 0.99
    (bad_cfg_dir / "config.json").write_text(json.dumps(cfg_data), encoding="utf-8")
    with pytest.raises(ValueError, match="model.box_nms"):
        verify_detection_release_dir(bad_cfg_dir)

    # Missing required SHA256SUMS entry is caught (not silently ignored).
    bad_sums_dir = tmp_path / "det_bad_sums"
    _write_det_release(bad_sums_dir, model_id="F0")
    (bad_sums_dir / "SHA256SUMS").write_text(
        f"{compute_sha256(bad_sums_dir / 'config.json')}  config.json\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required entry"):
        verify_detection_release_dir(bad_sums_dir)

    # 4. HF download verifies config.json, experiment.json, SHA256SUMS, and canonical ID.
    fake_cfg = load_frac04_config()
    fake_cfg["models"]["detection"]["F1-PROJECTED"]["safetensors_sha256"] = det_sha
    downloaded_names: list[str] = []

    def _fake_det_download(**kwargs):
        downloaded_names.append(kwargs["filename"])
        return det_dir / kwargs["filename"]

    monkeypatch.setattr(
        "ribmapx.pipeline.registry._download_hf_file", _fake_det_download
    )
    hf_det = resolve_model_artifact("detection", "F1-PROJECTED", frac04_config=fake_cfg)
    assert hf_det.source == "huggingface" and hf_det.sha256 == det_sha
    assert set(downloaded_names) == {
        "model.safetensors",
        "config.json",
        "experiment.json",
        "SHA256SUMS",
    }

    # 5. SEG-S0 metadata verification (including malformed JSON type guards).
    s0_cfg_path = tmp_path / "resolved_config.yaml"
    s0_cfg_path.write_text(
        Path("configs/segmentation/s0.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    s0_meta_path = tmp_path / "run_metadata.json"
    s0_meta_path.write_text(
        json.dumps(
            {
                "experiment_id": "SEG-S0",
                "run_id": "SEG-S0-42-001",
                "seed": 42,
                "split_sha256": SPLIT_SHA,
                "checkpoint_sha256": {"best.pt": "a" * 64},
            }
        ),
        encoding="utf-8",
    )
    assert verify_seg_s0_metadata_files(s0_cfg_path, s0_meta_path, "a" * 64) == (
        "SEG-S0-42-001"
    )
    with pytest.raises(ValueError, match="best.pt SHA-256 mismatch"):
        verify_seg_s0_metadata_files(s0_cfg_path, s0_meta_path, "b" * 64)
    bad_meta_path = tmp_path / "run_metadata_null.json"
    bad_meta_path.write_text(
        json.dumps(
            {
                "experiment_id": "SEG-S0",
                "seed": 42,
                "split_sha256": SPLIT_SHA,
                "checkpoint_sha256": None,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="best.pt SHA-256 mismatch"):
        verify_seg_s0_metadata_files(s0_cfg_path, bad_meta_path, "a" * 64)


@pytest.mark.parametrize("status_code", [401, 403])
def test_hf_download_auth_error_translates_to_permission_error(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    import types

    class _FakeResp:
        def __init__(self, code: int) -> None:
            self.status_code = code

    class _FakeHttpErr(Exception):
        def __init__(self, code: int) -> None:
            super().__init__(f"HTTP {code}")
            self.response = _FakeResp(code)

    fake_hub = types.ModuleType("huggingface_hub")

    def _raise_auth(**kwargs):
        raise _FakeHttpErr(status_code)

    fake_hub.hf_hub_download = _raise_auth
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    with pytest.raises(PermissionError, match="Authentication required"):
        resolve_model_artifact("segmentation", "SEG-S1")


def test_p0_cross_branch_sha_isolation_local_seg_dir_still_verifies_det(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 regression: local seg release dir must NEVER disable SHA check on det branch."""
    seg_dir, _ = _write_seg_release(tmp_path / "local_seg_rel", experiment_id="SEG-S1")
    bad_det_pt = tmp_path / "tampered_det.pt"
    torch.save({"model": {}}, bad_det_pt)

    class _DummySeg(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2, 2))

    monkeypatch.setattr("ribmapx.pipeline.inference.build_model", _DummySeg)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Pipeline.local(
            release=seg_dir,
            detector=bad_det_pt,
            det_model="F1-PROJECTED",
            device="cpu",
        )


def test_memory_optimizations_and_zero_detection_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify native prob skip when det absent, 0-det centerline skip, and 0-alloc no_rib_masks."""
    frac04 = load_frac04_config()
    seg_cfg = load_config("configs/segmentation/s1_finetune.yaml")
    det_cfg = {"model": {"input_size": 2048}}
    img = np.linspace(0.0, 1.0, 120 * 160, dtype=np.float32).reshape(120, 160)

    # 1. Seg-only run skips restore_prob_mask_to_original completely.
    restore_calls = 0

    def _fail_if_called(*args, **kwargs):
        nonlocal restore_calls
        restore_calls += 1
        raise AssertionError("Should not allocate native (20, H, W) probs")

    monkeypatch.setattr(
        "ribmapx.pipeline.inference.restore_prob_mask_to_original", _fail_if_called
    )
    seg_only = RibMapXPipeline(
        seg_model=_DualFixtureSeg((120, 160)),
        seg_config=seg_cfg,
        det_model=None,
        det_config=det_cfg,
        matcher_config=MatcherConfig.from_mapping(frac04["association"]),
        abstention_config=AbstentionConfig.from_mapping(frac04["abstention"]),
    )
    out = seg_only.run_inference(img, return_unpadded_probs=True)
    assert out["segmentation_status"] == "ok" and restore_calls == 0
    assert "rib_probs" not in out and "unpadded_rib_probs" in out

    # 2. Dual-model run with 0 detections skips BOTH restore_prob_mask_to_original
    # and associate_detections (no native 20-channel allocation, no centerline scan).
    class _EmptyDet(nn.Module):
        def forward(self, images):
            return [
                {
                    "boxes": torch.empty((0, 4), dtype=torch.float32),
                    "scores": torch.empty((0,), dtype=torch.float32),
                    "labels": torch.empty((0,), dtype=torch.int64),
                }
            ]

    def _fail_assoc(*args, **kwargs):
        raise AssertionError("associate_detections must not run when 0 boxes detected")

    monkeypatch.setattr("ribmapx.pipeline.inference.associate_detections", _fail_assoc)
    dual_zero = RibMapXPipeline(
        seg_model=_DualFixtureSeg((120, 160)),
        seg_config=seg_cfg,
        det_model=_EmptyDet(),
        det_config=det_cfg,
        matcher_config=MatcherConfig.from_mapping(frac04["association"]),
        abstention_config=AbstentionConfig.from_mapping(frac04["abstention"]),
    )
    zero_out = dual_zero.run_inference(img, return_unpadded_probs=True)
    assert zero_out["segmentation_status"] == "ok"
    assert zero_out["detection_status"] == "ok"
    assert zero_out["associations"] == [] and restore_calls == 0

    # Placeholder "detector" label is filtered to None in app adapter.
    zero_pipe = Pipeline.from_engine(dual_zero)
    assert zero_pipe.detection_model is None
    zero_api = zero_pipe.analyze(decode(_make_png_bytes((img * 255).astype(np.uint8))))
    assert zero_api["detection"] == "ok" and zero_api["detection_model"] is None

    # 3. Det-only run uses zero-alloc associate_with_context without np.zeros((20, H, W)).
    det_only = RibMapXPipeline(
        seg_model=None,
        seg_config=seg_cfg,
        det_model=_DualFixtureDet((120, 160)),
        det_config=det_cfg,
        matcher_config=MatcherConfig.from_mapping(frac04["association"]),
        abstention_config=AbstentionConfig.from_mapping(frac04["abstention"]),
    )
    det_out = det_only.run_inference(img)
    assert det_out["segmentation_status"] == "unavailable"
    assert det_out["detection_status"] == "ok"
    assert len(det_out["associations"]) == 2
    assert all(a["reason"] == "no_rib_masks" for a in det_out["associations"])

    # 3. predict_image fails fast before running segmentation if det_model is None.
    with pytest.raises(RuntimeError, match="requires both"):
        seg_only.predict_image(img)

    # 4. Pipeline.analyze works cleanly even when seg_config is empty dict (no KeyError).
    empty_pipe = Pipeline.from_engine(RibMapXPipeline(seg_model=None, seg_config=None))
    film = decode(_make_png_bytes((img * 255).astype(np.uint8)))
    res = empty_pipe.analyze(film)
    assert res["segmentation"] == "unavailable" and res["segmentation_model"] is None


@pytest.mark.parametrize("shape_hw", [(240, 360), (360, 240)])
def test_equivalence_non_square_dicom_png_and_mask_parity(
    tmp_path: Path, shape_hw: tuple[int, int]
) -> None:
    """Verify exact equivalence on landscape & portrait images with letterbox padding."""
    h, w = shape_hw
    frac04 = load_frac04_config()
    seg_cfg = load_config("configs/segmentation/s1_finetune.yaml")
    det_cfg = {"model": {"input_size": 2048}}

    raw_img = np.linspace(100, 3900, h * w, dtype=np.uint16).reshape(h, w)
    dcm_bytes = _make_dicom_bytes(raw_img)
    png_bytes = _make_png_bytes((raw_img // 16).astype(np.uint8))

    dcm_file = tmp_path / f"dev_{h}x{w}.dcm"
    png_file = tmp_path / f"dev_{h}x{w}.png"
    dcm_file.write_bytes(dcm_bytes)
    png_file.write_bytes(png_bytes)

    engine = RibMapXPipeline(
        seg_model=_DualFixtureSeg(shape_hw),
        seg_config=seg_cfg,
        det_model=_DualFixtureDet(shape_hw),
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
        assert status["detector_info"]["score_mode"] == "default"
        assert status["device"] == "cpu" and status["detector_device"] == "cpu"

        for file_path, payload_bytes in ((dcm_file, dcm_bytes), (png_file, png_bytes)):
            research_pixels = read_radiograph(file_path)
            app_pixels = decode(payload_bytes).pixels
            np.testing.assert_array_equal(research_pixels, app_pixels)

            research_out = engine.predict_image(
                research_pixels,
                image_id=file_path.stem,
                score_threshold=0.50,
                use_abstention=True,
                return_probs=True,
            )

            resp = client.post(
                "/api/analyze",
                headers={"Content-Type": "application/octet-stream"},
                content=payload_bytes,
            )
            assert resp.status_code == 200
            body = resp.json()
            _assert_findings_js_contract(body)
            assert body["associations"] == research_out["associations"]
            assert body["associations"][0]["status"] == ASSIGNED_STATUS
            assert body["associations"][0]["rib_id"] == "R6"
            assert body["associations"][1]["status"] == UNDETERMINED_STATUS
            assert body["associations"][1]["reason"] == "ambiguous_overlap"

            # Pixel-level mask parity: restored HTTP display masks closely match native masks.
            lookup = body["restore"]
            for ch in (4, 5):
                small = (
                    np.asarray(
                        Image.open(io.BytesIO(base64.b64decode(body["masks"][ch])))
                    )
                    > 0
                )
                http_native = small[np.ix_(lookup["y"], lookup["x"])]
                research_native = research_out["rib_probs"][ch] >= 0.50
                inter = np.count_nonzero(http_native & research_native)
                union = np.count_nonzero(http_native | research_native)
                assert union > 0 and (inter / union) >= 0.95


def test_http_detector_failure_branch_isolation(tmp_path: Path) -> None:
    class _BrokenDet(nn.Module):
        def forward(self, images):
            raise RuntimeError("synthetic detector crash")

    frac04 = load_frac04_config()
    seg_cfg = load_config("configs/segmentation/s1_finetune.yaml")
    engine = RibMapXPipeline(
        seg_model=_DualFixtureSeg((120, 160)),
        seg_config=seg_cfg,
        det_model=_BrokenDet(),
        det_config={"model": {"input_size": 2048}},
        matcher_config=MatcherConfig.from_mapping(frac04["association"]),
        abstention_config=AbstentionConfig.from_mapping(frac04["abstention"]),
        seg_label="SEG-S1",
        det_label="F1-PROJECTED",
        seg_metadata={"name": "SEG-S1", "sha256": "a" * 64},
        det_metadata={"name": "F1-PROJECTED", "sha256": "b" * 64},
    )
    app = create_app(Pipeline.from_engine(engine), tmp_path / "absent")
    img_bytes = _make_png_bytes(
        np.linspace(0, 255, 120 * 160, dtype=np.uint8).reshape(120, 160)
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        resp = client.post(
            "/api/analyze",
            headers={"Content-Type": "application/octet-stream"},
            content=img_bytes,
        )
        assert resp.status_code == 200
        body = resp.json()
        _assert_findings_js_contract(body)
        assert body["segmentation"] == "ok" and body["segmentation_model"] == "SEG-S1"
        assert body["detection"] == "failed"
        assert body["detection_model"] is None and body["detector_sha256"] is None
        assert body["associations"] == [] and body["boxes"] == []


def test_viewer_and_inference_cli_routing(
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

    # 2. Explicit --release dir preserves check_viewer.py behavior (no detector).
    rel = tmp_path / "rel"
    rel.mkdir()
    args = viewer_cli.build_parser().parse_args(
        ["--release", str(rel), "--device", "cpu"]
    )
    viewer_cli.resolve_startup_pipeline(args)
    assert calls[-1]["seg_path"] == rel and calls[-1]["det_model"] is None
    assert calls[-1]["verify_seg_registry_sha"] is False
    assert calls[-1]["verify_det_registry_sha"] is True

    # 3. --seg-checkpoint file does NOT disable detector AND keeps SHA verification ON.
    ckpt = tmp_path / "s1.pt"
    ckpt.write_bytes(b"x")
    args = viewer_cli.build_parser().parse_args(
        ["--seg-checkpoint", str(ckpt), "--seg-model", "SEG-S1", "--device", "cpu"]
    )
    viewer_cli.resolve_startup_pipeline(args)
    assert calls[-1]["seg_path"] == ckpt and calls[-1]["det_model"] == "F1-PROJECTED"
    assert calls[-1]["verify_seg_registry_sha"] is True
    assert calls[-1]["verify_det_registry_sha"] is True

    # 4. Default startup with DEFAULT_RELEASE present still verifies det HF SHA!
    monkeypatch.setattr(viewer_cli, "DEFAULT_RELEASE", rel)
    args = viewer_cli.build_parser().parse_args(["--device", "cpu"])
    viewer_cli.resolve_startup_pipeline(args)
    assert calls[-1]["seg_path"] == rel and calls[-1]["det_model"] == "F1-PROJECTED"
    assert calls[-1]["verify_seg_registry_sha"] is False
    assert calls[-1]["verify_det_registry_sha"] is True

    # 5. Unified inference CLI main(): --seg-model none ignores --seg-path, emits JSON.
    cli_calls: list[dict] = []

    def _fake_engine_registry(**kwargs):
        cli_calls.append(kwargs)
        return RibMapXPipeline(seg_model=None, det_model=None, device="cpu")

    monkeypatch.setattr(
        RibMapXPipeline,
        "from_registry",
        classmethod(lambda cls, **kw: _fake_engine_registry(**kw)),
    )
    img_path = tmp_path / "cli_case.png"
    img_path.write_bytes(
        _make_png_bytes(np.linspace(0, 255, 64 * 80, dtype=np.uint8).reshape(64, 80))
    )
    out_json = tmp_path / "cli_out.json"
    rc = inference_cli_main(
        [
            "--image",
            str(img_path),
            "--seg-model",
            "none",
            "--seg-path",
            str(rel),
            "--det-model",
            "none",
            "--device",
            "cpu",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert cli_calls[-1]["seg_model"] is None and cli_calls[-1]["seg_path"] is None
    assert cli_calls[-1]["det_model"] is None and cli_calls[-1]["det_path"] is None
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["original_shape_hw"] == [64, 80] and "seg_metadata" in saved


def test_runtime_imports_stay_isolated_from_training_drr_eval_and_onnx() -> None:
    """Verify runtime inference/backend imports do not pull training, DRR, eval, scipy, or ONNX."""
    code = (
        "import sys; "
        "import ribmapx.pipeline.inference; "
        "import ribmapx.pipeline.registry; "
        "import ribmapx.app.inference; "
        "import ribmapx.app.server; "
        "forbidden = ["
        "'nibabel', 'scipy', 'onnxruntime', 'pytorch_lightning', 'monai', 'matplotlib', "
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
