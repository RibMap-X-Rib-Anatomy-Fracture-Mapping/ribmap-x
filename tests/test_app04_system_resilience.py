"""APP-04 system resilience, fault-injection, security, and abnormal-input tests."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    DeflatedExplicitVRLittleEndian,
    DigitalXRayImageStorageForPresentation,
    ExplicitVRLittleEndian,
    generate_uid,
)
from starlette.testclient import TestClient
from torch import nn

from ribmapx import __version__
from ribmapx.app.imaging import MAX_UPLOAD, InvalidFilm, decode
from ribmapx.app.inference import Pipeline
from ribmapx.app.server import create_app
from ribmapx.association.matcher import MatcherConfig
from ribmapx.pipeline.inference import RibMapXPipeline, load_frac04_config
from ribmapx.pipeline.inference import main as inference_cli_main
from ribmapx.pipeline.registry import resolve_device
from ribmapx.preprocessing.vindr import geometry, load_config
from ribmapx.uncertainty.abstention import AbstentionConfig

PHI_SENTINEL = "Synthetic^SecretPatient99"


def _make_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_dicom(
    arr: np.ndarray, *, transfer_syntax: str = ExplicitVRLittleEndian, **overrides
) -> bytes:
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = transfer_syntax
    meta.MediaStorageSOPClassUID = DigitalXRayImageStorageForPresentation
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientName = PHI_SENTINEL
    ds.Modality = "DX"
    ds.ViewPosition = "PA"
    ds.Rows, ds.Columns = arr.shape[:2]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, 0
    ds.PixelData = arr.astype(np.uint16).tobytes()
    for key, val in overrides.items():
        setattr(ds, key, val)
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


class _SimpleSeg(nn.Module):
    def __init__(self, shape_hw: tuple[int, int]) -> None:
        super().__init__()
        self.meta = geometry(shape_hw, (512, 512))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nh, nw = self.meta["resized_shape"]
        top, _, left, _ = self.meta["padding"]
        logits = torch.full((x.shape[0], 20, 512, 512), -6.0, device=x.device)
        logits[:, 5, top + nh // 4 : top + nh // 2, left + nw // 5 : left + nw // 2] = (
            6.0
        )
        return logits


class _SimpleDet(nn.Module):
    def __init__(self, shape_hw: tuple[int, int]) -> None:
        super().__init__()
        self.meta = geometry(shape_hw, (2048, 2048))

    def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        nh, nw = self.meta["resized_shape"]
        top, _, left, _ = self.meta["padding"]
        return [
            {
                "boxes": torch.tensor(
                    [
                        [
                            left + nw * 0.22,
                            top + nh * 0.28,
                            left + nw * 0.42,
                            top + nh * 0.44,
                        ]
                    ],
                    dtype=torch.float32,
                ),
                "scores": torch.tensor([0.81], dtype=torch.float32),
                "labels": torch.tensor([1], dtype=torch.int64),
            }
        ]


def _make_engine(
    seg: nn.Module | None = None,
    det: nn.Module | None = None,
) -> RibMapXPipeline:
    frac04 = load_frac04_config()
    seg_cfg = load_config("configs/segmentation/s1_finetune.yaml")
    return RibMapXPipeline(
        seg_model=seg,
        seg_config=seg_cfg,
        det_model=det,
        det_config={"model": {"input_size": 2048}},
        matcher_config=MatcherConfig.from_mapping(frac04["association"]),
        abstention_config=AbstentionConfig.from_mapping(frac04["abstention"]),
        device="cpu",
        seg_label="SEG-S1",
        det_label="F1-PROJECTED",
        seg_metadata={"name": "SEG-S1", "sha256": "a" * 64} if seg else None,
        det_metadata={"name": "F1-PROJECTED", "sha256": "b" * 64} if det else None,
    )


def test_corrupt_unsupported_and_oversized_inputs(tmp_path: Path) -> None:
    arr = np.linspace(0, 255, 64 * 80, dtype=np.uint8).reshape(64, 80)
    png_ok = _make_png(arr)

    # Unsupported formats via Pillow
    for fmt in ("GIF", "WEBP", "BMP", "TIFF"):
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format=fmt)
        with pytest.raises(InvalidFilm):
            decode(buf.getvalue())

    # Truncated/corrupt payloads including DICOM magic bytes
    for payload in (
        b"",
        b"%PDF-1.7\nfake pdf",
        b"plain text file",
        png_ok[: len(png_ok) // 2],
        b"\x00" * 128 + b"DICM" + b"truncated-garbage",
    ):
        with pytest.raises(InvalidFilm):
            decode(payload)

    # Deflated/compressed DICOM rejected
    deflated = _make_dicom(
        np.linspace(10, 2000, 64 * 64, dtype=np.uint16).reshape(64, 64),
        transfer_syntax=DeflatedExplicitVRLittleEndian,
    )
    with pytest.raises(InvalidFilm, match="không nén"):
        decode(deflated)

    # EXIF-rotated JPEG rejected
    exif = Image.Exif()
    exif[274] = 6
    exif_buf = io.BytesIO()
    Image.fromarray(arr).save(exif_buf, format="JPEG", exif=exif.tobytes())
    with pytest.raises(InvalidFilm, match="EXIF"):
        decode(exif_buf.getvalue())

    # Oversized dimensions (> 8192 px side, > 16 MP area, < 32 px side)
    too_wide = np.zeros((64, 8200), dtype=np.uint8)
    too_wide[0, 0] = 255
    too_many_px = np.zeros((4200, 4200), dtype=np.uint8)
    too_many_px[0, 0] = 255
    too_small = np.zeros((16, 64), dtype=np.uint8)
    too_small[0, 0] = 255
    for bad in (too_wide, too_many_px, too_small):
        with pytest.raises(InvalidFilm, match="32 px"):
            decode(_make_png(bad))

    # Streamed >32 MiB upload without Content-Length returns 413
    app = create_app(Pipeline.from_engine(_make_engine()), tmp_path / "absent")
    with TestClient(app, base_url="http://127.0.0.1") as client:

        def _huge_chunks():
            chunk = b"A" * (1024 * 1024)
            for _ in range(33):
                yield chunk

        resp = client.post(
            "/api/analyze",
            headers={"Content-Type": "application/octet-stream"},
            content=_huge_chunks(),
        )
        assert resp.status_code == 413

        # Declared Content-Length > MAX_UPLOAD returns 413
        resp2 = client.post(
            "/api/analyze",
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(MAX_UPLOAD + 10),
            },
            content=b"x",
        )
        assert resp2.status_code == 413


def test_gpu_errors_oom_and_branch_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shape = (96, 128)
    img_arr = np.linspace(10, 240, shape[0] * shape[1], dtype=np.uint8).reshape(shape)
    img_bytes = _make_png(img_arr)
    cleared = 0

    def _track_clear(_dev):
        nonlocal cleared
        cleared += 1

    monkeypatch.setattr(
        "ribmapx.pipeline.inference._clear_cuda_cache_on_error", _track_clear
    )

    class _CudaAssertSeg(nn.Module):
        def forward(self, x):
            raise RuntimeError("CUDA error: device-side assert triggered")

    class _CudaOomDet(nn.Module):
        def forward(self, images):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    # 1. Seg CUDA error isolates cleanly while detector returns no_rib_masks
    eng1 = _make_engine(seg=_CudaAssertSeg(), det=_SimpleDet(shape))
    out1 = eng1.run_inference(img_arr.astype(np.float32))
    assert out1["segmentation_status"] == "failed"
    assert out1["seg_error_code"] == "gpu_error"
    assert out1["detection_status"] == "ok"
    assert out1["det_error_code"] is None
    assert len(out1["associations"]) == 1
    assert out1["associations"][0]["reason"] == "no_rib_masks"
    assert cleared >= 1

    # 2. Det CUDA OOM isolates cleanly while seg succeeds with 20 masks
    eng2 = _make_engine(seg=_SimpleSeg(shape), det=_CudaOomDet())
    app2 = create_app(Pipeline.from_engine(eng2), tmp_path / "absent")
    with TestClient(app2, base_url="http://127.0.0.1") as client:
        resp = client.post(
            "/api/analyze",
            headers={"Content-Type": "application/octet-stream"},
            content=img_bytes,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["segmentation"] == "ok" and len(body["masks"]) == 20
        assert body["detection"] == "failed"
        assert body["detection_model"] is None
        assert body["associations"] == [] and body["boxes"] == []

    # 3. MemoryError during deferred native upscale degrades gracefully to no_rib_masks
    def _boom_upscale(*args, **kwargs):
        raise MemoryError("synthetic upscale OOM")

    monkeypatch.setattr(
        "ribmapx.pipeline.inference.restore_prob_mask_to_original", _boom_upscale
    )
    eng3 = _make_engine(seg=_SimpleSeg(shape), det=_SimpleDet(shape))
    out3 = eng3.run_inference(img_arr.astype(np.float32))
    assert out3["segmentation_status"] == "failed"
    assert out3["seg_error_code"] == "out_of_memory"
    assert out3["detection_status"] == "ok"
    assert out3["associations"][0]["reason"] == "no_rib_masks"


def test_http_oom_returns_503_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arr = np.linspace(10, 240, 64 * 80, dtype=np.uint8).reshape(64, 80)
    img_bytes = _make_png(arr)
    app = create_app(Pipeline.from_engine(_make_engine()), tmp_path / "absent")

    import ribmapx.app.server as server_mod

    orig_decode = server_mod.decode
    calls = 0

    def _flaky_decode(raw: bytes):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise MemoryError("simulated host RAM exhaustion")
        return orig_decode(raw)

    monkeypatch.setattr(server_mod, "decode", _flaky_decode)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        r1 = client.post(
            "/api/analyze",
            headers={"Content-Type": "application/octet-stream"},
            content=img_bytes,
        )
        assert r1.status_code == 503
        assert "bộ nhớ" in r1.json()["error"]
        assert PHI_SENTINEL not in r1.text

        # Recovery: next valid request succeeds cleanly
        r2 = client.post(
            "/api/analyze",
            headers={"Content-Type": "application/octet-stream"},
            content=img_bytes,
        )
        assert r2.status_code == 200


def test_health_status_security_headers_phi_and_concurrency(tmp_path: Path) -> None:
    shape = (64, 80)
    dcm_bytes = _make_dicom(
        np.linspace(100, 3000, shape[0] * shape[1], dtype=np.uint16).reshape(shape)
    )
    app = create_app(
        Pipeline.from_engine(
            _make_engine(seg=_SimpleSeg(shape), det=_SimpleDet(shape))
        ),
        tmp_path / "absent",
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json == {
            "status": "ok",
            "version": __version__,
            "segmentation_ready": True,
            "detection_ready": True,
            "device": "cpu",
            "detector_device": "cpu",
        }
        assert h.headers["cache-control"] == "no-store"
        assert h.headers["x-content-type-options"] == "nosniff"
        assert "default-src 'self'" in h.headers["content-security-policy"]

        st = client.get("/api/status").json()
        assert st["version"] == __version__

        r = client.post(
            "/api/analyze",
            headers={"Content-Type": "application/octet-stream"},
            content=dcm_bytes,
        )
        assert r.status_code == 200
        assert PHI_SENTINEL not in r.text

        # Verify invalid host/origin blocked
        assert (
            client.get("/api/health", headers={"Host": "evil.example"}).status_code
            == 400
        )
        assert (
            client.get(
                "/api/health", headers={"Origin": "https://evil.example"}
            ).status_code
            == 403
        )

    # Verify invalid devices rejected
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("mps")

    # Concurrency guard: verify 429 when busy lock is held
    async def _check_429() -> int:
        from httpx import ASGITransport, AsyncClient

        lock_holder = app
        # Access the route handler directly by locating closure lock
        analyze_route = next(r for r in lock_holder.routes if r.path == "/api/analyze")
        busy_lock = next(
            cell.cell_contents
            for cell in (analyze_route.endpoint.__closure__ or ())
            if isinstance(cell.cell_contents, asyncio.Lock)
        )
        async with busy_lock:
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://127.0.0.1"
            ) as ac:
                resp = await ac.post(
                    "/api/analyze",
                    headers={"Content-Type": "application/octet-stream"},
                    content=dcm_bytes,
                )
                return resp.status_code

    assert asyncio.run(_check_429()) == 429


def test_cli_explicit_image_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        RibMapXPipeline,
        "from_registry",
        classmethod(lambda cls, **kw: RibMapXPipeline(seg_model=None, det_model=None)),
    )
    img_path = tmp_path / "anon_blob.png"
    img_path.write_bytes(
        _make_png(np.linspace(0, 255, 64 * 80, dtype=np.uint8).reshape(64, 80))
    )
    out_path = tmp_path / "out.json"
    rc = inference_cli_main(
        [
            "--image",
            str(img_path),
            "--image-id",
            "STUDY-IMG-0042",
            "--seg-model",
            "none",
            "--det-model",
            "none",
            "--device",
            "cpu",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["image_id"] == "STUDY-IMG-0042"
    assert payload["seg_error_code"] is None and payload["det_error_code"] is None
