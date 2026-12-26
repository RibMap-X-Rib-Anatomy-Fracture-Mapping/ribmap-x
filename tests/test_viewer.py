"""Viewer boundary tests. Generated pixels and stub inference only."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import (
    DigitalXRayImageStorageForPresentation,
    ExplicitVRLittleEndian,
    generate_uid,
)

from ribmapx.app.display import spacing
from ribmapx.app.imaging import MAX_UPLOAD, InvalidFilm, decode, sample_bytes
from ribmapx.app.inference import (
    SPLIT_SHA,
    Pipeline,
    load_release,
    restore_indices,
)
from ribmapx.app.pacs import Archive
from ribmapx.preprocessing.vindr import LABELS, geometry, preprocess

IMAGE = np.arange(48 * 97, dtype=np.uint16).reshape(48, 97)
PRIVATE = "Synthetic^NotForDisplay"


def dicom(**overrides: object) -> bytes:
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = DigitalXRayImageStorageForPresentation
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientName = PRIVATE
    ds.Modality = "DX"
    ds.ViewPosition = "PA"
    ds.Rows, ds.Columns = IMAGE.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope, ds.RescaleIntercept = 2, -10
    ds.PixelData = IMAGE.tobytes()
    for name, value in overrides.items():
        setattr(ds, name, value)
    with io.BytesIO() as buf:
        ds.save_as(buf, enforce_file_format=True)
        return buf.getvalue()


def raster(pixels: np.ndarray = IMAGE, fmt: str = "PNG") -> bytes:
    with io.BytesIO() as buf:
        Image.fromarray(pixels).save(buf, format=fmt)
        return buf.getvalue()


def test_input_formats_and_tone_order() -> None:
    film = decode(dicom())
    assert film.format == "DICOM" and film.view == "PA"
    np.testing.assert_array_equal(
        film.pixels, (IMAGE.max() - IMAGE).astype(np.float32) * 2 - 10
    )
    np.testing.assert_array_equal(decode(raster()).pixels, IMAGE)
    assert decode(raster(IMAGE.astype(np.uint8), "JPEG")).view is None


@pytest.mark.parametrize("kind", ["LINEAR", "LINEAR_EXACT", "SIGMOID"])
def test_signed_windowing_preserves_model_input(kind: str) -> None:
    signed = IMAGE.astype(np.int16) - 2300
    raw = {
        "PixelRepresentation": 1,
        "PixelData": signed.tobytes(),
        "RescaleSlope": 0.125,
    }
    film = decode(
        dicom(
            **raw, WindowCenter=[-0.5, 20], WindowWidth=[20, 140], VOILUTFunction=kind
        )
    )
    np.testing.assert_array_equal(film.pixels, decode(dicom(**raw)).pixels)
    display = film.display
    assert display and display["inverse"] and PRIVATE not in json.dumps(display)
    assert display["presets"] == [
        {"kind": kind, "center": -0.5, "width": 20},
        {"kind": kind, "center": 20, "width": 140},
    ]
    indices = np.frombuffer(base64.b64decode(display["indices"]), dtype="<u2")
    values = np.frombuffer(base64.b64decode(display["values"]), dtype="<f8")
    np.testing.assert_array_equal(
        values[indices].reshape(signed.shape), signed * 0.125 - 10
    )


def test_voi_lut_table_and_unsupported_voi() -> None:
    lut = Dataset()
    lut.LUTDescriptor = [4, 0, 16]
    lut.LUTData = np.array([0, 21845, 43690, 65535], dtype="<u2").tobytes()
    result = decode(dicom(RescaleSlope=1, RescaleIntercept=0, VOILUTSequence=[lut]))
    assert result.display
    table = result.display["presets"][0]
    assert table["kind"] == "LUT"
    assert base64.b64decode(table["levels"])[:5] == bytes([0, 85, 170, 255, 255])
    lut.LUTDescriptor = [300, 0, 8]
    lut.LUTData = np.arange(300, dtype="<u2").clip(0, 255).tobytes()
    result = decode(dicom(RescaleSlope=1, RescaleIntercept=0, VOILUTSequence=[lut]))
    assert result.display
    table = result.display["presets"][0]
    assert base64.b64decode(table["levels"])[256:] == bytes([255]) * (IMAGE.size - 256)
    for options in (
        {"WindowCenter": 12, "WindowWidth": 0},
        {"WindowCenter": 1},
        {"PresentationLUTShape": "IDENTITY"},
        {"WindowCenter": 1, "WindowWidth": 4, "VOILUTFunction": "UNSUPPORTED"},
    ):
        with pytest.raises(InvalidFilm):
            decode(dicom(**options))


@pytest.mark.parametrize(
    ("patient", "detector", "kind", "expected"),
    [
        (None, [0.3, 0.4], None, None),
        ([0.2, 0.4], None, None, None),
        ([0.2, 0.4], [0.2, 0.4], None, None),
        ([0.2, 0.4], [0.3, 0.6], None, "CORRECTED"),
        ([0.2, 0.4], None, "FIDUCIAL", "FIDUCIAL"),
        ([0.2, 0.4], None, "GEOMETRY", "GEOMETRY"),
        ([0, 0.4], None, "GEOMETRY", None),
        ([0.2, 0.4], None, "UNKNOWN", None),
    ],
)
def test_do_not_assume_patient_mm(patient, detector, kind, expected) -> None:
    ds = Dataset()
    ds.PixelSpacing = patient
    ds.ImagerPixelSpacing = detector
    ds.PixelSpacingCalibrationType = kind
    result = spacing(ds)
    assert result["source"] == expected
    if expected:
        assert result["pitch"] == patient


def test_reference_has_no_model_or_personal_data(tmp_path: Path) -> None:
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from ribmapx.app.server import create_app

    with TestClient(
        create_app(Pipeline.local(), tmp_path / "absent"), base_url="http://127.0.0.1"
    ) as client:
        result = client.post(
            "/api/reference",
            headers={"Content-Type": "application/octet-stream"},
            content=dicom(),
        )
        assert result.status_code == 200 and PRIVATE not in result.text
        assert set(result.json()) == {
            "image",
            "format",
            "height",
            "width",
            "view",
            "display",
        }
        assert client.get("/api/status").json()["pacs"] is False
        assert client.post("/api/pacs/search", json={"query": "X"}).status_code == 404


@pytest.mark.parametrize(
    "url",
    [
        "http://hospital.test",
        "https://a:b@test",
        "file:///tmp",
        "https://example.org/?secret=1",
    ],
)
def test_reject_pacs_endpoint(url: str) -> None:
    with pytest.raises(ValueError):
        Archive(url)


def test_archive_rejects_ambiguity_wrong_sop_and_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = Archive("https://example.invalid/dicom-web")
    monkeypatch.setattr(archive, "_query", lambda *args, **kwargs: [{}, {}])
    for query in ["", "*", "bad?p=1", "AC1"]:
        with pytest.raises(InvalidFilm):
            archive.search(query)
    archive.results["choice"] = ("1.2", "1.3", "1.4")
    with pytest.raises(InvalidFilm, match="hết hạn"):
        archive.retrieve("choice")
    archive.expires = float("inf")
    monkeypatch.setattr(
        archive,
        "_get",
        lambda *args: (
            dicom(StudyInstanceUID="1.2", SeriesInstanceUID="1.3"),
            "application/dicom",
        ),
    )
    with pytest.raises(InvalidFilm, match="khác lựa chọn"):
        archive.retrieve("choice")


@pytest.mark.parametrize(
    "overrides",
    [
        {"Rows": 9000},
        {"NumberOfFrames": 2},
        {"ViewPosition": "LL"},
        {"Modality": "CT"},
        {"SamplesPerPixel": 3},
        {"PhotometricInterpretation": "RGB"},
    ],
)
def test_refuse_unsupported_dicom(overrides: dict) -> None:
    with pytest.raises(InvalidFilm) as exc:
        decode(dicom(**overrides))
    assert PRIVATE not in str(exc.value)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"corrupt",
        raster(np.zeros((64, 64), dtype=np.uint8)),
        raster(np.zeros((64, 64, 4), dtype=np.uint8)),
        raster(IMAGE[:8]),
    ],
)
def test_invalid_images(content: bytes) -> None:
    with pytest.raises(InvalidFilm):
        decode(content)


def test_cannot_swap_sample(tmp_path: Path) -> None:
    path = tmp_path / "demo.png"
    assert sample_bytes(path) is None
    path.write_bytes(raster())
    with pytest.raises(ValueError, match="SHA-256"):
        sample_bytes(path)


class Logits(torch.nn.Module):
    seen: torch.Tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen = x
        pred = torch.full((1, 20, 512, 512), -10.0)
        pred[0, 0:2, 256:300, 245:305] = 0.0
        pred[0, 19, :50, :] = 1
        return pred


def test_exact_inference_parity_overlap_and_padding() -> None:
    pipeline = Pipeline.local()
    model = Logits()
    pipeline.model = model
    film = decode(raster())
    result = pipeline.analyze(film)
    expected, _, meta = preprocess(
        film.pixels, np.zeros((20, *IMAGE.shape), np.uint8), pipeline.config
    )
    torch.testing.assert_close(model.seen[0], expected, rtol=0, atol=0)
    assert result["labels"] == LABELS and result["geometry"] == meta
    masks = [
        np.asarray(Image.open(io.BytesIO(base64.b64decode(m)))) for m in result["masks"]
    ]
    assert len(masks) == 20 and masks[0].shape == meta["resized_shape"]
    assert np.count_nonzero(masks[0] & masks[1]) == 44 * 60
    assert not masks[19].any()
    assert result["segmentation"] == "ok" and result["detection"] == "unavailable"
    assert not result["boxes"]


class _StubDet(torch.nn.Module):
    def __init__(self, rows: list[list[float]] | None = None) -> None:
        super().__init__()
        self.rows = rows or []

    def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        if not self.rows:
            return [
                {
                    "boxes": torch.empty((0, 4), dtype=torch.float32),
                    "scores": torch.empty((0,), dtype=torch.float32),
                    "labels": torch.empty((0,), dtype=torch.int64),
                }
            ]
        boxes = torch.tensor([r[:4] for r in self.rows], dtype=torch.float32)
        scores = torch.tensor([r[4] for r in self.rows], dtype=torch.float32)
        labels = torch.tensor(
            [int(r[5]) if len(r) > 5 else 1 for r in self.rows], dtype=torch.int64
        )
        return [{"boxes": boxes, "scores": scores, "labels": labels}]


@pytest.mark.parametrize("shape", [(48, 97), (97, 48)])
def test_detector_restores_original_pixels_and_associates(
    shape: tuple[int, int],
) -> None:
    from ribmapx.detection.data import restore as restore_det_prediction

    meta = geometry(shape, (2048, 2048))
    h, w = shape
    p, q, l, r = meta["padding"]
    raw = {
        "boxes": torch.tensor([[l, p, 2048 - r, 2048 - q]], dtype=torch.float32),
        "scores": torch.tensor([0.82], dtype=torch.float32),
        "labels": torch.tensor([1], dtype=torch.int64),
    }
    restored = restore_det_prediction(raw, meta)
    np.testing.assert_allclose(restored["boxes"][0].numpy(), [0, 0, w, h], atol=1e-4)
    assert float(restored["scores"][0]) == pytest.approx(0.82)


@pytest.mark.parametrize("shape", [(1956, 2412), (2412, 1956), (97, 48)])
def test_browser_lookup_matches_evaluator_at_half_pixel_ties(
    shape: tuple[int, int],
) -> None:
    from ribmapx.evaluation.metrics import restore_mask_to_original

    mask = np.random.default_rng(42).integers(0, 2, (512, 512), dtype=np.uint8)
    meta = geometry(shape, mask.shape)
    top, _, left, _ = meta["padding"]
    h, w = meta["resized_shape"]
    lookup = restore_indices((h, w), shape)
    unpadded = mask[top : top + h, left : left + w]
    restored = unpadded[np.ix_(lookup["y"], lookup["x"])]
    np.testing.assert_array_equal(restored, restore_mask_to_original(mask, shape))


@pytest.mark.parametrize(
    "bad_rows",
    [
        [[10, 150, 9, 170, 0.2, 1]],
        [[40, 180, 50, 240, float("nan"), 1]],
        [[10, 140, 300, 310, 1.4, 1]],
        [[10, 140, 300, 310, -0.1, 1]],
        [[10, 140, 300, 310, 0.5, 2]],
    ],
)
def test_bad_detections_do_not_invalidate_image(bad_rows: list[list[float]]) -> None:
    pipeline = Pipeline.local()
    pipeline.det_model = _StubDet(bad_rows)
    result = pipeline.analyze(decode(raster()))
    assert result["detection"] == "failed"
    assert result["detection_model"] is None and result["detector_sha256"] is None
    assert result["associations"] == [] and result["boxes"] == [] and result["image"]


def test_mismatched_detector_tensor_lengths_fail_branch() -> None:
    class _MismatchLenDet(torch.nn.Module):
        def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
            return [
                {
                    "boxes": torch.tensor([[10.0, 20.0, 40.0, 60.0]]),
                    "scores": torch.tensor([0.7]),
                    "labels": torch.empty((0,), dtype=torch.int64),
                }
            ]

    pipeline = Pipeline.local()
    pipeline.det_model = _MismatchLenDet()
    result = pipeline.analyze(decode(raster()))
    assert result["detection"] == "failed"
    assert result["associations"] == [] and result["image"]


def test_inference_time_only_counts_successful_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    film = decode(raster())
    pipeline = Pipeline.local()
    assert pipeline.analyze(film)["inference_ms"] is None

    times = iter([1.0, 1.125, 3.0, 3.25, 4.0, 4.125, 5.0, 5.25])
    monkeypatch.setattr("ribmapx.pipeline.inference.perf_counter", times.__next__)
    pipeline.model = Logits()
    pipeline.det_model = _StubDet([])
    pipeline.engine.det_label = "F1-PROJECTED"
    result = pipeline.analyze(film)
    assert result["inference_ms"] == 375
    assert (
        result["detection_model"] == "F1-PROJECTED"
        and result["detector_device"] == "cpu"
    )
    with pytest.raises(ValueError, match="disabled"):
        pipeline.analyze(film, sample=True)
    pipeline.det_model = None
    seg_only = pipeline.analyze(film)
    assert seg_only["inference_ms"] == 125 and seg_only["detection_model"] is None
    pipeline.model = None
    pipeline.det_model = _StubDet([[0, 0, 0, 0, 1.0, 1]])
    failed = pipeline.analyze(film)
    assert failed["detection"] == "failed" and failed["inference_ms"] is None


def test_unavailable_empty_failure_are_distinct() -> None:
    pipeline = Pipeline.local()
    film = decode(raster())
    assert pipeline.analyze(film)["detection"] == "unavailable"
    pipeline.det_model = _StubDet([])
    empty_res = pipeline.analyze(film)
    assert empty_res["detection"] == "ok" and empty_res["associations"] == []
    pipeline.model = torch.nn.Identity()
    det_meta = geometry(IMAGE.shape, (2048, 2048))
    top, _, left, _ = det_meta["padding"]
    nh, nw = det_meta["resized_shape"]
    pipeline.det_model = _StubDet(
        [[left + nw * 0.2, top + nh * 0.2, left + nw * 0.5, top + nh * 0.6, 0.72, 1]]
    )
    response = pipeline.analyze(film)
    assert response["segmentation"] == "failed" and response["detection"] == "ok"
    assert len(response["associations"]) == 1
    assert response["associations"][0]["status"] == "undetermined"
    assert response["associations"][0]["rib_id"] is None
    assert response["associations"][0]["reason"] == "no_rib_masks"


def test_verify_release_before_loading(tmp_path: Path) -> None:
    cfg = Pipeline.local().config
    spec = {
        "architecture": "unetplusplus",
        "encoder": "efficientnet-b0",
        "in_channels": 3,
        "num_classes": 20,
        "label_order": list(LABELS),
        "output": "logits",
        "activation_for_inference": "sigmoid",
        "threshold": 0.5,
        "input_size": [512, 512],
        "preprocessing": cfg["preprocessing"],
        "multi_label": True,
        "softmax_used": False,
        "weights_file": "model.safetensors",
    }
    meta = {
        "experiment_id": "SEG-S0",
        "seed": 42,
        "real_split_sha256": SPLIT_SHA,
        "release_checkpoint": {"safetensors_sha256": "invalid"},
    }
    (tmp_path / "experiment.json").write_text(json.dumps(meta))
    (tmp_path / "model.safetensors").write_bytes(b"bad")
    (tmp_path / "config.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="checksum"):
        load_release(tmp_path, "cpu")
    spec["label_order"] = list(reversed(LABELS))
    (tmp_path / "config.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="label_order"):
        load_release(tmp_path, "cpu")


def test_api_no_demo_data_metadata_or_remote_origins(tmp_path: Path) -> None:
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from ribmapx.app.server import create_app

    app = create_app(Pipeline.local(), tmp_path / "absent")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/sample").status_code == 404
        assert client.get("/api/status").json()["sample"] is False
        assert (
            client.get("/api/status", headers={"Host": "example.org"}).status_code
            == 400
        )
        assert (
            client.get(
                "/api/status", headers={"Origin": "https://example.org"}
            ).status_code
            == 403
        )
        route = "/api/analyze"
        assert client.post(route, content=b"bad").status_code == 415
        headers = {"Content-Type": "application/octet-stream"}
        assert (
            client.post(
                route,
                headers={**headers, "Content-Length": str(MAX_UPLOAD + 1)},
                content=b"x",
            ).status_code
            == 413
        )
        assert client.post(route, headers=headers, content=b"broken").status_code == 422
        response = client.post(route, headers=headers, content=dicom())
        assert response.status_code == 200 and PRIVATE not in response.text
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["boxes"] == [] and not response.json()["sample"]


def test_reject_legacy_onnx_detector_path(tmp_path: Path) -> None:
    onnx_path = tmp_path / "legacy.onnx"
    onnx_path.write_bytes(b"legacy")
    with pytest.raises(ValueError, match="ONNX"):
        Pipeline.local(detector=onnx_path)
