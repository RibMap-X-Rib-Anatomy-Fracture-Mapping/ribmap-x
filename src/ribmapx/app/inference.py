"""Independent segmentation and optional post-NMS fracture inference."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from ribmapx.preprocessing.vindr import (
    LABELS,
    image_tensor,
    load_config,
    prepare_grayscale,
)

from .imaging import Film, png, presentation

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELEASE = ROOT / "outputs/hf_release/rib-seg-drr-ft"
SPLIT_SHA = "e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6"
Detector = Callable[[np.ndarray], np.ndarray]


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_release(folder: Path, device: str) -> tuple[torch.nn.Module, dict]:
    """Read local reviewed weights only. Never deserialize a training pickle here."""
    from ribmapx.segmentation.model import build_model

    spec = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    experiment = meta["experiment_id"]
    if (
        experiment not in {"SEG-S0", "SEG-S1"}
        or meta["seed"] != 42
        or meta["real_split_sha256"] != SPLIT_SHA
    ):
        raise ValueError("Expected S0 or fine-tuned S1 with the frozen real split")
    cfg = load_config(
        ROOT
        / "configs/segmentation"
        / ("s0.yaml" if experiment == "SEG-S0" else "s1_finetune.yaml")
    )
    contract = {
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
    for key, expected in contract.items():
        if spec.get(key) != expected:
            raise ValueError(f"Incompatible release config: {key}")
    path = folder / "model.safetensors"
    digest = sha256(path)
    if digest != meta["release_checkpoint"]["safetensors_sha256"]:
        raise ValueError("Release checksum mismatch")
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(load_file(path, device="cpu"), strict=True)
    return model.eval().to(device), {
        "name": experiment,
        "run": str(meta["run_id"]),
        "sha256": digest,
    }


def load_detector(path: Path) -> Detector:
    """Adapter for a local ONNX graph with preprocessing and post-NMS contract below."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (input_spec,) = session.get_inputs()
    (output_spec,) = session.get_outputs()
    if (
        input_spec.type != "tensor(float)"
        or len(input_spec.shape) != 4
        or input_spec.shape[1] not in {1, 3}
    ):
        raise ValueError("Expected one float32 input [1,1|3,512,512]")
    for axis, expected in ((0, 1), (2, 512), (3, 512)):
        size = input_spec.shape[axis]
        if isinstance(size, int) and size != expected:
            raise ValueError("The detector must accept a 512x512 image at batch size 1")

    def predict(gray: np.ndarray) -> np.ndarray:
        x = np.repeat(gray[None, None].astype(np.float32), input_spec.shape[1], axis=1)
        return session.run([output_spec.name], {input_spec.name: x})[0]

    return predict


def decode_boxes(rows: np.ndarray, geometry: dict) -> list[dict]:
    """Post-NMS xyxy in padded pixels -> original pixels. No invented score cutoff."""
    rows = np.asarray(rows)
    if rows.ndim == 3 and rows.shape[0] == 1:
        rows = rows[0]
    if (
        rows.ndim != 2
        or rows.shape[1] not in (5, 6)
        or len(rows) > 100
        or rows.dtype.kind != "f"
        or not np.isfinite(rows).all()
        or (rows.shape[1] == 6 and (rows[:, 5] != 0).any())
    ):
        raise ValueError(
            "Expected up to 100 finite fracture-only xyxy,score[,class=0] rows"
        )
    h, w = geometry["original_shape"]
    nh, nw = geometry["resized_shape"]
    top, _, left, _ = geometry["padding"]
    results = []
    for x1, y1, x2, y2, score in rows[:, :5].tolist():
        if not (0 <= score <= 1 and 0 <= x1 < x2 <= 512 and 0 <= y1 < y2 <= 512):
            raise ValueError("Out-of-contract detection")
        box = np.clip(
            (np.array([x1, y1, x2, y2]) - [left, top, left, top]) / [nw, nh, nw, nh],
            0,
            1,
        )
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("Detection entirely in padding")
        results.append(
            {
                "xyxy": (box * [w, h, w, h]).tolist(),
                "score": score,
                "source": "detector",
            }
        )
    return results


def restore_indices(
    grid: tuple[int, int], shape: tuple[int, int]
) -> dict[str, list[int]]:
    """Match the evaluator's Pillow NEAREST tie-breaking on both axes.

    Sending two index vectors avoids allocating twenty full-resolution masks.
    """

    def axis(size: int, target: int) -> list[int]:
        strip = Image.fromarray(np.arange(size, dtype=np.int32)[None, :])
        return np.asarray(strip.resize((target, 1), Image.Resampling.NEAREST))[
            0
        ].tolist()

    return {"x": axis(grid[1], shape[1]), "y": axis(grid[0], shape[0])}


def associate(
    box: list[float], masks: np.ndarray, lookup: dict[str, list[int]]
) -> str | None:
    """A tentative label only if exactly one rib contains the center. Abstain on overlap."""
    x = lookup["x"][int((box[0] + box[2]) * 0.5)]
    y = lookup["y"][int((box[1] + box[3]) * 0.5)]
    indices = np.flatnonzero(masks[:, y, x])
    return LABELS[indices[0]] if len(indices) == 1 else None


@dataclass
class Pipeline:
    config: dict
    device: str = "cpu"
    model: torch.nn.Module | None = None
    segmentation: dict | None = None
    detector: Detector | None = None
    detector_sha: str | None = None

    @classmethod
    def local(
        cls,
        release: Path | None = None,
        detector: Path | None = None,
        device: str = "cpu",
    ) -> Pipeline:
        pipeline = cls(load_config(ROOT / "configs/segmentation/s0.yaml"), device)
        if release is not None:
            pipeline.model, pipeline.segmentation = load_release(release, device)
        if detector is not None:
            pipeline.detector = load_detector(detector)
            pipeline.detector_sha = sha256(detector)
        return pipeline

    @torch.inference_mode()
    def segment(self, gray: np.ndarray, geometry: dict) -> np.ndarray:
        assert self.model is not None
        x = image_tensor(gray, self.config)[None].to(self.device)
        logits = self.model(x)
        if (
            logits.shape != (1, len(LABELS), 512, 512)
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("Invalid segmentation output")
        nh, nw = geometry["resized_shape"]
        top, _, left, _ = geometry["padding"]
        raw = logits[0, :, top : top + nh, left : left + nw]
        return (raw.sigmoid() >= self.config["model"]["threshold"]).cpu().numpy()

    def analyze(self, film: Film, *, sample: bool = False) -> dict[str, Any]:
        gray, geometry = prepare_grayscale(film.pixels, self.config)
        h, w = film.pixels.shape
        lookup = restore_indices(geometry["resized_shape"], (h, w))
        masks = None
        segmentation_status = detection_status = "unavailable"
        boxes = []
        # Time successful model calls only, not upload, PNG encoding or review.
        inference_seconds = 0.0
        if self.model is not None:
            try:
                start = perf_counter()
                masks = self.segment(gray, geometry)
                inference_seconds += perf_counter() - start
                segmentation_status = "ok"
            except (RuntimeError, ValueError, TypeError, AttributeError):
                segmentation_status = "failed"
        if sample:
            # UI demonstration only. No claim about the source radiograph.
            boxes = [
                {"xyxy": [389, 628, 660, 838], "rib": "R6", "source": "illustration"},
                {
                    "xyxy": [1680, 985, 1955, 1195],
                    "rib": "L8",
                    "source": "illustration",
                },
            ]
            detection_status = "illustration"
        elif self.detector is not None:
            try:
                start = perf_counter()
                rows = self.detector(gray)
                elapsed = perf_counter() - start
                boxes = decode_boxes(rows, geometry)
                for box in boxes:
                    box["rib"] = (
                        associate(box["xyxy"], masks, lookup)
                        if masks is not None
                        else None
                    )
                inference_seconds += elapsed
                detection_status = "ok"
            except Exception:  # noqa: BLE001 - isolate third-party detector failures
                # Native runtime errors may include local paths. Never forward them.
                boxes = []
                detection_status = "failed"
        return {
            "sample": sample,
            **presentation(film),
            "view": "PA" if sample else film.view,
            "geometry": geometry,
            "restore": lookup if masks is not None else None,
            "mask_encoding": "unpadded PNG 0/255, resize nearest to original",
            "segmentation": segmentation_status,
            "detection": detection_status,
            "segmenter": self.segmentation,
            "inference_ms": round(inference_seconds * 1000, 2)
            if "ok" in (segmentation_status, detection_status)
            else None,
            "device": self.device,
            "detection_model": "ONNX" if detection_status == "ok" else None,
            "detector_device": "cpu" if detection_status == "ok" else None,
            "detector_sha256": None if sample else self.detector_sha,
            "labels": LABELS,
            "threshold": self.config["model"]["threshold"],
            "masks": [png(m.astype(np.uint8) * 255) for m in masks]
            if masks is not None
            else [],
            "boxes": boxes,
        }
