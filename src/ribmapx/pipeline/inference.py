"""End-to-end RibMap-X inference pipeline combining rib segmentation and fracture detection.

Both models receive the **same native 2D grayscale radiograph** (patient-centric
orientation, MONOCHROME1 already corrected when reading DICOM). Each model uses
its own locked letterboxing geometry (512 for segmentation, 2048 for detection),
and both outputs are restored to the exact **original ``H x W`` pixel grid**
before anatomical association.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from torch import Tensor, nn

from ribmapx.association.matcher import (
    AssociationResult,
    MatcherConfig,
    associate_detections,
)
from ribmapx.detection.data import prepare as prepare_det_image
from ribmapx.detection.data import restore as restore_det_prediction
from ribmapx.detection.model import FractureDetector
from ribmapx.preprocessing.vindr import Source, geometry, read_image
from ribmapx.segmentation.model import RIB_LABELS, build_model
from ribmapx.uncertainty.abstention import AbstentionConfig

REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path relative to CWD first, then relative to the repository root."""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    repo_candidate = REPO_ROOT / candidate
    return repo_candidate if repo_candidate.exists() else candidate


def expected_weight_sha256(
    entry: Mapping[str, Any], checkpoint_path: str | Path
) -> str:
    """Select the pinned SHA-256 matching the checkpoint format (fail closed)."""
    suffix = Path(checkpoint_path).suffix.lower()
    key = "safetensors_sha256" if suffix == ".safetensors" else "checkpoint_sha256"
    digest = entry.get(key)
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError(
            f"No pinned {key} for {suffix or 'checkpoint'} weight {checkpoint_path!r}"
        )
    return digest.strip()


def verify_file_sha256(path: str | Path, expected_sha256: str | None) -> str:
    """Compute SHA-256 of ``path`` and fail closed when ``expected_sha256`` mismatches."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing required file: {target}")
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {target}: got {digest}, expected {expected_sha256}"
        )
    return digest


def _load_yaml_or_json(path: str | Path) -> dict[str, Any]:
    target = resolve_repo_path(path)
    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping config in {target}")
    return data


def _extract_state_dict(
    checkpoint_path: Path,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    suffix = checkpoint_path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(checkpoint_path), device="cpu"), {}
    # Trusted local training checkpoints produced by RibMap-X trainers.
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, Mapping) and "model" in payload:
        meta = {
            k: v
            for k, v in payload.items()
            if k not in {"model", "optimizer", "scheduler", "scaler", "rng"}
        }
        return dict(payload["model"]), meta
    if isinstance(payload, Mapping) and all(
        isinstance(v, Tensor) for v in payload.values()
    ):
        return dict(payload), {}
    raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")


def load_frac04_config(
    path: str | Path = "configs/association/frac04.yaml",
) -> dict[str, Any]:
    """Load and lightly validate FRAC-04 configuration."""
    cfg = _load_yaml_or_json(path)
    if tuple(cfg["labels"]["order"]) != RIB_LABELS:
        raise ValueError("FRAC-04 requires canonical label order R1..R10, L1..L10")
    MatcherConfig.from_mapping(cfg["association"])
    AbstentionConfig.from_mapping(cfg["abstention"])
    return cfg


def load_segmentation_model(
    checkpoint_path: str | Path,
    config_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    expected_sha256: str | None = None,
) -> tuple[nn.Module, dict[str, Any], str]:
    """Load locked U-Net++/EfficientNet-B0 segmentation checkpoint (strict=True)."""
    ckpt_path = Path(checkpoint_path)
    digest = verify_file_sha256(ckpt_path, expected_sha256)
    config = _load_yaml_or_json(config_path)
    state_dict, _ = _extract_state_dict(ckpt_path)
    model = build_model(config, pretrained=False)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, config, digest


def load_detection_model(
    checkpoint_path: str | Path,
    config_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    expected_sha256: str | None = None,
) -> tuple[FractureDetector, dict[str, Any], str]:
    """Load locked FRAC-03 Faster R-CNN detector checkpoint (strict=True)."""
    ckpt_path = Path(checkpoint_path)
    digest = verify_file_sha256(ckpt_path, expected_sha256)
    config = _load_yaml_or_json(config_path)
    state_dict, _ = _extract_state_dict(ckpt_path)
    model = FractureDetector(config, pretrained=False)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, config, digest


def prepare_seg_image(
    image_hw: np.ndarray, seg_config: Mapping[str, Any]
) -> tuple[Tensor, dict[str, Any]]:
    """Preprocess a native 2D grayscale image identically to ``vindr.preprocess``."""
    image = np.asarray(image_hw, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected finite 2D grayscale image")
    p = seg_config["preprocessing"]
    lo, hi = np.percentile(image, p["intensity_clip_percentiles"])
    if hi > lo:
        scaled = np.clip((image - lo) / (hi - lo), 0.0, 1.0)
    else:
        scaled = np.zeros_like(image, dtype=np.float32)
    meta = geometry(image.shape, p["input_size"])
    nh, nw = meta["resized_shape"]
    top, bottom, left, right = meta["padding"]
    resized = np.pad(
        cv2.resize(scaled, (nw, nh), interpolation=cv2.INTER_LINEAR),
        ((top, bottom), (left, right)),
    )
    rgb = np.repeat(resized[None], 3, axis=0)
    mean = np.asarray(p["imagenet_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(p["imagenet_std"], dtype=np.float32)[:, None, None]
    normalized = ((rgb - mean) / std).astype(np.float32)
    return torch.from_numpy(normalized), meta


def restore_prob_mask_to_original(
    probs_chw: np.ndarray, meta: Mapping[str, Any]
) -> np.ndarray:
    """Undo letterboxing on ``(C, H_t, W_t)`` sigmoid probabilities back to native ``(C, H, W)``."""
    arr = np.asarray(probs_chw, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D probability array (C, H, W), got {arr.shape}")
    orig_h, orig_w = (int(v) for v in meta["original_shape"])
    nh, nw = (int(v) for v in meta["resized_shape"])
    top, bottom, left, right = (int(v) for v in meta["padding"])
    expected_hw = (top + nh + bottom, left + nw + right)
    if arr.shape[1:] != expected_hw:
        raise ValueError(
            f"Probability grid {arr.shape[1:]} does not match geometry target {expected_hw}"
        )
    cropped = arr[:, top : top + nh, left : left + nw]
    if (nh, nw) == (orig_h, orig_w):
        return np.clip(cropped, 0.0, 1.0).astype(np.float32, copy=True)
    restored = np.empty((arr.shape[0], orig_h, orig_w), dtype=np.float32)
    for c in range(arr.shape[0]):
        restored[c] = cv2.resize(
            cropped[c], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        )
    return np.clip(restored, 0.0, 1.0)


def read_radiograph(
    path: str | Path, *, expected_sha256: str | None = None
) -> np.ndarray:
    """Read a PNG or single-frame monochrome DICOM radiograph with optional SHA check."""
    target = Path(path).resolve()
    verify_file_sha256(target, expected_sha256)
    return read_image(Source(target.parent), target.name)


class RibMapXPipeline:
    """Unified inference orchestrator pairing one segmentation model and one detector."""

    def __init__(
        self,
        *,
        seg_model: nn.Module,
        seg_config: Mapping[str, Any],
        det_model: nn.Module,
        det_config: Mapping[str, Any],
        matcher_config: MatcherConfig | None = None,
        abstention_config: AbstentionConfig | None = None,
        device: str | torch.device = "cpu",
        seg_label: str = "segmentation",
        det_label: str = "detector",
    ) -> None:
        self.seg_model = seg_model.to(device).eval()
        self.seg_config = dict(seg_config)
        self.det_model = det_model.to(device).eval()
        self.det_config = dict(det_config)
        self.matcher_config = matcher_config or MatcherConfig()
        self.abstention_config = abstention_config or AbstentionConfig()
        self.device = torch.device(device)
        self.seg_label = seg_label
        self.det_label = det_label

    @torch.inference_mode()
    def predict_segmentation(
        self, image_hw: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run rib segmentation and return native-resolution probabilities ``(20, H, W)``."""
        tensor, seg_meta = prepare_seg_image(image_hw, self.seg_config)
        logits = self.seg_model(tensor.unsqueeze(0).to(self.device))
        probs = torch.sigmoid(logits)[0].detach().cpu().float().numpy()
        native_probs = restore_prob_mask_to_original(probs, seg_meta)
        return native_probs, _jsonify_geometry(seg_meta)

    @torch.inference_mode()
    def predict_detection(
        self,
        image_hw: np.ndarray,
        *,
        score_threshold: float = 0.0,
    ) -> tuple[dict[str, Tensor], dict[str, Any]]:
        """Run fracture detection and restore boxes to native ``H x W`` pixel coordinates."""
        tensor, _, det_meta = prepare_det_image(
            np.asarray(image_hw, dtype=np.float32), (), (), self.det_config, train=False
        )
        raw = self.det_model([tensor.to(self.device)])[0]
        restored = restore_det_prediction(raw, det_meta)
        if score_threshold > 0.0:
            keep = restored["scores"] >= score_threshold
            restored = {
                "boxes": restored["boxes"][keep],
                "scores": restored["scores"][keep],
            }
        return restored, _jsonify_geometry(det_meta)

    def predict_image(
        self,
        image_hw: np.ndarray,
        *,
        image_id: str | None = None,
        score_threshold: float = 0.0,
        use_abstention: bool = True,
        return_probs: bool = False,
    ) -> dict[str, Any]:
        """Run both models on one radiograph and associate detections with 20 rib channels."""
        image = np.asarray(image_hw, dtype=np.float32)
        if image.ndim != 2:
            raise ValueError(f"Expected 2D grayscale image, got shape {image.shape}")
        h, w = int(image.shape[0]), int(image.shape[1])

        rib_probs, seg_meta = self.predict_segmentation(image)
        detections, det_meta = self.predict_detection(
            image, score_threshold=score_threshold
        )
        if tuple(seg_meta["original_shape"]) != (h, w) or tuple(
            det_meta["original_shape"]
        ) != (h, w):
            raise ValueError("Segmentation and detection original shapes diverged")

        associations: list[AssociationResult] = associate_detections(
            detections["boxes"],
            detections["scores"],
            rib_probs,
            matcher_config=self.matcher_config,
            abstention_config=self.abstention_config,
            image_shape_hw=(h, w),
            use_abstention=use_abstention,
        )
        result: dict[str, Any] = {
            "image_id": image_id,
            "original_shape_hw": [h, w],
            "segmentation_model": self.seg_label,
            "detection_model": self.det_label,
            "score_threshold": float(score_threshold),
            "seg_geometry": seg_meta,
            "det_geometry": det_meta,
            "associations": [a.to_dict() for a in associations],
        }
        if return_probs:
            result["rib_probs"] = rib_probs
        return result


def _jsonify_geometry(meta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "original_shape": [int(v) for v in meta["original_shape"]],
        "resized_shape": [int(v) for v in meta["resized_shape"]],
        "padding": [int(v) for v in meta["padding"]],
    }
