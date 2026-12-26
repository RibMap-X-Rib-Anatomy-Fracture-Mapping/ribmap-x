"""Unified RibMap-X inference engine combining rib segmentation and fracture detection.

This module is the single canonical inference entrypoint shared by both research
scripts (FRAC-04) and the interactive desktop/web backend (APP-01/APP-02).

Both models receive the **same native 2D grayscale radiograph** (patient-centric
orientation, MONOCHROME1 already corrected when reading DICOM). Each model uses
its own locked letterboxing geometry (512x512 for segmentation, 2048x2048 for
detection), and both outputs are restored to the exact **original ``H x W``
pixel grid** before anatomical association and fail-closed abstention.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn

from ribmapx.association.matcher import (
    AssociationResult,
    MatcherConfig,
    associate_detections,
    associate_with_context,
)
from ribmapx.detection.data import prepare as prepare_det_image
from ribmapx.detection.data import restore as restore_det_prediction
from ribmapx.detection.model import FractureDetector
from ribmapx.pipeline.registry import (
    DEFAULT_FRAC04_CONFIG,
    DEFAULT_LOCKED_VAL_CONFIG,
    REPO_ROOT,
    ModelArtifact,
    _resolve_default_config_path,
    expected_weight_sha256,
    load_yaml_or_json,
    resolve_device,
    resolve_model_artifact,
    resolve_operating_threshold,
    resolve_repo_path,
    verify_sha256,
)
from ribmapx.preprocessing.vindr import (
    MAX_BYTES,
    MAX_PIXELS,
    image_tensor,
    prepare_grayscale,
)
from ribmapx.segmentation.model import RIB_LABELS, build_model
from ribmapx.uncertainty.abstention import AbstentionConfig


def verify_file_sha256(path: str | Path, expected_sha256: str | None) -> str:
    """Compute SHA-256 of ``path`` and fail closed when ``expected_sha256`` mismatches."""
    return verify_sha256(path, expected_sha256)


def _extract_state_dict(
    checkpoint_path: Path,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    suffix = checkpoint_path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(checkpoint_path), device="cpu"), {}
    # Trusted local / pinned training checkpoints produced by RibMap-X trainers.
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
    path: str | Path = DEFAULT_FRAC04_CONFIG,
) -> dict[str, Any]:
    """Load and validate locked FRAC-04 configuration."""
    target = _resolve_default_config_path(
        path, DEFAULT_FRAC04_CONFIG, "configs/association/frac04.yaml"
    )
    cfg = load_yaml_or_json(target)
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
    config = load_yaml_or_json(config_path)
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
    config = load_yaml_or_json(config_path)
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
    gray, meta = prepare_grayscale(image, dict(seg_config))
    return image_tensor(gray, dict(seg_config)), meta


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
    """Read a PNG, JPEG or single-frame monochrome DICOM radiograph with safety checks.

    Matches ``ribmapx.app.imaging.decode`` orientation and transparency guards:
    detects DICOM via Part 10 magic bytes (or extension), restricts raster inputs
    to single-frame PNG/JPEG, rejects EXIF orientation tag 274 != 1, and rejects
    non-opaque alpha/palette transparency.
    """
    target = Path(path).resolve()
    verify_file_sha256(target, expected_sha256)
    size = target.stat().st_size
    if size == 0 or size > MAX_BYTES:
        raise ValueError(f"Radiograph file size out of bounds ({size} bytes): {target}")
    raw = target.read_bytes()
    is_dicom = raw[128:132] == b"DICM" or target.suffix.lower() in {".dcm", ".dicom"}
    if is_dicom:
        from ribmapx.app.imaging import decode

        if raw[128:132] != b"DICM":
            raise ValueError("Expected a Part 10 DICOM radiograph")
        image = decode(raw).pixels
    else:
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as im:
            if im.width * im.height > MAX_PIXELS:
                raise ValueError("Image exceeds pixel limit")
            if getattr(im, "n_frames", 1) != 1 or im.getexif().get(274, 1) != 1:
                raise ValueError(
                    "Multi-frame or EXIF-rotated radiographs are not supported"
                )
            if "transparency" in im.info or (
                "A" in im.getbands() and im.getchannel("A").getextrema() != (255, 255)
            ):
                raise ValueError("Non-opaque transparency requires explicit handling")
            mono = im if im.mode in {"I", "I;16", "F", "L"} else im.convert("L")
            image = np.asarray(mono, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected finite grayscale image")
    return image


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _classify_runtime_error(exc: BaseException) -> str:
    """Map runtime exceptions to sanitized, patient-free error codes."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return "cuda_oom"
    if isinstance(exc, MemoryError):
        return "out_of_memory"
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "cuda" in msg and "out of memory" in msg:
            return "cuda_oom"
        if "cuda" in msg or "cudnn" in msg or "cublas" in msg or "device-side" in msg:
            return "gpu_error"
    return "inference_error"


def _clear_cuda_cache_on_error(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


class RibMapXPipeline:
    """Unified inference orchestrator pairing rib segmentation and fracture detection.

    Supports running both models jointly (full FRAC-04 anatomical association and
    abstention) or either branch independently when one model is absent or fails.
    Checkpoints and configs are verified and loaded once at initialization.
    """

    def __init__(
        self,
        *,
        seg_model: nn.Module | None = None,
        seg_config: Mapping[str, Any] | None = None,
        det_model: nn.Module | None = None,
        det_config: Mapping[str, Any] | None = None,
        matcher_config: MatcherConfig | None = None,
        abstention_config: AbstentionConfig | None = None,
        device: str | torch.device = "cpu",
        det_device: str | torch.device | None = None,
        seg_label: str = "segmentation",
        det_label: str = "detector",
        seg_metadata: Mapping[str, Any] | None = None,
        det_metadata: Mapping[str, Any] | None = None,
        default_score_threshold: float = 0.50,
        score_mode: str = "default",
    ) -> None:
        self.device = resolve_device(device)
        self.det_device = (
            resolve_device(det_device) if det_device is not None else self.device
        )
        self.seg_model = (
            seg_model.to(self.device).eval() if seg_model is not None else None
        )
        self.seg_config = dict(seg_config) if seg_config is not None else {}
        self.det_model = (
            det_model.to(self.det_device).eval() if det_model is not None else None
        )
        self.det_config = dict(det_config) if det_config is not None else {}
        self.matcher_config = matcher_config or MatcherConfig()
        self.abstention_config = abstention_config or AbstentionConfig()
        self.seg_label = seg_label
        self.det_label = det_label
        self.seg_metadata = dict(seg_metadata) if seg_metadata is not None else None
        self.det_metadata = dict(det_metadata) if det_metadata is not None else None
        self.default_score_threshold = float(default_score_threshold)
        self.score_mode = str(score_mode)

    @classmethod
    def from_registry(
        cls,
        seg_model: str | None = "SEG-S1",
        det_model: str | None = "F1-PROJECTED",
        *,
        seg_path: str | Path | None = None,
        det_path: str | Path | None = None,
        score_mode: str = "default",
        device: str | torch.device = "auto",
        det_device: str | torch.device | None = None,
        cache_dir: str | Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        verify_seg_registry_sha: bool = True,
        verify_det_registry_sha: bool = True,
        frac04_config_path: str | Path = DEFAULT_FRAC04_CONFIG,
        locked_val_path: str | Path = DEFAULT_LOCKED_VAL_CONFIG,
    ) -> RibMapXPipeline:
        """Load, verify and initialize pinned segmentation/detection models once."""
        cfg = load_frac04_config(frac04_config_path)
        seg_dev = resolve_device(device)
        det_dev = resolve_device(det_device) if det_device is not None else seg_dev

        loaded_seg: nn.Module | None = None
        loaded_seg_cfg: dict[str, Any] = load_yaml_or_json(
            cfg["models"]["segmentation"]["SEG-S1"]["config_path"]
        )
        seg_label = "segmentation"
        seg_meta: dict[str, Any] | None = None
        if seg_model is not None or seg_path is not None:
            seg_artifact: ModelArtifact = resolve_model_artifact(
                "segmentation",
                seg_model,
                local_path=seg_path,
                frac04_config=cfg,
                cache_dir=cache_dir,
                hf_token=hf_token,
                local_files_only=local_files_only,
                verify_registry_sha=verify_seg_registry_sha,
            )
            loaded_seg, loaded_seg_cfg, _ = load_segmentation_model(
                seg_artifact.checkpoint_path,
                seg_artifact.config_path,
                device=seg_dev,
                expected_sha256=seg_artifact.sha256,
            )
            seg_label = seg_artifact.model_id
            seg_meta = seg_artifact.to_metadata()

        loaded_det: nn.Module | None = None
        loaded_det_cfg: dict[str, Any] = load_yaml_or_json(
            cfg["models"]["detection"]["F0"]["config_path"]
        )
        det_label = "detector"
        det_meta: dict[str, Any] | None = None
        operating_threshold = 0.50
        if det_model is not None or det_path is not None:
            det_artifact: ModelArtifact = resolve_model_artifact(
                "detection",
                det_model,
                local_path=det_path,
                frac04_config=cfg,
                cache_dir=cache_dir,
                hf_token=hf_token,
                local_files_only=local_files_only,
                verify_registry_sha=verify_det_registry_sha,
            )
            loaded_det, loaded_det_cfg, _ = load_detection_model(
                det_artifact.checkpoint_path,
                det_artifact.config_path,
                device=det_dev,
                expected_sha256=det_artifact.sha256,
            )
            det_label = det_artifact.model_id
            operating_threshold = resolve_operating_threshold(
                det_artifact.model_id,
                score_mode=score_mode,
                locked_val_path=locked_val_path,
            )
            det_meta = {
                **det_artifact.to_metadata(),
                "score_threshold": operating_threshold,
                "score_mode": score_mode,
            }

        return cls(
            seg_model=loaded_seg,
            seg_config=loaded_seg_cfg,
            det_model=loaded_det,
            det_config=loaded_det_cfg,
            matcher_config=MatcherConfig.from_mapping(cfg["association"]),
            abstention_config=AbstentionConfig.from_mapping(cfg["abstention"]),
            device=seg_dev,
            det_device=det_dev,
            seg_label=seg_label,
            det_label=det_label,
            seg_metadata=seg_meta,
            det_metadata=det_meta,
            default_score_threshold=operating_threshold,
            score_mode=score_mode,
        )

    @torch.inference_mode()
    def _predict_segmentation_512(
        self, image_hw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Run rib segmentation at 512x512 without allocating native ``(20,H,W)`` yet."""
        if self.seg_model is None:
            raise RuntimeError("Segmentation model is not loaded")
        tensor, seg_meta = prepare_seg_image(image_hw, self.seg_config)
        batch: Tensor | None = tensor.unsqueeze(0).to(self.device)
        logits: Tensor | None = None
        try:
            logits = self.seg_model(batch)
            if (
                logits.shape != (1, len(RIB_LABELS), 512, 512)
                or not torch.isfinite(logits).all()
            ):
                raise ValueError(
                    f"Invalid segmentation output shape/values: {tuple(logits.shape)}"
                )
            probs = torch.sigmoid(logits)[0].detach().cpu().float().numpy()
        except RuntimeError:
            del logits, batch
            _clear_cuda_cache_on_error(self.device)
            raise
        else:
            del logits, batch

        nh, nw = (int(v) for v in seg_meta["resized_shape"])
        top, _, left, _ = (int(v) for v in seg_meta["padding"])
        unpadded_probs = np.clip(
            probs[:, top : top + nh, left : left + nw], 0.0, 1.0
        ).astype(np.float32, copy=True)
        return probs, unpadded_probs, _jsonify_geometry(seg_meta)

    @torch.inference_mode()
    def predict_segmentation_detailed(
        self,
        image_hw: np.ndarray,
        *,
        restore_native: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]]:
        """Run rib segmentation once, returning optional native ``(20,H,W)`` and unpadded 512 probs."""
        probs_512, unpadded_probs, seg_meta = self._predict_segmentation_512(image_hw)
        native_probs = (
            restore_prob_mask_to_original(probs_512, seg_meta)
            if restore_native
            else None
        )
        return native_probs, unpadded_probs, seg_meta

    @torch.inference_mode()
    def predict_segmentation(
        self, image_hw: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run rib segmentation and return native-resolution probabilities ``(20, H, W)``."""
        native_probs, _, seg_meta = self.predict_segmentation_detailed(
            image_hw, restore_native=True
        )
        assert native_probs is not None
        return native_probs, seg_meta

    @torch.inference_mode()
    def predict_detection(
        self,
        image_hw: np.ndarray,
        *,
        score_threshold: float = 0.0,
    ) -> tuple[dict[str, Tensor], dict[str, Any]]:
        """Run fracture detection and restore boxes to native ``H x W`` pixel coordinates."""
        if self.det_model is None:
            raise RuntimeError("Detection model is not loaded")
        tensor, _, det_meta = prepare_det_image(
            np.asarray(image_hw, dtype=np.float32), (), (), self.det_config, train=False
        )
        device_tensor: Tensor | None = tensor.to(self.det_device)
        raw: dict[str, Tensor] | None = None
        try:
            raw = self.det_model([device_tensor])[0]
            restored = restore_det_prediction(raw, det_meta)
        except RuntimeError:
            del raw, device_tensor
            _clear_cuda_cache_on_error(self.det_device)
            raise
        else:
            del raw, device_tensor

        if score_threshold > 0.0:
            keep = restored["scores"] >= score_threshold
            restored = {
                "boxes": restored["boxes"][keep],
                "scores": restored["scores"][keep],
            }
        return restored, _jsonify_geometry(det_meta)

    def run_inference(
        self,
        image_hw: np.ndarray,
        *,
        image_id: str | None = None,
        score_threshold: float | None = None,
        use_abstention: bool = True,
        run_segmentation: bool = True,
        run_detection: bool = True,
        return_probs: bool = False,
        return_unpadded_probs: bool = False,
        return_association_probs: bool = False,
        isolate_branch_errors: bool = True,
    ) -> dict[str, Any]:
        """Unified runtime inference entrypoint with independent branch error isolation."""
        image = np.asarray(image_hw, dtype=np.float32)
        if image.ndim != 2 or not np.isfinite(image).all():
            raise ValueError(
                f"Expected finite 2D grayscale image, got shape {image.shape}"
            )
        h, w = int(image.shape[0]), int(image.shape[1])
        effective_threshold = (
            self.default_score_threshold
            if score_threshold is None
            else float(score_threshold)
        )

        seg_status = "unavailable"
        det_status = "unavailable"
        seg_error_code: str | None = None
        det_error_code: str | None = None
        seg_meta: dict[str, Any] | None = None
        det_meta: dict[str, Any] | None = None
        probs_512: np.ndarray | None = None
        native_probs: np.ndarray | None = None
        unpadded_probs: np.ndarray | None = None
        detections: dict[str, Tensor] | None = None
        seg_ms: float | None = None
        det_ms: float | None = None

        if run_segmentation and self.seg_model is not None:
            try:
                _sync_if_cuda(self.device)
                start = perf_counter()
                probs_512, unpadded_probs, seg_meta = self._predict_segmentation_512(
                    image
                )
                _sync_if_cuda(self.device)
                seg_ms = (perf_counter() - start) * 1000.0
                if tuple(seg_meta["original_shape"]) != (h, w):
                    raise ValueError("Segmentation original shape diverged")
                seg_status = "ok"
            except Exception as exc:
                if not isolate_branch_errors:
                    raise
                seg_error_code = _classify_runtime_error(exc)
                _clear_cuda_cache_on_error(self.device)
                probs_512 = None
                native_probs = None
                unpadded_probs = None
                seg_meta = None
                seg_ms = None
                seg_status = "failed"

        if run_detection and self.det_model is not None:
            try:
                _sync_if_cuda(self.det_device)
                start = perf_counter()
                detections, det_meta = self.predict_detection(
                    image, score_threshold=effective_threshold
                )
                _sync_if_cuda(self.det_device)
                det_ms = (perf_counter() - start) * 1000.0
                if tuple(det_meta["original_shape"]) != (h, w):
                    raise ValueError("Detection original shape diverged")
                det_status = "ok"
            except Exception as exc:
                if not isolate_branch_errors:
                    raise
                det_error_code = _classify_runtime_error(exc)
                _clear_cuda_cache_on_error(self.det_device)
                detections = None
                det_meta = None
                det_ms = None
                det_status = "failed"

        has_detections = (
            det_status == "ok"
            and detections is not None
            and len(detections["boxes"]) > 0
        )
        # Defer native (20, H, W) float32 allocation until detections exist or probs requested.
        if (
            seg_status == "ok"
            and probs_512 is not None
            and seg_meta is not None
            and (return_probs or has_detections)
        ):
            try:
                native_probs = restore_prob_mask_to_original(probs_512, seg_meta)
            except Exception as exc:
                if not isolate_branch_errors:
                    raise
                seg_error_code = _classify_runtime_error(exc)
                gc.collect()
                probs_512 = None
                native_probs = None
                unpadded_probs = None
                seg_meta = None
                seg_ms = None
                seg_status = "failed"

        associations: list[dict[str, Any]] = []
        if has_detections and detections is not None:
            if seg_status == "ok" and native_probs is not None:
                assoc_objs: list[AssociationResult] = associate_detections(
                    detections["boxes"],
                    detections["scores"],
                    native_probs,
                    matcher_config=self.matcher_config,
                    abstention_config=self.abstention_config,
                    image_shape_hw=(h, w),
                    use_abstention=use_abstention,
                )
            else:
                # Zero-allocation abstention path when rib masks are absent/failed.
                assoc_objs = associate_with_context(
                    detections["boxes"],
                    detections["scores"],
                    (),
                    (h, w),
                    matcher_config=self.matcher_config,
                    abstention_config=self.abstention_config,
                    use_abstention=use_abstention,
                )
            associations = [a.to_dict() for a in assoc_objs]

        successful_timings = [t for t in (seg_ms, det_ms) if t is not None]
        total_ms = round(sum(successful_timings), 2) if successful_timings else None

        result: dict[str, Any] = {
            "image_id": image_id,
            "original_shape_hw": [h, w],
            "segmentation_status": seg_status,
            "detection_status": det_status,
            "seg_error_code": seg_error_code,
            "det_error_code": det_error_code,
            "segmentation_model": self.seg_label if seg_status == "ok" else None,
            "detection_model": self.det_label if det_status == "ok" else None,
            "seg_metadata": self.seg_metadata if seg_status == "ok" else None,
            "det_metadata": self.det_metadata if det_status == "ok" else None,
            "device": str(self.device),
            "detector_device": str(self.det_device) if det_status == "ok" else None,
            "score_threshold": effective_threshold if det_status == "ok" else None,
            "mask_threshold": float(self.matcher_config.mask_threshold),
            "labels": list(RIB_LABELS),
            "seg_geometry": seg_meta,
            "det_geometry": det_meta,
            "inference_ms": total_ms,
            "seg_inference_ms": round(seg_ms, 2) if seg_ms is not None else None,
            "det_inference_ms": round(det_ms, 2) if det_ms is not None else None,
            "associations": associations,
        }
        # Reuse the exact matcher grid only if a detection required restoration.
        if (return_probs or return_association_probs) and native_probs is not None:
            result["rib_probs"] = native_probs
        if return_unpadded_probs and unpadded_probs is not None:
            result["unpadded_rib_probs"] = unpadded_probs
        return result

    def predict_image(
        self,
        image_hw: np.ndarray,
        *,
        image_id: str | None = None,
        score_threshold: float = 0.0,
        use_abstention: bool = True,
        return_probs: bool = False,
    ) -> dict[str, Any]:
        """Run both models strictly (FRAC-04 API) and associate detections with 20 ribs."""
        if self.seg_model is None or self.det_model is None:
            raise RuntimeError(
                "predict_image requires both segmentation and detection models loaded"
            )
        out = self.run_inference(
            image_hw,
            image_id=image_id,
            score_threshold=score_threshold,
            use_abstention=use_abstention,
            run_segmentation=True,
            run_detection=True,
            return_probs=return_probs,
            isolate_branch_errors=False,
        )
        result: dict[str, Any] = {
            "image_id": out["image_id"],
            "original_shape_hw": out["original_shape_hw"],
            "segmentation_model": self.seg_label,
            "detection_model": self.det_label,
            "score_threshold": float(score_threshold),
            "seg_geometry": out["seg_geometry"],
            "det_geometry": out["det_geometry"],
            "associations": out["associations"],
        }
        if return_probs:
            result["rib_probs"] = out["rib_probs"]
        return result


def _jsonify_geometry(meta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "original_shape": [int(v) for v in meta["original_shape"]],
        "resized_shape": [int(v) for v in meta["resized_shape"]],
        "padding": [int(v) for v in meta["padding"]],
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified RibMap-X single-image inference CLI (FRAC-04 / APP-01)."
    )
    parser.add_argument(
        "--image", type=Path, required=True, help="Input DICOM, PNG, or JPEG radiograph"
    )
    parser.add_argument(
        "--image-id",
        default=None,
        help="Optional explicit image identifier for provenance (defaults to image filename stem)",
    )
    parser.add_argument(
        "--seg-model",
        default=None,
        choices=("SEG-S1", "SEG-S0", "none"),
        help="Pinned segmentation model ID or 'none' (default: SEG-S1 unless --seg-path is a release dir)",
    )
    parser.add_argument(
        "--det-model",
        default=None,
        choices=("F1-PROJECTED", "F0", "none"),
        help="Pinned fracture detector ID or 'none' (default: F1-PROJECTED unless --det-path is a release dir)",
    )
    parser.add_argument(
        "--seg-path",
        type=Path,
        default=None,
        help="Optional local segmentation checkpoint or release directory",
    )
    parser.add_argument(
        "--det-path",
        type=Path,
        default=None,
        help="Optional local detector checkpoint or release directory",
    )
    parser.add_argument(
        "--score-mode",
        default="default",
        choices=("default", "val_fp_0.5"),
        help="Locked operating threshold mode from xraydar_val_locked_v1.json",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, cuda, or cuda:N",
    )
    parser.add_argument(
        "--det-device",
        default=None,
        help="Optional separate device for the fracture detector",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional Hugging Face cache directory",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use locally cached model files only (no Hugging Face network access)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path (defaults to stdout)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    seg_disabled = args.seg_model == "none"
    det_disabled = args.det_model == "none"

    seg_path = None if seg_disabled else args.seg_path
    det_path = None if det_disabled else args.det_path
    seg_id = (
        None
        if seg_disabled
        else (
            args.seg_model
            if args.seg_model is not None or seg_path is not None
            else "SEG-S1"
        )
    )
    det_id = (
        None
        if det_disabled
        else (
            args.det_model
            if args.det_model is not None or det_path is not None
            else "F1-PROJECTED"
        )
    )

    engine = RibMapXPipeline.from_registry(
        seg_model=seg_id,
        det_model=det_id,
        seg_path=seg_path,
        det_path=det_path,
        score_mode=args.score_mode,
        device=args.device,
        det_device=args.det_device,
        cache_dir=args.cache_dir,
        local_files_only=args.offline,
        verify_seg_registry_sha=not (seg_path is not None and seg_path.is_dir()),
        verify_det_registry_sha=not (det_path is not None and det_path.is_dir()),
    )
    image_hw = read_radiograph(args.image)
    payload = engine.run_inference(image_hw, image_id=args.image_id or args.image.stem)
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)
    return 0


__all__ = [
    "REPO_ROOT",
    "ModelArtifact",
    "RibMapXPipeline",
    "expected_weight_sha256",
    "load_detection_model",
    "load_frac04_config",
    "load_segmentation_model",
    "main",
    "prepare_seg_image",
    "read_radiograph",
    "resolve_device",
    "resolve_model_artifact",
    "resolve_operating_threshold",
    "resolve_repo_path",
    "restore_prob_mask_to_original",
    "verify_file_sha256",
]


if __name__ == "__main__":
    raise SystemExit(main())
