"""Integrated RibMap-X inference pipeline and pinned model registry."""

from ribmapx.pipeline.inference import (
    RibMapXPipeline,
    expected_weight_sha256,
    load_detection_model,
    load_frac04_config,
    load_segmentation_model,
    prepare_seg_image,
    read_radiograph,
    resolve_repo_path,
    restore_prob_mask_to_original,
    verify_file_sha256,
)
from ribmapx.pipeline.registry import (
    ModelArtifact,
    normalize_model_id,
    resolve_device,
    resolve_model_artifact,
    resolve_operating_threshold,
)

__all__ = [
    "ModelArtifact",
    "RibMapXPipeline",
    "expected_weight_sha256",
    "load_detection_model",
    "load_frac04_config",
    "load_segmentation_model",
    "normalize_model_id",
    "prepare_seg_image",
    "read_radiograph",
    "resolve_device",
    "resolve_model_artifact",
    "resolve_operating_threshold",
    "resolve_repo_path",
    "restore_prob_mask_to_original",
    "verify_file_sha256",
]
