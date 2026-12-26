"""Thin backend adapter wrapping the unified FRAC-04/APP-01 ``RibMapXPipeline``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ribmapx.association.matcher import MatcherConfig
from ribmapx.pipeline.inference import (
    RibMapXPipeline,
    load_frac04_config,
    load_segmentation_model,
)
from ribmapx.pipeline.registry import (
    DEFAULT_FRAC04_CONFIG,
    DEFAULT_LOCKED_VAL_CONFIG,
    REAL_SPLIT_SHA256,
    compute_sha256,
    load_yaml_or_json,
    resolve_repo_path,
    runtime_home,
    verify_segmentation_release_dir,
)
from ribmapx.preprocessing.vindr import LABELS, geometry, load_config
from ribmapx.uncertainty.abstention import AbstentionConfig

from .imaging import Film, png, presentation

ROOT = runtime_home()
DEFAULT_RELEASE = ROOT / "outputs/hf_release/rib-seg-drr-ft"
SPLIT_SHA = REAL_SPLIT_SHA256

_ILLUSTRATION_BOXES: tuple[dict[str, Any], ...] = (
    {"xyxy": [389, 628, 660, 838], "rib": "R6", "source": "illustration"},
    {"xyxy": [1680, 985, 1955, 1195], "rib": "L8", "source": "illustration"},
)


def sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    return compute_sha256(path)


def load_release(folder: Path, device: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Verify and load a local safetensors segmentation release directory."""
    experiment, run_id, cfg_path, digest = verify_segmentation_release_dir(folder)
    model, _, _ = load_segmentation_model(
        folder / "model.safetensors",
        cfg_path,
        device=device,
        expected_sha256=digest,
    )
    return model, {
        "name": experiment,
        "run": run_id,
        "sha256": digest,
        "source": "local",
    }


def restore_indices(
    grid: tuple[int, int], shape: tuple[int, int]
) -> dict[str, list[int]]:
    """Match the evaluator's Pillow NEAREST tie-breaking on both axes.

    Sending two index vectors avoids allocating twenty full-resolution masks
    in the browser canvas layer.
    """

    def axis(size: int, target: int) -> list[int]:
        strip = Image.fromarray(np.arange(size, dtype=np.int32)[None, :])
        return np.asarray(strip.resize((target, 1), Image.Resampling.NEAREST))[
            0
        ].tolist()

    return {"x": axis(grid[1], shape[1]), "y": axis(grid[0], shape[0])}


@dataclass
class Pipeline:
    """Web/desktop API adapter over the single unified ``RibMapXPipeline`` engine."""

    engine: RibMapXPipeline

    @property
    def config(self) -> dict[str, Any]:
        return self.engine.seg_config

    @property
    def device(self) -> str:
        return str(self.engine.device)

    @property
    def detector_device(self) -> str | None:
        return (
            str(self.engine.det_device) if self.engine.det_model is not None else None
        )

    @property
    def model(self) -> torch.nn.Module | None:
        return self.engine.seg_model

    @model.setter
    def model(self, value: torch.nn.Module | None) -> None:
        self.engine.seg_model = value

    @property
    def det_model(self) -> torch.nn.Module | None:
        return self.engine.det_model

    @det_model.setter
    def det_model(self, value: torch.nn.Module | None) -> None:
        self.engine.det_model = value

    @property
    def segmentation(self) -> dict[str, Any] | None:
        return self.engine.seg_metadata

    @segmentation.setter
    def segmentation(self, value: dict[str, Any] | None) -> None:
        self.engine.seg_metadata = value
        if value and value.get("name"):
            self.engine.seg_label = str(value["name"])

    @property
    def detector_info(self) -> dict[str, Any] | None:
        return self.engine.det_metadata

    @detector_info.setter
    def detector_info(self, value: dict[str, Any] | None) -> None:
        self.engine.det_metadata = value
        if value and value.get("name"):
            self.engine.det_label = str(value["name"])

    def _resolved_det_name(self) -> str | None:
        if self.detector_info and self.detector_info.get("name"):
            name = str(self.detector_info["name"])
            return None if name == "detector" else name
        return None if self.engine.det_label == "detector" else self.engine.det_label

    @property
    def detection_model(self) -> str | None:
        if self.engine.det_model is None:
            return None
        return self._resolved_det_name()

    @property
    def detector_sha(self) -> str | None:
        if self.engine.det_metadata is None:
            return None
        sha = self.engine.det_metadata.get("sha256")
        return str(sha) if sha else None

    @detector_sha.setter
    def detector_sha(self, value: str | None) -> None:
        if value is None:
            if self.engine.det_metadata is not None:
                self.engine.det_metadata["sha256"] = None
            return
        if self.engine.det_metadata is None:
            self.engine.det_metadata = {
                "name": self.engine.det_label,
                "sha256": value,
            }
        else:
            self.engine.det_metadata["sha256"] = value

    @classmethod
    def from_engine(cls, engine: RibMapXPipeline) -> Pipeline:
        """Wrap an already-initialized ``RibMapXPipeline``."""
        return cls(engine=engine)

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
    ) -> Pipeline:
        """Load, verify and initialize pinned models once via the unified registry."""
        engine = RibMapXPipeline.from_registry(
            seg_model=seg_model,
            det_model=det_model,
            seg_path=seg_path,
            det_path=det_path,
            score_mode=score_mode,
            device=device,
            det_device=det_device,
            cache_dir=cache_dir,
            hf_token=hf_token,
            local_files_only=local_files_only,
            verify_seg_registry_sha=verify_seg_registry_sha,
            verify_det_registry_sha=verify_det_registry_sha,
            frac04_config_path=frac04_config_path,
            locked_val_path=locked_val_path,
        )
        return cls(engine=engine)

    @classmethod
    def local(
        cls,
        release: Path | None = None,
        detector: Path | None = None,
        device: str = "cpu",
        *,
        seg_model: str | None = None,
        det_model: str | None = None,
        score_mode: str = "default",
        det_device: str | None = None,
    ) -> Pipeline:
        """Create a viewer-only or local-checkpoint pipeline without network fetches."""
        if release is None and detector is None:
            frac04 = load_frac04_config()
            seg_cfg = load_config(resolve_repo_path("configs/segmentation/s0.yaml"))
            det_cfg = load_yaml_or_json(
                resolve_repo_path(frac04["models"]["detection"]["F0"]["config_path"])
            )
            engine = RibMapXPipeline(
                seg_model=None,
                seg_config=seg_cfg,
                det_model=None,
                det_config=det_cfg,
                matcher_config=MatcherConfig.from_mapping(frac04["association"]),
                abstention_config=AbstentionConfig.from_mapping(frac04["abstention"]),
                device=device,
                det_device=det_device,
            )
            return cls(engine=engine)

        # Independent per-branch SHA verification: standalone checkpoint files ALWAYS
        # enforce pinned registry SHA-256; only a local release directory on THAT
        # specific branch may use its internal verified experiment.json digest.
        return cls.from_registry(
            seg_model=seg_model if release is not None else None,
            det_model=det_model if detector is not None else None,
            seg_path=release,
            det_path=detector,
            score_mode=score_mode,
            device=device,
            det_device=det_device,
            local_files_only=True,
            verify_seg_registry_sha=not (
                release is not None and Path(release).is_dir()
            ),
            verify_det_registry_sha=not (
                detector is not None and Path(detector).is_dir()
            ),
        )

    def analyze(self, film: Film, *, sample: bool = False) -> dict[str, Any]:
        """Run unified inference and encode the APP-02 viewer API response envelope."""
        h, w = int(film.pixels.shape[0]), int(film.pixels.shape[1])
        out = self.engine.run_inference(
            film.pixels,
            run_segmentation=True,
            run_detection=not sample,
            return_unpadded_probs=True,
            return_association_probs=True,
            isolate_branch_errors=True,
        )
        seg_status = out["segmentation_status"]
        det_status = "illustration" if sample else out["detection_status"]

        mask_threshold = float(self.engine.matcher_config.mask_threshold)
        masks_b64: list[str] = []
        lookup: dict[str, list[int]] | None = None
        if seg_status == "ok" and "unpadded_rib_probs" in out:
            seg_geom = out["seg_geometry"]
            assert seg_geom is not None
            nh, nw = (
                int(seg_geom["resized_shape"][0]),
                int(seg_geom["resized_shape"][1]),
            )
            lookup = restore_indices((nh, nw), (h, w))
            unpadded_bin = (out["unpadded_rib_probs"] >= mask_threshold).astype(
                np.uint8
            ) * 255
            masks_b64 = [png(channel) for channel in unpadded_bin]
            geom_payload: dict[str, Any] = {
                "original_shape": tuple(seg_geom["original_shape"]),
                "resized_shape": tuple(seg_geom["resized_shape"]),
                "padding": tuple(seg_geom["padding"]),
            }
        else:
            input_size = self.config.get("preprocessing", {}).get(
                "input_size", (512, 512)
            )
            geom_payload = geometry((h, w), input_size)

        if seg_status == "ok":
            seg_model_name = (
                str(self.segmentation["name"])
                if self.segmentation and self.segmentation.get("name")
                else (
                    self.engine.seg_label
                    if self.engine.seg_label != "segmentation"
                    else None
                )
            )
        else:
            seg_model_name = None

        if sample:
            boxes: list[dict[str, Any]] = [dict(b) for b in _ILLUSTRATION_BOXES]
            associations: list[dict[str, Any]] = []
            detection_model_name: str | None = None
            detector_device_name: str | None = None
            detector_meta: dict[str, Any] | None = None
            detector_sha256: str | None = None
        else:
            boxes = []
            associations = out["associations"] if det_status == "ok" else []
            detection_model_name = (
                self._resolved_det_name() if det_status == "ok" else None
            )
            detector_device_name = (
                str(self.engine.det_device) if det_status == "ok" else None
            )
            detector_meta = self.detector_info if det_status == "ok" else None
            detector_sha256 = self.detector_sha if det_status == "ok" else None

        # Preserve the evaluator's nearest-neighbour masks. Candidate evidence
        # uses the exact native probabilities already consumed by the matcher.
        native = out.pop("rib_probs", None)
        evidence: dict[str, str] = {}
        if native is not None:
            for row in associations:
                for candidate in row["rib_candidates"]:
                    rib = candidate["rib_id"]
                    if rib not in evidence:
                        bits = native[LABELS.index(rib)] >= mask_threshold
                        evidence[rib] = png(bits.astype(np.uint8) * 255)
            del native
        return {
            "sample": sample,
            "association_masks_native": evidence,
            **presentation(film),
            "original_shape_hw": [h, w],
            "view": "PA" if sample else film.view,
            "geometry": geom_payload,
            "det_geometry": None if sample else out["det_geometry"],
            "restore": lookup,
            "association_mask_encoding": "native bilinear probabilities, then threshold",
            "seg_error_code": out.get("seg_error_code"),
            "det_error_code": out.get("det_error_code"),
            "score_mode": self.engine.score_mode if det_status == "ok" else None,
            "mask_encoding": "unpadded PNG 0/255, resize nearest to original",
            "segmentation": seg_status,
            "detection": det_status,
            "segmentation_model": seg_model_name,
            "segmenter": self.segmentation if seg_status == "ok" else None,
            "detection_model": detection_model_name,
            "detector": detector_meta,
            "detector_device": detector_device_name,
            "detector_sha256": detector_sha256,
            "score_threshold": None if sample else out["score_threshold"],
            "device": str(self.engine.device),
            "inference_ms": out["inference_ms"],
            "labels": LABELS,
            "threshold": mask_threshold,
            "masks": masks_b64,
            "associations": associations,
            "boxes": boxes,
        }
