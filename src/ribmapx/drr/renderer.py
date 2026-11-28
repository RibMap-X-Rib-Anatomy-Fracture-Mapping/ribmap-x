"""Physically grounded PA-like cone-beam Beer-Lambert DRR renderer and 20-channel rib projector.

Conforms strictly to RibMap-X Experiment Protocol v1.1 (§3.1–§3.5 & §4):
- Consumes canonical LPS ``RibSegVolume`` objects produced by Task 1 (``ribseg_data.py``).
- Implements Posteroanterior (PA) cone-beam projection geometry:
    * Virtual X-ray source placed Posterior to the patient (+Y in LPS).
    * Virtual flat-panel detector placed Anterior to the patient (-Y in LPS).
    * Rays march Posterior -> Anterior (-Y in LPS) so anterior ribs & heart experience
      lower magnification and posterior ribs experience higher magnification, matching
      clinical erect PA chest radiographs (VinDr-RibCXR).
    * Detector columns run Patient Right -> Patient Left (+X in LPS), placing R1..R10
      on viewer Left and L1..L10 (+ cardiac silhouette) on viewer Right.
    * Detector rows run Superior -> Inferior (-Z in LPS).
- Models X-ray attenuation via Beer-Lambert physics:
    ``mu(x, y, z) = mu_water * max(0, 1 + clip(HU, hu_min, hu_max) / 1000)``
    ``I(u, v) / I_0 = exp(-integral mu(r(s)) ds)``
    Radiographic display intensity uses Beer-Lambert log-attenuation (optical density)
    ``D(u, v) = -ln(I(u, v) / I_0)``, where dense bone is bright and lung air is dark
    (MONOCHROME2 radiological convention).
- Projects all 20 anatomical rib masks (``R1..R10, L1..L10``) along the EXACT SAME 3D
  rays into 20 independent binary channels ``(20, H, W)`` without argmax collapse,
  preserving 100% of anterior/posterior anatomical rib overlaps.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw

from ribmapx.drr.ribseg_data import (
    LABEL_TO_CHANNEL,
    LABELS,
    TARGET_ORIENTATION,
    RibSegVolume,
    _rib_color_rgb,
    _window_to_u8,
)

RENDERER_VERSION: str = "ribmapx-pa-drr-v1.0"
VALID_PROJECTION_MODES: frozenset[str] = frozenset(
    {"perspective_pa", "orthographic_pa"}
)
VALID_CENTERING_MODES: frozenset[str] = frozenset({"ribcage_center", "volume_center"})
VALID_ATTENUATION_MODES: frozenset[str] = frozenset({"beer_lambert_log"})
_SAFE_TOKEN_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def validate_view_id(view_id: str) -> str:
    """Validate that a DRR view identifier is a safe single filename token."""
    if not isinstance(view_id, str) or not _SAFE_TOKEN_RE.fullmatch(view_id):
        raise ValueError(
            f"view_id must match ^[A-Za-z0-9][A-Za-z0-9_-]*$, got {view_id!r}"
        )
    return view_id


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class DRRCameraConfig:
    """Calibrated camera geometry and Beer-Lambert physics configuration for PA DRR."""

    projection_mode: str = "perspective_pa"
    sdd_mm: float = 1800.0  # Source-to-Detector Distance (clinical erect PA: 1.8 m)
    sod_mm: float = 1550.0  # Source-to-Object (Isocenter) Distance in mm
    detector_width_mm: float = 460.0  # Virtual flat-panel width in mm
    detector_height_mm: float = 460.0  # Virtual flat-panel height in mm
    output_height: int = 512
    output_width: int = 512
    ray_step_mm: float = 1.0  # Physical integration step dt along each ray in mm
    centering_mode: str = "ribcage_center"  # "ribcage_center" | "volume_center"
    isocenter_offset_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0  # LAO/RAO rotation around +Z (Superior); 0 = pure PA
    pitch_deg: float = 0.0  # Cranial/caudal tilt around +X (Left); 0 = horizontal
    roll_deg: float = 0.0  # In-plane roll around +Y (Posterior); 0 = upright
    hu_min: float = -1000.0  # Lower HU clip (air -> mu = 0)
    hu_max: float = 2000.0  # Upper HU clip (dense cortical bone / metal suppression)
    mu_water_per_mm: float = (
        0.02  # Linear attenuation of water (~65-70 keV effective PA CXR)
    )
    attenuation_mode: str = "beer_lambert_log"
    mask_hit_threshold_mm: float = (
        0.5  # Minimum ray-rib intersection chord length in mm
    )
    slab_chunk_steps: int = 16  # Ray steps per memory-bounded chunk (no numeric effect)

    def __post_init__(self) -> None:
        if self.projection_mode not in VALID_PROJECTION_MODES:
            raise ValueError(
                f"projection_mode must be one of {sorted(VALID_PROJECTION_MODES)}, "
                f"got {self.projection_mode!r}"
            )
        if self.centering_mode not in VALID_CENTERING_MODES:
            raise ValueError(
                f"centering_mode must be one of {sorted(VALID_CENTERING_MODES)}, "
                f"got {self.centering_mode!r}"
            )
        if self.attenuation_mode not in VALID_ATTENUATION_MODES:
            raise ValueError(
                f"attenuation_mode must be one of {sorted(VALID_ATTENUATION_MODES)}, "
                f"got {self.attenuation_mode!r}"
            )
        if not math.isfinite(self.sdd_mm) or self.sdd_mm <= 0:
            raise ValueError(f"sdd_mm must be finite and positive, got {self.sdd_mm}")
        if not math.isfinite(self.sod_mm) or not (0.0 < self.sod_mm < self.sdd_mm):
            raise ValueError(
                f"sod_mm must satisfy 0 < sod_mm < sdd_mm ({self.sdd_mm}), got {self.sod_mm}"
            )
        if not math.isfinite(self.detector_width_mm) or self.detector_width_mm <= 0:
            raise ValueError("detector_width_mm must be finite and positive")
        if not math.isfinite(self.detector_height_mm) or self.detector_height_mm <= 0:
            raise ValueError("detector_height_mm must be finite and positive")
        if (
            not _is_strict_int(self.output_height)
            or not _is_strict_int(self.output_width)
            or self.output_height <= 0
            or self.output_width <= 0
        ):
            raise ValueError("output_height and output_width must be positive integers")
        if not math.isfinite(self.ray_step_mm) or self.ray_step_mm <= 0:
            raise ValueError("ray_step_mm must be finite and positive")
        if (
            not math.isfinite(self.hu_min)
            or not math.isfinite(self.hu_max)
            or self.hu_max <= self.hu_min
        ):
            raise ValueError(
                f"Invalid HU clip window [{self.hu_min}, {self.hu_max}]; need hu_max > hu_min"
            )
        if not math.isfinite(self.mu_water_per_mm) or self.mu_water_per_mm <= 0:
            raise ValueError("mu_water_per_mm must be finite and positive")
        if (
            not math.isfinite(self.mask_hit_threshold_mm)
            or self.mask_hit_threshold_mm <= 0
        ):
            raise ValueError("mask_hit_threshold_mm must be finite and positive")
        if not _is_strict_int(self.slab_chunk_steps) or self.slab_chunk_steps <= 0:
            raise ValueError("slab_chunk_steps must be a positive integer")
        if len(self.isocenter_offset_mm) != 3 or not all(
            math.isfinite(float(v)) for v in self.isocenter_offset_mm
        ):
            raise ValueError("isocenter_offset_mm must be a finite 3-tuple")
        for angle_name, angle_val in (
            ("yaw_deg", self.yaw_deg),
            ("pitch_deg", self.pitch_deg),
            ("roll_deg", self.roll_deg),
        ):
            if not math.isfinite(angle_val):
                raise ValueError(f"{angle_name} must be finite, got {angle_val}")

    @property
    def pixel_pitch_mm(self) -> tuple[float, float]:
        """Return detector pixel pitch ``(pitch_x_mm, pitch_y_mm)``."""
        return (
            self.detector_width_mm / float(self.output_width),
            self.detector_height_mm / float(self.output_height),
        )

    @property
    def odd_mm(self) -> float:
        """Object-to-Detector Distance (SDD - SOD) in mm."""
        return self.sdd_mm - self.sod_mm

    @property
    def nominal_magnification(self) -> float:
        """Geometric magnification factor at isocenter (SDD / SOD)."""
        if self.projection_mode == "orthographic_pa":
            return 1.0
        return self.sdd_mm / self.sod_mm

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["isocenter_offset_mm"] = [float(v) for v in self.isocenter_offset_mm]
        d["pixel_pitch_mm"] = [round(v, 6) for v in self.pixel_pitch_mm]
        d["odd_mm"] = round(self.odd_mm, 4)
        d["nominal_magnification"] = round(self.nominal_magnification, 6)
        return d

    def sha256(self) -> str:
        return _canonical_digest(self.to_dict())

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> DRRCameraConfig:
        """Construct a DRRCameraConfig from a YAML/JSON mapping (top-level or 'camera' section)."""
        section_raw = data.get("camera", data)
        if section_raw is None:
            section: Mapping[str, Any] = {}
        elif isinstance(section_raw, Mapping):
            section = section_raw
        else:
            raise TypeError(
                f"Expected mapping for 'camera' section, got {type(section_raw).__name__}"
            )
        offset_raw = section.get("isocenter_offset_mm", (0.0, 0.0, 0.0))
        if (
            isinstance(offset_raw, (str, bytes))
            or not isinstance(offset_raw, Sequence)
            or len(offset_raw) != 3
        ):
            raise ValueError("isocenter_offset_mm must be a 3-element sequence")
        offset = (float(offset_raw[0]), float(offset_raw[1]), float(offset_raw[2]))
        output_size = section.get("output_size")
        if output_size is not None:
            if (
                isinstance(output_size, (str, bytes))
                or not isinstance(output_size, Sequence)
                or len(output_size) != 2
                or any(isinstance(v, bool) for v in output_size)
            ):
                raise ValueError("output_size must be a 2-element integer sequence")
            out_h, out_w = int(output_size[0]), int(output_size[1])
        else:
            raw_h = section.get("output_height", 512)
            raw_w = section.get("output_width", 512)
            if isinstance(raw_h, bool) or isinstance(raw_w, bool):
                raise ValueError(
                    "output_height and output_width must be positive integers"
                )
            out_h, out_w = int(raw_h), int(raw_w)
        raw_chunk = section.get("slab_chunk_steps", 16)
        if isinstance(raw_chunk, bool) or int(raw_chunk) <= 0:
            raise ValueError("slab_chunk_steps must be a positive integer")
        return cls(
            projection_mode=str(section.get("projection_mode", "perspective_pa")),
            sdd_mm=float(section.get("sdd_mm", 1800.0)),
            sod_mm=float(section.get("sod_mm", 1550.0)),
            detector_width_mm=float(section.get("detector_width_mm", 460.0)),
            detector_height_mm=float(section.get("detector_height_mm", 460.0)),
            output_height=out_h,
            output_width=out_w,
            ray_step_mm=float(section.get("ray_step_mm", 1.0)),
            centering_mode=str(section.get("centering_mode", "ribcage_center")),
            isocenter_offset_mm=offset,
            yaw_deg=float(section.get("yaw_deg", 0.0)),
            pitch_deg=float(section.get("pitch_deg", 0.0)),
            roll_deg=float(section.get("roll_deg", 0.0)),
            hu_min=float(section.get("hu_min", -1000.0)),
            hu_max=float(section.get("hu_max", 2000.0)),
            mu_water_per_mm=float(section.get("mu_water_per_mm", 0.02)),
            attenuation_mode=str(section.get("attenuation_mode", "beer_lambert_log")),
            mask_hit_threshold_mm=float(section.get("mask_hit_threshold_mm", 0.5)),
            slab_chunk_steps=int(raw_chunk),
        )


def load_drr_camera_config(path: str | Path) -> DRRCameraConfig:
    """Load and validate a locked PA DRR camera config YAML/JSON file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected mapping in DRR config file: {path}")
    return DRRCameraConfig.from_mapping(raw)


def load_drr_qa_config(path: str | Path) -> DRRQAConfig:
    """Load and validate DRR QA thresholds from a locked PA DRR config YAML/JSON file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected mapping in DRR config file: {path}")
    return DRRQAConfig.from_mapping(raw)


@dataclass(frozen=True)
class DRRQAConfig:
    """Quantitative quality-assurance thresholds implementing Protocol v1.1 §3.4."""

    min_valid_ribs: int = 16
    require_zero_dropped_ribs: bool = True
    min_rib_area_px: int = 20
    min_lr_separation_px: float = 40.0
    max_si_order_inversions: int = 1
    require_anatomical_overlap: bool = True
    min_overlap_pixels: int = 50
    min_bone_contrast_delta: float = 0.0
    min_p99_p1_dynamic_range: float = 0.5
    max_border_clipped_ribs: int = 4
    max_saturated_high_fraction: float = 0.05
    min_detector_clearance_mm: float = 0.0  # Anterior ribs must sit behind detector

    def __post_init__(self) -> None:
        if not _is_strict_int(self.min_valid_ribs) or not (
            0 <= self.min_valid_ribs <= len(LABELS)
        ):
            raise ValueError(
                f"min_valid_ribs must be an int in [0, {len(LABELS)}], got {self.min_valid_ribs!r}"
            )
        for int_name, int_val in (
            ("min_rib_area_px", self.min_rib_area_px),
            ("max_si_order_inversions", self.max_si_order_inversions),
            ("min_overlap_pixels", self.min_overlap_pixels),
            ("max_border_clipped_ribs", self.max_border_clipped_ribs),
        ):
            if not _is_strict_int(int_val) or int_val < 0:
                raise ValueError(
                    f"{int_name} must be a non-negative integer, got {int_val!r}"
                )
        for nonneg_name, nonneg_val in (
            ("min_lr_separation_px", self.min_lr_separation_px),
            ("min_p99_p1_dynamic_range", self.min_p99_p1_dynamic_range),
        ):
            if not math.isfinite(nonneg_val) or nonneg_val < 0.0:
                raise ValueError(
                    f"{nonneg_name} must be finite and non-negative, got {nonneg_val!r}"
                )
        for fin_name, fin_val in (
            ("min_bone_contrast_delta", self.min_bone_contrast_delta),
            ("min_detector_clearance_mm", self.min_detector_clearance_mm),
        ):
            if not math.isfinite(fin_val):
                raise ValueError(f"{fin_name} must be finite, got {fin_val!r}")
        if not math.isfinite(self.max_saturated_high_fraction) or not (
            0.0 <= self.max_saturated_high_fraction <= 1.0
        ):
            raise ValueError(
                "max_saturated_high_fraction must be finite and in [0.0, 1.0]"
            )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> DRRQAConfig:
        section_raw = data.get("qa", data)
        if section_raw is None:
            section: Mapping[str, Any] = {}
        elif isinstance(section_raw, Mapping):
            section = section_raw
        else:
            raise TypeError(
                f"Expected mapping for 'qa' section, got {type(section_raw).__name__}"
            )
        return cls(
            min_valid_ribs=int(section.get("min_valid_ribs", 16)),
            require_zero_dropped_ribs=bool(
                section.get("require_zero_dropped_ribs", True)
            ),
            min_rib_area_px=int(section.get("min_rib_area_px", 20)),
            min_lr_separation_px=float(section.get("min_lr_separation_px", 40.0)),
            max_si_order_inversions=int(section.get("max_si_order_inversions", 1)),
            require_anatomical_overlap=bool(
                section.get("require_anatomical_overlap", True)
            ),
            min_overlap_pixels=int(section.get("min_overlap_pixels", 50)),
            min_bone_contrast_delta=float(section.get("min_bone_contrast_delta", 0.0)),
            min_p99_p1_dynamic_range=float(
                section.get("min_p99_p1_dynamic_range", 0.5)
            ),
            max_border_clipped_ribs=int(section.get("max_border_clipped_ribs", 4)),
            max_saturated_high_fraction=float(
                section.get("max_saturated_high_fraction", 0.05)
            ),
            min_detector_clearance_mm=float(
                section.get("min_detector_clearance_mm", 0.0)
            ),
        )


@dataclass
class DRRRenderResult:
    """Output bundle from synchronous PA DRR rendering and 20-channel rib projection."""

    ct_id: str
    internal_id: str
    view_id: str
    split: str | None
    drr_attenuation: np.ndarray  # float32 (H, W) Beer-Lambert P = -ln(I/I0) = int mu dl
    drr_transmission: np.ndarray  # float32 (H, W) Beer-Lambert I/I0 = exp(-P)
    drr_uint16: np.ndarray  # uint16 (H, W) lossless linear quantization of attenuation
    uint16_scale_max: float  # Physical attenuation value corresponding to uint16=65535
    masks: np.ndarray  # uint8 (20, H, W) strictly {0, 1}, independent channels
    valid_channels: np.ndarray  # bool (20,)
    camera_config: DRRCameraConfig
    effective_geometry: dict[str, Any]
    overlap_stats: dict[str, Any]
    qa_status: str  # "valid" | "excluded"
    qa_checks: dict[str, Any]
    qa_reasons: list[str]
    qa_warnings: list[str]
    ct_sha256: str | None = None
    seg_sha256: str | None = None
    mask_path_length_mm: np.ndarray | None = None  # Optional float32 (20, H, W)

    @property
    def sample_id(self) -> str:
        return f"{self.internal_id}_{self.view_id}"


# ---------------------------------------------------------------------------
# Beer-Lambert Attenuation Physics
# ---------------------------------------------------------------------------


def hu_to_linear_attenuation(
    ct_hu: np.ndarray,
    *,
    hu_min: float = -1000.0,
    hu_max: float = 2000.0,
    mu_water_per_mm: float = 0.02,
) -> np.ndarray:
    """Convert CT Hounsfield Units (HU) to non-negative linear attenuation coefficients (mm^-1).

    Follows Beer-Lambert CT physics:
        ``mu(x, y, z) = mu_water * max(0, 1 + clip(HU, hu_min, hu_max) / 1000)``
    with air (``HU <= -1000``) mapped strictly to ``mu = 0.0``.
    """
    arr = np.asarray(ct_hu, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CT HU volume, got shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values found in CT HU volume")
    if hu_max <= hu_min:
        raise ValueError(f"hu_max ({hu_max}) must exceed hu_min ({hu_min})")
    if mu_water_per_mm <= 0 or not math.isfinite(mu_water_per_mm):
        raise ValueError(f"mu_water_per_mm must be positive, got {mu_water_per_mm}")

    clipped = np.clip(arr, np.float32(hu_min), np.float32(hu_max))
    mu = np.float32(mu_water_per_mm) * (np.float32(1.0) + clipped / np.float32(1000.0))
    np.maximum(mu, np.float32(0.0), out=mu)
    return mu


# ---------------------------------------------------------------------------
# PA Cone-Beam Camera Geometry in Canonical LPS Coordinates
# ---------------------------------------------------------------------------


def _rotation_matrix_lps(
    yaw_deg: float, pitch_deg: float, roll_deg: float
) -> np.ndarray:
    """Build 3x3 SO(3) rotation matrix R = Rz(yaw) @ Rx(pitch) @ Ry(roll) in LPS."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    ry = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]], dtype=np.float64)
    return rz @ rx @ ry


def compute_ribcage_bbox_mm(
    label_map_lps: np.ndarray,
    spacing_lps: tuple[float, float, float],
) -> dict[str, float] | None:
    """Compute physical 3D bounding box (in volume-local LPS mm) of target ribs R1..L10."""
    dx, dy, dz = spacing_lps
    fg_x = np.flatnonzero(label_map_lps.any(axis=(1, 2)))
    if fg_x.size == 0:
        return None
    fg_y = np.flatnonzero(label_map_lps.any(axis=(0, 2)))
    fg_z = np.flatnonzero(label_map_lps.any(axis=(0, 1)))
    x_min, x_max = float(fg_x[0] * dx), float((fg_x[-1] + 1) * dx)
    y_min, y_max = float(fg_y[0] * dy), float((fg_y[-1] + 1) * dy)
    z_min, z_max = float(fg_z[0] * dz), float((fg_z[-1] + 1) * dz)
    return {
        "x_min_mm": round(x_min, 2),
        "x_max_mm": round(x_max, 2),
        "y_min_mm": round(y_min, 2),
        "y_max_mm": round(y_max, 2),
        "z_min_mm": round(z_min, 2),
        "z_max_mm": round(z_max, 2),
        "span_x_mm": round(x_max - x_min, 2),
        "span_y_mm": round(y_max - y_min, 2),
        "span_z_mm": round(z_max - z_min, 2),
        "center_x_mm": round(0.5 * (x_min + x_max), 2),
        "center_y_mm": round(0.5 * (y_min + y_max), 2),
        "center_z_mm": round(0.5 * (z_min + z_max), 2),
    }


def _compute_active_attenuation_bbox_mm(
    mu_lps: np.ndarray,
    spacing_lps: tuple[float, float, float],
    *,
    mu_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Tight physical AABB of voxels with non-zero attenuation (accelerates ray marching exactly)."""
    dx, dy, dz = spacing_lps
    nx, ny, nz = mu_lps.shape
    nz_x = np.flatnonzero((mu_lps > mu_eps).any(axis=(1, 2)))
    if nz_x.size == 0:
        return np.zeros(3, dtype=np.float64), np.array(
            [nx * dx, ny * dy, nz * dz], dtype=np.float64
        )
    nz_y = np.flatnonzero((mu_lps > mu_eps).any(axis=(0, 2)))
    nz_z = np.flatnonzero((mu_lps > mu_eps).any(axis=(0, 1)))
    # Pad by 1 voxel on each side to preserve exact trilinear boundary support
    bmin = np.array(
        [
            max(0, int(nz_x[0]) - 1) * dx,
            max(0, int(nz_y[0]) - 1) * dy,
            max(0, int(nz_z[0]) - 1) * dz,
        ],
        dtype=np.float64,
    )
    bmax = np.array(
        [
            min(nx, int(nz_x[-1]) + 2) * dx,
            min(ny, int(nz_y[-1]) + 2) * dy,
            min(nz, int(nz_z[-1]) + 2) * dz,
        ],
        dtype=np.float64,
    )
    return bmin, bmax


def _ray_aabb_interval(
    ray_origins: torch.Tensor,
    ray_dirs: torch.Tensor,
    box_min: torch.Tensor,
    box_max: torch.Tensor,
    max_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized Kay-Kajiya ray-AABB slab intersection returning (t_enter, t_exit, hit_mask)."""
    eps = 1e-12
    safe_dir = torch.where(
        ray_dirs.abs() < eps,
        torch.where(
            ray_dirs >= 0,
            torch.full_like(ray_dirs, eps),
            -torch.full_like(ray_dirs, eps),
        ),
        ray_dirs,
    )
    inv_d = 1.0 / safe_dir
    t0 = (box_min - ray_origins) * inv_d
    t1 = (box_max - ray_origins) * inv_d
    tmin = torch.minimum(t0, t1).amax(dim=-1)
    tmax = torch.maximum(t0, t1).amin(dim=-1)
    t_enter = torch.clamp(tmin, min=0.0)
    t_exit = torch.minimum(tmax, max_t)
    hit = t_exit > t_enter
    return t_enter, t_exit, hit


def compute_pa_camera_rays(
    shape_lps: tuple[int, int, int],
    spacing_lps: tuple[float, float, float],
    config: DRRCameraConfig,
    *,
    isocenter_mm: tuple[float, float, float] | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Compute exact 3D PA camera source, detector grid, and unit ray vectors in LPS mm.

    Volume-local LPS coordinate frame:
    - ``x in [0, Nx*dx]``: Patient Right (0) -> Patient Left (Nx*dx) = viewer Left -> Right.
    - ``y in [0, Ny*dy]``: Anterior (0, detector) -> Posterior (Ny*dy, source).
    - ``z in [0, Nz*dz]``: Inferior (0) -> Superior (Nz*dz) = viewer Bottom -> Top.
    """
    dev = torch.device(device)
    nx, ny, nz = shape_lps
    dx, dy, dz = spacing_lps
    extent = np.array([nx * dx, ny * dy, nz * dz], dtype=np.float64)

    if isocenter_mm is None:
        iso = 0.5 * extent
    else:
        iso = np.asarray(isocenter_mm, dtype=np.float64)
    iso = iso + np.asarray(config.isocenter_offset_mm, dtype=np.float64)

    rot = _rotation_matrix_lps(config.yaw_deg, config.pitch_deg, config.roll_deg)

    # Canonical PA vectors at yaw=pitch=roll=0:
    # Source sits Posterior (+Y), detector sits Anterior (-Y),
    # u_axis = +X (Patient Right -> Left = viewer Left -> Right),
    # v_axis = -Z (Superior -> Inferior = viewer Top -> Bottom).
    source_mm = iso + rot @ np.array([0.0, config.sod_mm, 0.0], dtype=np.float64)
    det_center_mm = iso + rot @ np.array([0.0, -config.odd_mm, 0.0], dtype=np.float64)
    u_axis = rot @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v_axis = rot @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    central_ray_dir = rot @ np.array([0.0, -1.0, 0.0], dtype=np.float64)

    h, w = config.output_height, config.output_width
    pitch_u, pitch_v = config.pixel_pitch_mm
    u_coords = (
        torch.arange(w, device=dev, dtype=torch.float32) - (w - 1) / 2.0
    ) * pitch_u
    v_coords = (
        torch.arange(h, device=dev, dtype=torch.float32) - (h - 1) / 2.0
    ) * pitch_v

    det_center_t = torch.tensor(det_center_mm, device=dev, dtype=torch.float32)
    u_axis_t = torch.tensor(u_axis, device=dev, dtype=torch.float32)
    v_axis_t = torch.tensor(v_axis, device=dev, dtype=torch.float32)

    # Detector pixel centers (H, W, 3) in volume-local LPS mm
    det_points = (
        det_center_t.view(1, 1, 3)
        + u_coords.view(1, w, 1) * u_axis_t.view(1, 1, 3)
        + v_coords.view(h, 1, 1) * v_axis_t.view(1, 1, 3)
    )

    if config.projection_mode == "perspective_pa":
        source_t = torch.tensor(source_mm, device=dev, dtype=torch.float32)
        ray_origins = source_t.view(1, 1, 3).expand(h, w, 3)
        ray_vec = det_points - ray_origins
        ray_lengths = torch.linalg.norm(ray_vec, dim=-1)
        ray_dirs = ray_vec / ray_lengths.unsqueeze(-1)
    else:
        # Orthographic PA: parallel rays originating from source plane parallel to detector
        ray_dir_t = torch.tensor(central_ray_dir, device=dev, dtype=torch.float32)
        ray_dirs = ray_dir_t.view(1, 1, 3).expand(h, w, 3)
        ray_origins = det_points - config.sdd_mm * ray_dirs
        ray_lengths = torch.full((h, w), config.sdd_mm, device=dev, dtype=torch.float32)

    return {
        "ray_origins": ray_origins,  # (H, W, 3) float32
        "ray_dirs": ray_dirs,  # (H, W, 3) float32 unit vectors
        "ray_lengths": ray_lengths,  # (H, W) float32
        "isocenter_mm": iso,
        "source_mm": source_mm,
        "detector_center_mm": det_center_mm,
        "u_axis": u_axis,
        "v_axis": v_axis,
        "central_ray_dir": central_ray_dir,
        "volume_extent_mm": extent,
    }


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA device requested for DRR rendering, but CUDA is unavailable"
        )
    return dev


# ---------------------------------------------------------------------------
# Quantitative DRR Quality Assurance (Protocol v1.1 §3.4)
# ---------------------------------------------------------------------------


def compute_overlap_statistics(masks: np.ndarray) -> dict[str, Any]:
    """Quantify multi-rib 2D overlap across the 20 independent binary channels."""
    if masks.ndim != 3 or masks.shape[0] != len(LABELS):
        raise ValueError(f"Expected masks shape (20, H, W), got {masks.shape}")
    bin_masks = masks > 0
    stack_count = bin_masks.sum(axis=0, dtype=np.uint8)
    union_px = int((stack_count >= 1).sum())
    overlap_px = int((stack_count >= 2).sum())
    max_simul = int(stack_count.max()) if stack_count.size else 0

    pair_overlaps: list[tuple[int, str, str]] = []
    present_channels = [c for c in range(len(LABELS)) if bin_masks[c].any()]
    for i, c1 in enumerate(present_channels):
        m1 = bin_masks[c1]
        for c2 in present_channels[i + 1 :]:
            ov = int(np.logical_and(m1, bin_masks[c2]).sum())
            if ov > 0:
                pair_overlaps.append((ov, LABELS[c1], LABELS[c2]))
    pair_overlaps.sort(reverse=True)

    return {
        "rib_union_pixel_count": union_px,
        "overlap_pixel_count": overlap_px,
        "overlap_fraction_of_union": round(overlap_px / union_px, 4)
        if union_px > 0
        else 0.0,
        "max_overlapping_ribs": max_simul,
        "overlapping_pair_count": len(pair_overlaps),
        "top_overlapping_pairs": [
            {"pair": f"{a}&{b}", "pixels": px} for px, a, b in pair_overlaps[:8]
        ],
    }


def evaluate_drr_qa(
    drr_attenuation: np.ndarray,
    masks: np.ndarray,
    valid_channels_3d: np.ndarray,
    camera_config: DRRCameraConfig,
    effective_geometry: Mapping[str, Any],
    qa_config: DRRQAConfig | None = None,
) -> tuple[str, dict[str, Any], list[str], list[str]]:
    """Evaluate all 6 Protocol v1.1 §3.4 QC criteria on a rendered PA DRR + 20-channel masks."""
    cfg = qa_config or DRRQAConfig()
    reasons: list[str] = []
    warnings: list[str] = []

    if drr_attenuation.ndim != 2 or min(drr_attenuation.shape) <= 0:
        raise ValueError(
            f"Expected non-empty 2D drr_attenuation, got shape={drr_attenuation.shape}"
        )
    h, w = drr_attenuation.shape
    if masks.shape != (len(LABELS), h, w):
        raise ValueError(
            f"Expected masks shape ({len(LABELS)}, {h}, {w}), got {masks.shape}"
        )
    valid_3d = np.asarray(valid_channels_3d, dtype=bool)
    if valid_3d.shape != (len(LABELS),):
        raise ValueError(
            f"Expected valid_channels_3d shape ({len(LABELS)},), got {valid_3d.shape}"
        )
    finite_ok = bool(np.isfinite(drr_attenuation).all())
    if not finite_ok:
        reasons.append("non_finite_drr_pixels")
        return (
            "excluded",
            {
                "finite": False,
                "overlap_stats": compute_overlap_statistics(masks),
            },
            reasons,
            warnings,
        )

    # 1. Intensity, dynamic range & saturation checks (Artifact & Polarity check)
    p1, p5, p50, p95, p99 = (
        float(v) for v in np.percentile(drr_attenuation, [1, 5, 50, 95, 99])
    )
    d_min = float(drr_attenuation.min())
    d_max = float(drr_attenuation.max())
    dyn_range = p99 - p1
    if d_max <= d_min:
        reasons.append("constant_drr_image")
    elif dyn_range < cfg.min_p99_p1_dynamic_range:
        reasons.append("low_drr_dynamic_range")

    sat_high_frac = (
        float((drr_attenuation >= (d_max - 1e-6)).mean()) if d_max > d_min else 1.0
    )
    if sat_high_frac > cfg.max_saturated_high_fraction:
        reasons.append("excessive_high_intensity_saturation")

    # 2. Projection completeness & border clipping check
    bin_masks = masks > 0
    area_px = {LABELS[c]: int(bin_masks[c].sum()) for c in range(len(LABELS))}
    valid_2d = np.array(
        [area_px[LABELS[c]] >= cfg.min_rib_area_px for c in range(len(LABELS))],
        dtype=bool,
    )

    dropped_3d_ribs = [
        LABELS[c] for c in range(len(LABELS)) if valid_3d[c] and not valid_2d[c]
    ]
    if dropped_3d_ribs and cfg.require_zero_dropped_ribs:
        reasons.append("dropped_3d_ribs_in_projection")

    n_valid_2d = int(valid_2d.sum())
    if n_valid_2d == 0:
        reasons.append("empty_projected_rib_masks")
    elif n_valid_2d < cfg.min_valid_ribs:
        reasons.append("insufficient_projected_ribs")

    border_clipped_ribs: list[str] = []
    for c in range(len(LABELS)):
        m = bin_masks[c]
        if not m.any():
            continue
        touches_border = bool(
            m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any()
        )
        if touches_border:
            border_clipped_ribs.append(LABELS[c])
    if len(border_clipped_ribs) > cfg.max_border_clipped_ribs:
        reasons.append("excessive_detector_border_clipping")
    elif border_clipped_ribs:
        warnings.append("border_touching_ribs:" + ",".join(border_clipped_ribs))

    # Detector clearance behind anterior ribs
    clearance_mm = effective_geometry.get("detector_clearance_from_ant_rib_mm")
    if clearance_mm is not None and float(clearance_mm) < cfg.min_detector_clearance_mm:
        reasons.append("anterior_ribs_intersect_detector_plane")

    # 3. Radiological PA Orientation & Channel Index Integrity
    #    R1..R10 (ch 0..9) -> viewer LEFT (smaller x); L1..L10 (ch 10..19) -> viewer RIGHT (larger x)
    #    Superior (rib 1) -> viewer TOP (smaller y); Inferior (rib 10) -> viewer BOTTOM (larger y)
    centroids_2d: dict[str, list[float]] = {}
    for c, name in enumerate(LABELS):
        if not bin_masks[c].any():
            continue
        yy, xx = np.nonzero(bin_masks[c])
        centroids_2d[name] = [round(float(xx.mean()), 2), round(float(yy.mean()), 2)]

    r_xs = [centroids_2d[f"R{i}"][0] for i in range(1, 11) if f"R{i}" in centroids_2d]
    l_xs = [centroids_2d[f"L{i}"][0] for i in range(1, 11) if f"L{i}" in centroids_2d]
    wrapped_yaw_deg = ((camera_config.yaw_deg + 180.0) % 360.0) - 180.0
    is_frontal_pa = abs(wrapped_yaw_deg) < 45.0
    lr_sep_px: float | None = None
    side_swapped_ribs: list[str] = []
    if r_xs and l_xs:
        lr_sep_px = float(np.mean(l_xs) - np.mean(r_xs))
        # At standard PA (|wrapped yaw| < 45 deg), Patient Left MUST lie on viewer Right (larger x).
        if is_frontal_pa:
            if lr_sep_px < cfg.min_lr_separation_px:
                reasons.append("pa_left_right_orientation_violation")
            mid_x = 0.5 * (float(np.mean(l_xs)) + float(np.mean(r_xs)))
            for i in range(1, 11):
                rn, ln = f"R{i}", f"L{i}"
                if rn in centroids_2d and ln in centroids_2d:
                    if (
                        centroids_2d[ln][0] - centroids_2d[rn][0]
                    ) < cfg.min_lr_separation_px:
                        side_swapped_ribs.extend([rn, ln])
                elif rn in centroids_2d and centroids_2d[rn][0] >= mid_x:
                    side_swapped_ribs.append(rn)
                elif ln in centroids_2d and centroids_2d[ln][0] <= mid_x:
                    side_swapped_ribs.append(ln)
            if (
                side_swapped_ribs
                and "pa_left_right_orientation_violation" not in reasons
            ):
                reasons.append("per_rib_pa_side_mismatch")

    pitch_x, pitch_y = camera_config.pixel_pitch_mm
    mean_pitch_mm = 0.5 * (pitch_x + pitch_y)
    # Physical SI-order noise tolerance (~3.59 mm = 4.0 px at locked 460 mm / 512 px detector)
    si_tol_px = max(1.0, (4.0 * (460.0 / 512.0)) / pitch_y)

    si_inversions = {"R": 0, "L": 0}
    top_above_bottom: dict[str, bool | None] = {"R": None, "L": None}
    for side in ("R", "L"):
        present = [
            (i, centroids_2d[f"{side}{i}"][1])
            for i in range(1, 11)
            if f"{side}{i}" in centroids_2d
        ]
        if len(present) >= 2:
            # Smaller row y = Superior (top of image)
            top_above_bottom[side] = present[0][1] < present[-1][1]
            if not top_above_bottom[side]:
                reasons.append(f"superior_inferior_inverted_{side}")
            for (_, y_upper), (_, y_lower) in itertools.pairwise(present):
                if y_upper > y_lower + si_tol_px:
                    si_inversions[side] += 1
            if si_inversions[side] > cfg.max_si_order_inversions:
                reasons.append(f"superior_inferior_order_violation_{side}")

    # 4. Anatomical Overlap Preservation Check
    overlap_stats = compute_overlap_statistics(masks)
    if cfg.require_anatomical_overlap and (
        overlap_stats["overlap_pixel_count"] < cfg.min_overlap_pixels
        or overlap_stats["max_overlapping_ribs"] < 2
    ):
        reasons.append("insufficient_anatomical_rib_overlap")

    # 5. Registration & Polarity Alignment Check (Bones must be locally brighter than surrounding tissue)
    rib_union = bin_masks.any(axis=0)
    bone_mean: float | None = None
    intercostal_mean: float | None = None
    bone_contrast_delta: float | None = None
    local_hp_bone_contrast: float | None = None
    rib_bbox_coverage: dict[str, float] = {}
    if rib_union.any():
        yy_u, xx_u = np.nonzero(rib_union)
        y0, y1 = int(yy_u.min()), int(yy_u.max())
        x0, x1 = int(xx_u.min()), int(xx_u.max())
        rib_bbox_coverage = {
            "x_min_px": x0,
            "x_max_px": x1,
            "y_min_px": y0,
            "y_max_px": y1,
            "width_fraction": round((x1 - x0 + 1) / float(w), 4),
            "height_fraction": round((y1 - y0 + 1) / float(h), 4),
        }
        # Local intercostal ring: dilate rib union by ~6.29 mm (7 px at 460 mm / 512 px) minus rib union
        dilate_r = max(2, round((7.0 * (460.0 / 512.0)) / mean_pitch_mm))
        k_size = 2 * dilate_r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        dilated = cv2.dilate(rib_union.astype(np.uint8), kernel) > 0
        local_bg = dilated & (~rib_union) & (drr_attenuation > 0.05)
        bone_mean = float(drr_attenuation[rib_union].mean())
        if local_bg.any():
            intercostal_mean = float(drr_attenuation[local_bg].mean())
            bone_contrast_delta = bone_mean - intercostal_mean

        # Local high-pass ridge contrast: immune to low-frequency mediastinum/liver gradients,
        # strictly positive for MONOCHROME2 aligned bone, negative for inverted polarity or shifted mask.
        # Scale Gaussian sigma physically (~6.29 mm = 7.0 px at locked 460 mm / 512 px detector)
        # so multi-resolution renders preserve consistent spatial frequency selectivity.
        sigma_px = max(1.5, (7.0 * (460.0 / 512.0)) / mean_pitch_mm)
        blurred = cv2.GaussianBlur(
            drr_attenuation.astype(np.float32), (0, 0), sigmaX=sigma_px
        )
        local_hp_bone_contrast = float((drr_attenuation - blurred)[rib_union].mean())
        if local_hp_bone_contrast <= cfg.min_bone_contrast_delta:
            reasons.append("inverted_contrast_or_mask_misregistration")

    # 6. Soft Cardiac Asymmetry Check (Patient Left = viewer Right tends to have higher attenuation)
    cardiac_asym: float | None = None
    if rib_union.any() and is_frontal_pa:
        mid_col = round(
            0.5 * (rib_bbox_coverage["x_min_px"] + rib_bbox_coverage["x_max_px"])
        )
        y_lo = rib_bbox_coverage["y_min_px"] + int(
            0.35 * (rib_bbox_coverage["y_max_px"] - rib_bbox_coverage["y_min_px"])
        )
        y_hi = rib_bbox_coverage["y_min_px"] + int(
            0.80 * (rib_bbox_coverage["y_max_px"] - rib_bbox_coverage["y_min_px"])
        )
        half_w = max(
            8,
            int(0.35 * (rib_bbox_coverage["x_max_px"] - rib_bbox_coverage["x_min_px"])),
        )
        right_lung_box = drr_attenuation[y_lo:y_hi, max(0, mid_col - half_w) : mid_col]
        left_lung_box = drr_attenuation[y_lo:y_hi, mid_col : min(w, mid_col + half_w)]
        if right_lung_box.size > 0 and left_lung_box.size > 0:
            cardiac_asym = round(float(left_lung_box.mean() - right_lung_box.mean()), 4)

    qa_status = "excluded" if reasons else "valid"
    qa_checks = {
        "finite": finite_ok,
        "intensity_stats": {
            "min": round(d_min, 4),
            "p1": round(p1, 4),
            "p5": round(p5, 4),
            "p50": round(p50, 4),
            "p95": round(p95, 4),
            "p99": round(p99, 4),
            "max": round(d_max, 4),
            "p99_minus_p1": round(dyn_range, 4),
            "high_saturation_fraction": round(sat_high_frac, 6),
        },
        "projection_completeness": {
            "valid_3d_ribs": int(valid_3d.sum()),
            "valid_2d_ribs": n_valid_2d,
            "dropped_3d_ribs": dropped_3d_ribs,
            "border_clipped_ribs": border_clipped_ribs,
            "rib_area_px": area_px,
            "rib_bbox_coverage": rib_bbox_coverage,
        },
        "orientation_integrity": {
            "lr_separation_px": round(lr_sep_px, 2) if lr_sep_px is not None else None,
            "side_swapped_ribs": side_swapped_ribs,
            "si_order_inversions": si_inversions,
            "top_above_bottom": top_above_bottom,
            "cardiac_left_minus_right_attenuation": cardiac_asym,
            "rib_centroids_2d_px": centroids_2d,
        },
        "registration_contrast": {
            "rib_mean_attenuation": round(bone_mean, 4)
            if bone_mean is not None
            else None,
            "intercostal_bg_mean_attenuation": round(intercostal_mean, 4)
            if intercostal_mean is not None
            else None,
            "bone_minus_intercostal_delta": round(bone_contrast_delta, 4)
            if bone_contrast_delta is not None
            else None,
            "local_highpass_bone_contrast": round(local_hp_bone_contrast, 5)
            if local_hp_bone_contrast is not None
            else None,
        },
        "overlap_stats": overlap_stats,
    }
    return qa_status, qa_checks, reasons, warnings


# ---------------------------------------------------------------------------
# Synchronous PA Cone-Beam Ray-Casting Renderer
# ---------------------------------------------------------------------------


def _accumulate_rib_path_lengths_dense(
    path_len_flat: torch.Tensor,
    lbl: torch.Tensor,
    ws: torch.Tensor,
    num_channels: int,
    h: int,
    w: int,
    *,
    uniform_step_width: float | None = None,
) -> None:
    """Deterministic per-channel rib path-length accumulation with zero atomics/index_put_.

    Safe on CUDA under ``torch.use_deterministic_algorithms(True)`` across all PyTorch versions.
    """
    path_len_3d = path_len_flat.view(num_channels, h, w)
    if uniform_step_width is not None:
        w_scale = float(uniform_step_width)
        for ch in range(num_channels):
            path_len_3d[ch] += (lbl == (ch + 1)).sum(dim=0, dtype=torch.int32).to(
                torch.float32
            ) * w_scale
    else:
        for ch in range(num_channels):
            path_len_3d[ch] += ((lbl == (ch + 1)).to(torch.float32) * ws).sum(dim=0)


def render_pa_drr(
    volume: RibSegVolume,
    config: DRRCameraConfig | None = None,
    *,
    view_id: str = "pa_00",
    qa_config: DRRQAConfig | None = None,
    device: str | torch.device = "auto",
    return_path_lengths: bool = False,
) -> DRRRenderResult:
    """Render a 2D PA-like Beer-Lambert DRR and synchronous 20-channel binary rib masks.

    Consumes Task 1's canonical LPS ``RibSegVolume`` directly without guessing orientation
    or label encoding. Traces identical 3D cone-beam rays through both the CT linear
    attenuation volume and the 20-rib label volume in memory-bounded chunks.
    """
    t0 = time.perf_counter()
    validate_view_id(view_id)
    cfg = config or DRRCameraConfig()
    dev = _resolve_device(device)

    if tuple(volume.orientation) != TARGET_ORIENTATION:
        raise ValueError(
            f"DRR renderer requires canonical LPS orientation {TARGET_ORIENTATION}, "
            f"got {volume.orientation}"
        )
    if (
        volume.ct_lps.ndim != 3
        or min(volume.ct_lps.shape) <= 0
        or volume.label_map_lps.shape != volume.ct_lps.shape
    ):
        raise ValueError(
            f"Misaligned or empty 3D CT/label shapes: ct={volume.ct_lps.shape}, "
            f"label={volume.label_map_lps.shape}"
        )
    if len(volume.spacing_lps) != 3:
        raise ValueError(f"Expected 3-element spacing_lps, got {volume.spacing_lps!r}")
    dx, dy, dz = (float(s) for s in volume.spacing_lps)
    if not all(math.isfinite(s) and s > 0.0 for s in (dx, dy, dz)):
        raise ValueError(
            f"spacing_lps must contain 3 finite positive values, got {volume.spacing_lps!r}"
        )
    valid_3d = np.asarray(volume.valid_channels, dtype=bool)
    if valid_3d.shape != (len(LABELS),):
        raise ValueError(
            f"Expected valid_channels shape ({len(LABELS)},), got {valid_3d.shape}"
        )
    if not (
        np.issubdtype(volume.label_map_lps.dtype, np.integer)
        or volume.label_map_lps.dtype == np.bool_
    ):
        raise ValueError(
            f"label_map_lps must have integer dtype with values in 0..{len(LABELS)}, "
            f"got dtype={volume.label_map_lps.dtype}"
        )
    lbl_min = int(volume.label_map_lps.min())
    lbl_max = int(volume.label_map_lps.max())
    if lbl_min < 0 or lbl_max > len(LABELS):
        raise ValueError(
            f"label_map_lps values must be mapped into 0..{len(LABELS)} "
            f"(use map_ribseg_v2_labels first), got range [{lbl_min}, {lbl_max}]"
        )

    nx, ny, nz = volume.ct_lps.shape
    lx, ly, lz = nx * dx, ny * dy, nz * dz

    # 1. Beer-Lambert HU -> linear attenuation (mm^-1)
    mu_lps = hu_to_linear_attenuation(
        volume.ct_lps,
        hu_min=cfg.hu_min,
        hu_max=cfg.hu_max,
        mu_water_per_mm=cfg.mu_water_per_mm,
    )

    # 2. Resolve physical isocenter in volume-local LPS mm
    rib_bbox = compute_ribcage_bbox_mm(volume.label_map_lps, (dx, dy, dz))
    if cfg.centering_mode == "ribcage_center" and rib_bbox is not None:
        iso_mm = (
            rib_bbox["center_x_mm"],
            rib_bbox["center_y_mm"],
            rib_bbox["center_z_mm"],
        )
    else:
        iso_mm = (0.5 * lx, 0.5 * ly, 0.5 * lz)

    cam = compute_pa_camera_rays(
        (nx, ny, nz),
        (dx, dy, dz),
        cfg,
        isocenter_mm=iso_mm,
        device=dev,
    )
    ray_origins: torch.Tensor = cam["ray_origins"]  # (H, W, 3)
    ray_dirs: torch.Tensor = cam["ray_dirs"]  # (H, W, 3)
    ray_lengths: torch.Tensor = cam["ray_lengths"]  # (H, W)

    # 3. Tight ray integration interval over non-zero attenuation bounding box (exact!)
    active_bmin_np, active_bmax_np = _compute_active_attenuation_bbox_mm(
        mu_lps, (dx, dy, dz)
    )
    # Ensure rib bounding box is included in the integration slab even if rib HU were synthetic/low
    if rib_bbox is not None:
        rib_bmin = np.array(
            [rib_bbox["x_min_mm"], rib_bbox["y_min_mm"], rib_bbox["z_min_mm"]],
            dtype=np.float64,
        )
        rib_bmax = np.array(
            [rib_bbox["x_max_mm"], rib_bbox["y_max_mm"], rib_bbox["z_max_mm"]],
            dtype=np.float64,
        )
        active_bmin_np = np.minimum(active_bmin_np, rib_bmin)
        active_bmax_np = np.maximum(active_bmax_np, rib_bmax)

    box_min_t = torch.tensor(active_bmin_np, device=dev, dtype=torch.float32)
    box_max_t = torch.tensor(active_bmax_np, device=dev, dtype=torch.float32)
    t_enter, t_exit, hit_mask = _ray_aabb_interval(
        ray_origins, ray_dirs, box_min_t, box_max_t, ray_lengths
    )

    h, w = cfg.output_height, cfg.output_width
    num_channels = len(LABELS)
    line_integral = torch.zeros((h, w), device=dev, dtype=torch.float32)
    path_len_flat = torch.zeros(num_channels * h * w, device=dev, dtype=torch.float32)

    if bool(hit_mask.any()):
        t_start = float(t_enter[hit_mask].min().item())
        t_end = float(t_exit[hit_mask].max().item())
        span_t = max(t_end - t_start, 1e-6)
        # Exact composite midpoint quadrature: fixed interior step dt=cfg.ray_step_mm
        # plus an exact trailing partial step so span_t is integrated with zero overshoot
        # and interior rib chord lengths never suffer dt_eff < mask_hit_threshold_mm jumps.
        n_full = math.floor(span_t / cfg.ray_step_mm)
        rem = span_t - n_full * cfg.ray_step_mm
        step_widths_list = [cfg.ray_step_mm] * n_full
        if rem > 1e-5 or not step_widths_list:
            step_widths_list.append(max(rem, 1e-6))
        step_widths_np = np.asarray(step_widths_list, dtype=np.float32)
        cum_edges_np = np.cumsum(step_widths_np, dtype=np.float64)
        t_samples_np = (
            t_start + cum_edges_np - 0.5 * step_widths_np.astype(np.float64)
        ).astype(np.float32)
        t_samples_cpu = t_samples_np.tolist()
        step_widths = torch.from_numpy(step_widths_np).to(dev)
        t_samples = torch.from_numpy(t_samples_np).to(dev)
        min_ray_len = float(ray_lengths.min().item())
        n_steps = int(step_widths_np.size)
        dt_eff = span_t / float(n_steps)

        # Coronal-contiguous layout (1, 1, D=Ny, H=Nz, W=Nx) yields ~2-7x better cache locality
        mu_yzx = np.ascontiguousarray(mu_lps.transpose(1, 2, 0))
        del mu_lps
        mu_5d = torch.from_numpy(mu_yzx).to(dev).unsqueeze(0).unsqueeze(0)

        label_yzx = np.ascontiguousarray(volume.label_map_lps.transpose(1, 2, 0))
        label_3d = torch.from_numpy(label_yzx).to(dev)
        if dev.type != "cpu":
            del mu_yzx, label_yzx

        # Optional tight ray interval for rib mask sampling (skip steps outside rib AABB!)
        rib_t_start = float("inf")
        rib_t_end = float("-inf")
        if rib_bbox is not None:
            rt_enter, rt_exit, r_hit = _ray_aabb_interval(
                ray_origins,
                ray_dirs,
                torch.tensor(
                    [rib_bbox["x_min_mm"], rib_bbox["y_min_mm"], rib_bbox["z_min_mm"]],
                    device=dev,
                    dtype=torch.float32,
                ),
                torch.tensor(
                    [rib_bbox["x_max_mm"], rib_bbox["y_max_mm"], rib_bbox["z_max_mm"]],
                    device=dev,
                    dtype=torch.float32,
                ),
                ray_lengths,
            )
            if bool(r_hit.any()):
                rib_t_start = float(rt_enter[r_hit].min().item()) - cfg.ray_step_mm
                rib_t_end = float(rt_exit[r_hit].max().item()) + cfg.ray_step_mm

        inv_half_lx = 2.0 / lx
        inv_half_ly = 2.0 / ly
        inv_half_lz = 2.0 / lz
        inv_dx = 1.0 / dx
        inv_dy = 1.0 / dy
        inv_dz = 1.0 / dz
        hw = h * w

        ox = ray_origins[..., 0].unsqueeze(0)  # (1, H, W)
        oy = ray_origins[..., 1].unsqueeze(0)
        oz = ray_origins[..., 2].unsqueeze(0)
        dx_r = ray_dirs[..., 0].unsqueeze(0)
        dy_r = ray_dirs[..., 1].unsqueeze(0)
        dz_r = ray_dirs[..., 2].unsqueeze(0)
        ray_len_u = ray_lengths.unsqueeze(0)

        chunk = cfg.slab_chunk_steps
        with torch.no_grad():
            for s0 in range(0, n_steps, chunk):
                s1 = min(s0 + chunk, n_steps)
                ts = t_samples[s0:s1].view(-1, 1, 1)  # (C, 1, 1)
                ws = step_widths[s0:s1].view(-1, 1, 1)  # (C, 1, 1)
                qx = ox + ts * dx_r  # (C, H, W)
                qy = oy + ts * dy_r
                qz = oz + ts * dz_r

                chunk_t_min = float(t_samples_cpu[s0])
                chunk_t_max = float(t_samples_cpu[s1 - 1])
                need_det_clip = chunk_t_max > min_ray_len

                # Guard against rays terminating at detector inside CT air margin
                before_det = (ts <= ray_len_u) if need_det_clip else None

                # (A) Continuous Beer-Lambert trilinear sampling on coronal-contiguous volume
                #     grid[..., 0] = W (X/L), grid[..., 1] = H (Z/S), grid[..., 2] = D (Y/P)
                gx = qx * inv_half_lx - 1.0
                gz = qz * inv_half_lz - 1.0
                gy = qy * inv_half_ly - 1.0
                grid = torch.stack((gx, gz, gy), dim=-1).unsqueeze(0)  # (1, C, H, W, 3)

                sampled_mu = F.grid_sample(
                    mu_5d,
                    grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )[0, 0]
                if before_det is not None:
                    sampled_mu = sampled_mu * before_det.to(sampled_mu.dtype)
                line_integral += (sampled_mu * ws).sum(dim=0)

                # (B) Synchronous 20-channel rib ray-hit accumulation on EXACT SAME (qx, qy, qz)
                if chunk_t_max >= rib_t_start and chunk_t_min <= rib_t_end:
                    ix = torch.floor(qx * inv_dx).long()
                    iy = torch.floor(qy * inv_dy).long()
                    iz = torch.floor(qz * inv_dz).long()
                    in_bounds = (
                        (ix >= 0)
                        & (ix < nx)
                        & (iy >= 0)
                        & (iy < ny)
                        & (iz >= 0)
                        & (iz < nz)
                    )
                    if before_det is not None:
                        in_bounds = in_bounds & before_det
                    lbl = label_3d[
                        iy.clamp(0, ny - 1),
                        iz.clamp(0, nz - 1),
                        ix.clamp(0, nx - 1),
                    ]
                    # Zero out out-of-bounds hits
                    lbl = torch.where(in_bounds, lbl, torch.zeros_like(lbl))
                    if dev.type == "cuda":
                        chunk_widths = step_widths_list[s0:s1]
                        uniform_w = (
                            chunk_widths[0]
                            if all(w_i == chunk_widths[0] for w_i in chunk_widths)
                            else None
                        )
                        _accumulate_rib_path_lengths_dense(
                            path_len_flat,
                            lbl,
                            ws,
                            num_channels,
                            h,
                            w,
                            uniform_step_width=uniform_w,
                        )
                    else:
                        nz_idx = torch.nonzero(
                            lbl, as_tuple=False
                        )  # (K, 3): (step, r, c)
                        if nz_idx.numel() > 0:
                            s_hit = nz_idx[:, 0]
                            r_hit_px = nz_idx[:, 1]
                            c_hit_px = nz_idx[:, 2]
                            ch_hit = lbl[s_hit, r_hit_px, c_hit_px].long() - 1
                            w_hit = step_widths[s0:s1][s_hit]
                            flat_bin = ch_hit * hw + r_hit_px * w + c_hit_px
                            path_len_flat.index_add_(0, flat_bin, w_hit)
    else:
        t_start, t_end, n_steps, dt_eff = 0.0, 0.0, 0, cfg.ray_step_mm

    # 4. Exact Beer-Lambert transmission & optical density (log-attenuation)
    line_integral_np = line_integral.detach().cpu().numpy().astype(np.float32)
    transmission_np = np.exp(-np.clip(line_integral_np, 0.0, 80.0)).astype(np.float32)
    # Exact optical density D = -ln(I / I0) = line_integral (bone bright, lung air dark)
    drr_attenuation_np = line_integral_np

    scale_max = float(drr_attenuation_np.max())
    if math.isfinite(scale_max) and scale_max > 0.0:
        drr_u16 = np.clip(
            np.round((drr_attenuation_np / scale_max) * 65535.0), 0.0, 65535.0
        ).astype(np.uint16)
    else:
        scale_max = 1.0
        drr_u16 = np.zeros((h, w), dtype=np.uint16)

    # 5. Independent 20-channel binary masks via calibrated physical chord length threshold
    path_len_mm_np = (
        path_len_flat.detach()
        .cpu()
        .numpy()
        .reshape(num_channels, h, w)
        .astype(np.float32)
    )
    masks_np = (
        (path_len_mm_np > 0.0) & (path_len_mm_np >= cfg.mask_hit_threshold_mm - 1e-5)
    ).astype(np.uint8)
    # Never emit positive mask pixels on channels marked invalid/unverified in 3D GT
    if not bool(valid_3d.all()):
        masks_np[~valid_3d] = 0
    valid_channels_2d = np.logical_and(
        valid_3d,
        masks_np.reshape(num_channels, -1).any(axis=1),
    )

    # 6. Physical camera geometry telemetry (rotation-invariant projection along central ray)
    mag_ant: float | None = None
    mag_post: float | None = None
    clearance_mm: float | None = None
    if rib_bbox is not None:
        corners = np.array(
            list(
                itertools.product(
                    (rib_bbox["x_min_mm"], rib_bbox["x_max_mm"]),
                    (rib_bbox["y_min_mm"], rib_bbox["y_max_mm"]),
                    (rib_bbox["z_min_mm"], rib_bbox["z_max_mm"]),
                )
            ),
            dtype=np.float64,
        )
        n_ray = np.asarray(cam["central_ray_dir"], dtype=np.float64)
        src_pt = np.asarray(cam["source_mm"], dtype=np.float64)
        det_pt = np.asarray(cam["detector_center_mm"], dtype=np.float64)
        d_from_src = (corners - src_pt[None, :]) @ n_ray
        clearances = (det_pt[None, :] - corners) @ n_ray
        clearance_mm = round(float(clearances.min()), 2)
        if cfg.projection_mode == "perspective_pa":
            d_detector_side = float(d_from_src.max())  # Anterior ribs in PA
            d_source_side = float(d_from_src.min())  # Posterior ribs in PA
            if d_detector_side > 1.0:
                mag_ant = round(cfg.sdd_mm / d_detector_side, 4)
            if d_source_side > 1.0:
                mag_post = round(cfg.sdd_mm / d_source_side, 4)
        else:
            mag_ant = 1.0
            mag_post = 1.0

    elapsed = time.perf_counter() - t0
    effective_geometry: dict[str, Any] = {
        "renderer_version": RENDERER_VERSION,
        "projection_mode": cfg.projection_mode,
        "centering_mode": cfg.centering_mode,
        "volume_shape_lps": [int(nx), int(ny), int(nz)],
        "volume_spacing_lps_mm": [round(dx, 6), round(dy, 6), round(dz, 6)],
        "volume_extent_mm": [round(lx, 2), round(ly, 2), round(lz, 2)],
        "ribcage_bbox_lps_mm": rib_bbox,
        "isocenter_lps_mm": [round(float(v), 2) for v in cam["isocenter_mm"]],
        "source_lps_mm": [round(float(v), 2) for v in cam["source_mm"]],
        "detector_center_lps_mm": [
            round(float(v), 2) for v in cam["detector_center_mm"]
        ],
        "camera_angles_deg": {
            "yaw": cfg.yaw_deg,
            "pitch": cfg.pitch_deg,
            "roll": cfg.roll_deg,
        },
        "sdd_mm": cfg.sdd_mm,
        "sod_mm": cfg.sod_mm,
        "odd_mm": round(cfg.odd_mm, 2),
        "detector_size_mm": [cfg.detector_width_mm, cfg.detector_height_mm],
        "detector_pitch_mm": [round(p, 5) for p in cfg.pixel_pitch_mm],
        "magnification_isocenter": round(cfg.nominal_magnification, 4),
        "magnification_anterior_rib": mag_ant,
        "magnification_posterior_rib": mag_post,
        "detector_clearance_from_ant_rib_mm": clearance_mm,
        "ray_t_range_mm": [round(t_start, 2), round(t_end, 2)],
        "num_ray_steps": int(n_steps),
        "effective_dt_mm": round(float(dt_eff), 5),
        "device": str(dev),
        "render_time_sec": round(elapsed, 3),
    }

    # 7. Quantitative 6-point Protocol v1.1 §3.4 QA verification
    qa_status, qa_checks, qa_reasons, qa_warnings = evaluate_drr_qa(
        drr_attenuation_np,
        masks_np,
        volume.valid_channels,
        cfg,
        effective_geometry,
        qa_config=qa_config,
    )

    return DRRRenderResult(
        ct_id=volume.ct_id,
        internal_id=volume.internal_id,
        view_id=view_id,
        split=volume.split,
        drr_attenuation=drr_attenuation_np,
        drr_transmission=transmission_np,
        drr_uint16=drr_u16,
        uint16_scale_max=scale_max,
        masks=masks_np,
        valid_channels=valid_channels_2d,
        camera_config=cfg,
        effective_geometry=effective_geometry,
        overlap_stats=qa_checks["overlap_stats"],
        qa_status=qa_status,
        qa_checks=qa_checks,
        qa_reasons=qa_reasons,
        qa_warnings=qa_warnings,
        ct_sha256=volume.audit.checksums.get("ct_sha256") if volume.audit else None,
        seg_sha256=volume.audit.checksums.get("seg_sha256") if volume.audit else None,
        mask_path_length_mm=path_len_mm_np if return_path_lengths else None,
    )


# ---------------------------------------------------------------------------
# Multi-Panel Visual QA Overlay Generator (Protocol v1.1 §3.4)
# ---------------------------------------------------------------------------


def save_drr_qa_overlay(
    result: DRRRenderResult,
    output_path: str | Path,
) -> Path:
    """Save a 4-panel diagnostic QA PNG verifying PA realism, orientation, registration & overlap.

    - Panel 1: Clean PA DRR (P1/P99 radiological window matching S1 preprocessing, R/L markers).
    - Panel 2: PA DRR + 20-channel color-coded rib outlines & names (R1-R10 cool, L1-L10 warm).
    - Panel 3: Anatomical Overlap Map (1 rib = cyan/teal, >=2 overlapping ribs = bright magenta).
    - Panel 4: 2x Zoom on mid-thorax rib crossings (R3-R7) with crisp 1-px bone boundary outlines.
    """
    drr = result.drr_attenuation
    masks = result.masks
    h, w = drr.shape

    p1, p99 = (float(v) for v in np.percentile(drr, [1, 99]))
    base_u8 = _window_to_u8(drr, p1, p99)
    panel_1 = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2RGB)

    # Panel 2: 20-channel outlines + labels
    panel_2 = panel_1.copy()
    label_pts: list[tuple[int, int, str, tuple[int, int, int]]] = []
    for c, name in enumerate(LABELS):
        m = masks[c]
        if not m.any():
            continue
        color = _rib_color_rgb(c)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel_2, contours, -1, color, 1)
        yy, xx = np.nonzero(m)
        label_pts.append((int(np.median(xx)), int(np.median(yy)), name, color))

    # Panel 3: Overlap preservation map (single rib = teal, >=2 simultaneous ribs = bright magenta/yellow)
    stack_cnt = (masks > 0).sum(axis=0)
    panel_3 = (panel_1.astype(np.float32) * 0.65).astype(np.uint8)
    single_px = stack_cnt == 1
    double_px = stack_cnt == 2
    triple_px = stack_cnt >= 3
    # Blend teal for single rib, magenta for 2-rib overlap, bright yellow for >=3-rib overlap
    panel_3[single_px] = np.clip(
        0.55 * panel_3[single_px] + 0.45 * np.array([40, 200, 220]), 0, 255
    ).astype(np.uint8)
    panel_3[double_px] = np.clip(
        0.25 * panel_3[double_px] + 0.75 * np.array([255, 40, 210]), 0, 255
    ).astype(np.uint8)
    panel_3[triple_px] = np.array([255, 240, 40], dtype=np.uint8)

    # Panel 4: 2x magnified registration crop centered on right-mid-thorax rib crossings (R3..R7)
    crop_h, crop_w = max(1, h // 2), max(1, w // 2)
    mid_r_pts = []
    for key in ("R3", "R4", "R5", "R6"):
        m = masks[LABEL_TO_CHANNEL[key]]
        if m.any():
            yy, xx = np.nonzero(m)
            mid_r_pts.append((float(xx.mean()), float(yy.mean())))
    if mid_r_pts:
        cx = round(float(np.mean([pt[0] for pt in mid_r_pts])))
        cy = round(float(np.mean([pt[1] for pt in mid_r_pts])))
    else:
        cx, cy = w // 3, h // 2
    x0 = max(0, min(w - crop_w, cx - crop_w // 2))
    y0 = max(0, min(h - crop_h, cy - crop_h // 2))
    # Enhance local rib edge visibility via mild CLAHE inside the zoom crop ONLY for QA inspection
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    crop_gray = clahe.apply(base_u8[y0 : y0 + crop_h, x0 : x0 + crop_w])
    crop_up = cv2.resize(crop_gray, (w, h), interpolation=cv2.INTER_CUBIC)
    panel_4 = cv2.cvtColor(crop_up, cv2.COLOR_GRAY2RGB)
    for c in range(len(LABELS)):
        m_crop = masks[c, y0 : y0 + crop_h, x0 : x0 + crop_w]
        if not m_crop.any():
            continue
        m_up = cv2.resize(m_crop, (w, h), interpolation=cv2.INTER_NEAREST)
        color = _rib_color_rgb(c)
        contours, _ = cv2.findContours(m_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel_4, contours, -1, color, 1)

    # Draw zoom ROI box subtly on Panel 1
    cv2.rectangle(
        panel_1, (x0, y0), (x0 + crop_w - 1, y0 + crop_h - 1), (80, 230, 255), 1
    )

    # Assemble 2x2 grid with header banner
    header_h = 56
    gap = 6
    total_w = 2 * w + gap
    total_h = header_h + 2 * h + gap
    canvas_arr = np.full((total_h, total_w, 3), 18, dtype=np.uint8)
    canvas_arr[header_h : header_h + h, 0:w] = panel_1
    canvas_arr[header_h : header_h + h, w + gap : 2 * w + gap] = panel_2
    canvas_arr[header_h + h + gap : total_h, 0:w] = panel_3
    canvas_arr[header_h + h + gap : total_h, w + gap : 2 * w + gap] = panel_4

    canvas = Image.fromarray(canvas_arr)
    draw = ImageDraw.Draw(canvas)

    geom = result.effective_geometry
    ov = result.overlap_stats
    n_valid = int(result.valid_channels.sum())
    ori_chk = result.qa_checks.get("orientation_integrity", {})
    lr_px = ori_chk.get("lr_separation_px")
    lr_str = f"{lr_px:.0f}px" if lr_px is not None else "N/A"
    banner1 = (
        f"{result.ct_id} ({result.sample_id}) | Split:{result.split or 'unassigned'} | "
        f"PA SDD:{geom['sdd_mm']:.0f} SOD:{geom['sod_mm']:.0f} Det:{geom['detector_size_mm'][0]:.0f}mm "
        f"(M={geom['magnification_isocenter']:.2f}x) | Ribs:{n_valid}/20 | QA:{result.qa_status.upper()}"
    )
    banner2 = (
        f"Overlap:{ov['overlap_pixel_count']}px ({100.0 * ov['overlap_fraction_of_union']:.1f}% of union, "
        f"max={ov['max_overlapping_ribs']} ribs, {ov['overlapping_pair_count']} pairs) | "
        f"L-R sep:{lr_str} | dt:{geom['effective_dt_mm']:.2f}mm ({geom['num_ray_steps']} steps)"
    )
    draw.text((10, 6), banner1, fill=(240, 240, 240))
    draw.text((10, 28), banner2, fill=(175, 220, 255))

    # Panel titles & radiological orientation markers
    draw.text(
        (8, header_h + 6),
        "1. PA DRR (P1/P99)  [R ->]",
        fill=(80, 230, 255),
        stroke_width=1,
        stroke_fill="black",
    )
    draw.text(
        (max(4, w - 30), header_h + 6),
        "L",
        fill=(255, 160, 80),
        stroke_width=1,
        stroke_fill="black",
    )
    draw.text(
        (w + gap + 8, header_h + 6),
        "2. 20-Ch Independent Masks (R1-10 cool, L1-10 warm)",
        fill=(240, 240, 240),
        stroke_width=1,
        stroke_fill="black",
    )
    draw.text(
        (8, header_h + h + gap + 6),
        "3. Overlap Proof (Teal=1 rib, Magenta=2 ribs, Yellow>=3)",
        fill=(255, 180, 240),
        stroke_width=1,
        stroke_fill="black",
    )
    draw.text(
        (w + gap + 8, header_h + h + gap + 6),
        "4. 2x Zoom Registration Check (CLAHE + 1px contours)",
        fill=(160, 255, 190),
        stroke_width=1,
        stroke_fill="black",
    )

    # Rib names on Panel 2
    for cx_p, cy_p, name, color in label_pts:
        draw.text(
            (w + gap + cx_p, header_h + cy_p),
            name,
            fill=color,
            stroke_width=1,
            stroke_fill="black",
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
