"""Project independent CT fracture instances on the existing S1 detector (no CT rendering)."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np

from ribmapx.drr.renderer import (
    RENDERER_VERSION,
    DRRCameraConfig,
    compute_pa_camera_rays,
    compute_ribcage_bbox_mm,
)
from ribmapx.drr.ribseg_data import RIBSEG_V2_RAW_LABELS, RIBSEG_V2_TO_TARGET_INDEX

# Only S1 target ribs determine the camera center, even when the fracture is on a
# floating rib. Rib attribution, in contrast, uses all 24 original anatomical IDs.
_S1_FOREGROUND = np.zeros(25, dtype=bool)
_S1_FOREGROUND[list(RIBSEG_V2_TO_TARGET_INDEX)] = True


def _camera_geometry(ribs, spacing, cfg):
    bbox = compute_ribcage_bbox_mm(_S1_FOREGROUND[ribs], spacing)
    center = None
    if bbox is not None and cfg.centering_mode == "ribcage_center":
        center = tuple(bbox[f"center_{axis}_mm"] for axis in "xyz")
    cam = compute_pa_camera_rays(ribs.shape, spacing, cfg, isocenter_mm=center)

    # Match render_pa_drr's record fields and rounding, not a fit to the rounded
    # manifest coordinates. Ray marching telemetry needs CT HU and is not geometry.
    clearance = anterior = posterior = None
    if bbox is not None:
        bounds = [(bbox[f"{a}_min_mm"], bbox[f"{a}_max_mm"]) for a in "xyz"]
        corners = np.array(list(product(*bounds)))
        direction = cam["central_ray_dir"]
        clearances = (cam["detector_center_mm"] - corners) @ direction
        clearance = round(float(clearances.min()), 2)
        if cfg.projection_mode == "orthographic_pa":
            anterior = posterior = 1.0
        else:
            depths = (corners - cam["source_mm"]) @ direction
            if depths.max() > 1.0:
                anterior = round(cfg.sdd_mm / float(depths.max()), 4)
            if depths.min() > 1.0:
                posterior = round(cfg.sdd_mm / float(depths.min()), 4)

    def rounded(key):
        return [round(float(v), 2) for v in cam[key]]

    geometry = {
        "renderer_version": RENDERER_VERSION,
        "projection_mode": cfg.projection_mode,
        "centering_mode": cfg.centering_mode,
        "volume_shape_lps": list(ribs.shape),
        "volume_spacing_lps_mm": [round(v, 6) for v in spacing],
        "volume_extent_mm": rounded("volume_extent_mm"),
        "ribcage_bbox_lps_mm": bbox,
        "isocenter_lps_mm": rounded("isocenter_mm"),
        "source_lps_mm": rounded("source_mm"),
        "detector_center_lps_mm": rounded("detector_center_mm"),
        "camera_angles_deg": {
            "yaw": cfg.yaw_deg,
            "pitch": cfg.pitch_deg,
            "roll": cfg.roll_deg,
        },
        "sdd_mm": cfg.sdd_mm,
        "sod_mm": cfg.sod_mm,
        "odd_mm": round(cfg.odd_mm, 2),
        "detector_size_mm": [cfg.detector_width_mm, cfg.detector_height_mm],
        "detector_pitch_mm": [round(v, 5) for v in cfg.pixel_pitch_mm],
        "magnification_isocenter": round(cfg.nominal_magnification, 4),
        "magnification_anterior_rib": anterior,
        "magnification_posterior_rib": posterior,
        "detector_clearance_from_ant_rib_mm": clearance,
    }
    rays = tuple(cam[key].numpy() for key in ("ray_origins", "ray_dirs", "ray_lengths"))
    return geometry, rays


def _roi_chords(instances, instance_id, lo, hi, spacing, rays):
    """Exact voxel chords on S1 pixel-center rays, clipped to source and detector.

    S1's floor(q/spacing) indexing puts voxel i in [i*spacing,(i+1)*spacing).
    Clip to the lesion's voxel AABB, split at internal grid planes and sum only
    intervals owned by this instance. Unlike midpoint *sampling* at a fixed step,
    a midpoint here identifies a single constant-label interval of known length.
    """
    origins, directions, lengths = rays
    enter = np.zeros(lengths.shape, dtype=np.float64)
    leave = lengths.astype(np.float64)
    for a in range(3):
        low, high = lo[a] * spacing[a], hi[a] * spacing[a]
        o, d = origins[..., a].astype(np.float64), directions[..., a]
        parallel = d == 0.0
        # Parallel rays exactly on a shared face belong to the higher-index voxel.
        divisor = np.where(parallel, 1.0, d)
        t0 = (low - o) / divisor
        t1 = (high - o) / divisor
        np.maximum(enter, np.minimum(t0, t1), out=enter, where=~parallel)
        np.minimum(leave, np.maximum(t0, t1), out=leave, where=~parallel)
        leave[parallel & ((o < low) | (o >= high))] = 0.0

    rows, cols = np.nonzero(leave > enter)
    chord = np.empty(rows.size, dtype=np.float64)
    planes = [
        np.arange(lo[a] + 1, hi[a], dtype=np.float64) * spacing[a] for a in range(3)
    ]
    n_cuts = 2 + sum(p.size for p in planes)
    # Bound scratch for large/elongated instance ROIs; no detector x volume tensor.
    batch = max(1, 65536 // n_cuts)
    for start in range(0, rows.size, batch):
        sl = slice(start, start + batch)
        idx = (rows[sl], cols[sl])
        o = origins[idx].astype(np.float64)
        d = directions[idx].astype(np.float64)
        near, far = enter[idx], leave[idx]
        cuts = np.empty((near.size, n_cuts), dtype=np.float64)
        cuts[:, 0], cuts[:, -1] = near, far
        col = 1
        for a, p in enumerate(planes):
            block = cuts[:, col : col + p.size]
            block[:] = near[:, None]
            delta = d[:, a, None]
            np.divide(p - o[:, a, None], delta, out=block, where=delta != 0.0)
            np.clip(block, near[:, None], far[:, None], out=block)
            col += p.size
        cuts.sort(axis=1)
        mids = 0.5 * (cuts[:, :-1] + cuts[:, 1:])
        voxels = []
        for a in range(3):
            q = (o[:, a, None] + mids * d[:, a, None]) / spacing[a]
            index = np.floor(q).astype(np.intp)
            # A midpoint on a rounded ROI extremum is still inside this slab.
            np.clip(index, lo[a], hi[a] - 1, out=index)
            voxels.append(index)
        in_instance = instances[tuple(voxels)] == instance_id
        # S1 unit vectors are stored in float32. Convert their parameter to mm
        # using the actual norm before comparing physical lengths.
        chord[sl] = (np.diff(cuts, axis=1) * in_instance).sum(axis=1) * np.linalg.norm(
            d, axis=1
        )
    return rows, cols, chord


def _rib_reference(raw_ribs):
    counts = np.bincount(raw_ribs.astype(np.intp, copy=False), minlength=25)
    overlaps = {
        name: int(counts[k]) for k, name in RIBSEG_V2_RAW_LABELS.items() if counts[k]
    }
    rib_id = None
    if not overlaps:
        status = "no_overlap"
    elif len(overlaps) > 1:
        status = "multiple_ribs"
    elif counts[0] * 2 >= raw_ribs.size:
        status = "insufficient_overlap"
    else:
        rib_id = next(iter(overlaps))
        status = "assigned"
    return rib_id, {
        "overlap_voxels": overlaps,
        "background_voxels": int(counts[0]),
        "status": status,
    }


def _record_overlaps(items, hw):
    """Record positive-pixel overlap, not merely intersecting bounding boxes."""
    coverage = np.zeros(hw, dtype=np.int32)
    present = [item for item in items if item["bbox_xyxy"] is not None]
    for item in present:
        x0, y0, x1, y1 = item["bbox_xyxy"]
        roi = np.s_[y0:y1, x0:x1]
        coverage[roi] += item["mask"][roi]
    for i, item in enumerate(present):
        x0, y0, x1, y1 = item["bbox_xyxy"]
        roi = np.s_[y0:y1, x0:x1]
        qa = item["threshold_qa"]
        qa["overlap_pixels"] = int(
            np.count_nonzero((coverage[roi] > 1) & item["mask"][roi])
        )
        if not qa["overlap_pixels"]:
            continue
        for j in range(i + 1, len(present)):
            other = present[j]
            u0, v0, u1, v1 = other["bbox_xyxy"]
            common = np.s_[max(y0, v0) : min(y1, v1), max(x0, u0) : min(x1, u1)]
            if (item["mask"][common] & other["mask"][common]).any():
                qa["overlapping_instance_ids"].append(other["instance_id"])
                other["threshold_qa"]["overlapping_instance_ids"].append(
                    item["instance_id"]
                )


def project_instances(
    instances: np.ndarray,
    ribs: np.ndarray,
    spacing: tuple[float, float, float],
    camera: DRRCameraConfig,
    *,
    threshold_mm: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return reproducible S1 effective geometry and one candidate per nonzero ID.

    Inputs are aligned canonical (L,P,S) volumes. ``ribs`` uses **raw** RibSeg
    IDs 0..24. Masks are independent HxW bool arrays; boxes are integer detector
    [x0,y0,x1,y1) or None. Zero threshold means any positive path; both comparison
    thresholds use the same exact chords, not the S1 renderer's quadrature.
    Neither a nonempty mask nor a rib match establishes radiographic visibility.
    """
    if instances.ndim != 3 or instances.shape != ribs.shape or not instances.size:
        raise ValueError(
            "Expected aligned nonempty 3D fracture and RibSeg arrays on the S1 grid"
        )
    if instances.dtype.kind not in "ui" or instances.min() < 0:
        raise ValueError(
            "Fracture instances must be nonnegative integers (0 = background)"
        )
    if ribs.dtype.kind not in "ui" or ribs.min() < 0 or ribs.max() > 24:
        raise ValueError("RibSeg labels must be raw integers in 0..24")
    spacing = tuple(float(v) for v in spacing)
    if len(spacing) != 3 or not all(np.isfinite(v) and v > 0 for v in spacing):
        raise ValueError("Expected three finite positive spacings in mm")
    threshold_mm = float(threshold_mm)
    if not np.isfinite(threshold_mm) or threshold_mm < 0:
        raise ValueError("threshold_mm must be finite and nonnegative")
    geometry, rays = _camera_geometry(ribs, spacing, camera)
    hw = (camera.output_height, camera.output_width)
    # Group sparse occupied voxels, not a full volume scan/bitmask per instance.
    coords = np.nonzero(instances)
    values = instances[coords]
    if not values.size:
        return geometry, []
    order = np.argsort(values)
    sorted_values = values[order]
    ends = np.flatnonzero(sorted_values[:-1] != sorted_values[1:]) + 1
    items = []
    start = 0
    for end in (*ends.tolist(), values.size):
        group = order[start:end]
        instance_id = int(sorted_values[start])
        count = end - start
        start = end
        xyz = tuple(axis[group] for axis in coords)
        lo = tuple(int(axis.min()) for axis in xyz)
        hi = tuple(int(axis.max()) + 1 for axis in xyz)
        rib_id, evidence = _rib_reference(ribs[xyz])
        rows, cols, chord = _roi_chords(instances, instance_id, lo, hi, spacing, rays)
        positive = chord > 0
        # Endpoints are O(source-to-detector distance) apart from the parameter
        # origin; subtracting nearby ones loses a few ulps at that scale.
        tol = 8 * np.finfo(np.float64).eps * camera.sdd_mm
        keep = positive & (chord >= threshold_mm - tol)
        selected_r, selected_c = rows[keep], cols[keep]
        mask = np.zeros(hw, dtype=bool)
        mask[selected_r, selected_c] = True
        bbox = None
        if selected_r.size:
            bbox = [
                int(selected_c.min()),
                int(selected_r.min()),
                int(selected_c.max()) + 1,
                int(selected_r.max()) + 1,
            ]
        any_count = int(positive.sum())
        qa = {
            "threshold_mm": threshold_mm,
            "s1_threshold_mm": camera.mask_hit_threshold_mm,
            "any_hit_pixels": any_count,
            "selected_pixels": int(selected_r.size),
            "s1_pixels": int(
                np.count_nonzero(
                    positive & (chord >= camera.mask_hit_threshold_mm - tol)
                )
            ),
            "max_chord_mm": float(chord.max(initial=0.0)),
            "loss_reason": None
            if bbox
            else ("below_selected_threshold" if any_count else "no_detector_ray_hit"),
            "overlap_pixels": 0,
            "overlapping_instance_ids": [],
        }
        items.append(
            {
                "instance_id": instance_id,
                "voxel_count": count,
                "mask": mask,
                "bbox_xyxy": bbox,
                "rib_id": rib_id,
                "rib_evidence": evidence,
                "threshold_qa": qa,
            }
        )
    if len(items) > 1:
        _record_overlaps(items, hw)
    return geometry, items
