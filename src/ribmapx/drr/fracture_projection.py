"""Project independent CT fracture instances on the existing S1 detector (no CT rendering)."""

from __future__ import annotations

import math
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


# Absolute tolerances only for *computed* quantities, in the respective units.
# Never relax a locked camera setting (angles, distances or detector size).
_GEOMETRY_ATOL = {
    "volume_spacing_lps_mm": 2e-6,
    "volume_extent_mm": 0.02,
    "ribcage_bbox_lps_mm": 0.02,
    "isocenter_lps_mm": 0.02,
    "source_lps_mm": 0.02,
    "detector_center_lps_mm": 0.02,
    "detector_clearance_from_ant_rib_mm": 0.02,
    "detector_pitch_mm": 2e-5,
    "magnification_isocenter": 1e-3,
    "magnification_anterior_rib": 1e-3,
    "magnification_posterior_rib": 1e-3,
}
_RENDER_TELEMETRY = {
    "ray_t_range_mm",
    "num_ray_steps",
    "effective_dt_mm",
    "device",
    "render_time_sec",
}


def _matches_value(actual, expected, atol):
    if isinstance(actual, dict):
        return (
            isinstance(expected, dict)
            and actual.keys() == expected.keys()
            and all(_matches_value(v, expected[k], atol) for k, v in actual.items())
        )
    if isinstance(actual, list):
        return (
            isinstance(expected, list)
            and len(actual) == len(expected)
            and all(_matches_value(a, b, atol) for a, b in zip(actual, expected))
        )
    if type(actual) in (int, float):
        return (
            type(expected) in (int, float)
            and math.isfinite(expected)
            and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=0, abs_tol=atol)
        )
    return type(actual) is type(expected) and actual == expected


def matches_effective_geometry(actual: dict, expected: dict) -> bool:
    """Compare reconstructed geometry to a locked S1 record, excluding render telemetry."""
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return False
    if actual.keys() != expected.keys() - _RENDER_TELEMETRY:
        return False
    shape = expected.get("volume_shape_lps")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or not all(type(v) is int and v > 0 for v in shape)
    ):
        return False
    return all(
        _matches_value(value, expected[key], _GEOMETRY_ATOL.get(key, 0.0))
        for key, value in actual.items()
    )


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
    return geometry, cam


def _any_voxel_in_fov(xyz, spacing, cam, cfg):
    """Exact positive-volume voxel/frustum overlap for ambiguous zero-hit border cases.

    Separating-axis test for convex polyhedra: face normals of either solid plus
    cross products of edge directions. All voxels share axes and half extents.
    Work in source-relative mm to avoid cancellation around the camera origin.
    """
    u, v, n = (cam[k] for k in ("u_axis", "v_axis", "central_ray_dir"))
    wu, hv = 0.5 * cfg.detector_width_mm * u, 0.5 * cfg.detector_height_mm * v
    offsets = np.array([i * wu + j * hv for i, j in product((-1, 1), repeat=2)])
    far = cfg.sdd_mm * n + offsets
    # Use unit edge directions so the cross-product cutoff measures the sine
    # of the angle between edges, independent of the source-detector distance.
    if cfg.projection_mode == "orthographic_pa":
        near = offsets
        side_edges = n[None, :]  # All four sides follow the unit central ray.
    else:
        near = np.zeros((1, 3))
        side_edges = far / np.linalg.norm(far, axis=1, keepdims=True)
    vertices = np.concatenate((far, near))
    voxel_axes = np.eye(3)
    edges = np.vstack((u, v, side_edges))
    axes = np.vstack(
        (
            voxel_axes,
            n,
            np.cross(u, side_edges),
            np.cross(v, side_edges),
            np.cross(voxel_axes[:, None], edges).reshape(-1, 3),
        )
    )
    # Discard nearly parallel edge pairs and project in mm on every axis.
    norms = np.linalg.norm(axes, axis=1)
    keep = norms > 1e-9
    axes = axes[keep]
    axes /= norms[keep, None]
    projected = vertices @ axes.T
    radius = (0.5 * np.asarray(spacing)) @ np.abs(axes.T)
    lower, upper = projected.min(axis=0) - radius, projected.max(axis=0) + radius
    for start in range(0, xyz[0].size, 1024):
        centers = np.column_stack([a[start : start + 1024] for a in xyz]) + 0.5
        centers *= spacing
        centers -= cam["source_mm"]
        positions = centers @ axes.T
        if ((lower < positions) & (positions < upper)).all(axis=1).any():
            return True
    return False


def _project_extent(xyz, lo, hi, spacing, cam, cfg, has_hits):
    """Project voxel centers' centroid and conservative voxel-face AABB footprint.

    In front of the source, extrema of each linear-fractional detector
    coordinate over a cuboid occur at its vertices. A box crossing the cone
    apex has no finite screen bound; the detector itself is conservative.
    """
    source, normal = cam["source_mm"], cam["central_ray_dir"]
    basis = np.stack((cam["u_axis"], cam["v_axis"]), axis=1) / cfg.pixel_pitch_mm
    wh = np.array([cfg.output_width, cfg.output_height])
    cone = cfg.projection_mode == "perspective_pa"
    center = (np.array([a.mean() for a in xyz]) + 0.5) * spacing - source
    depth = center @ normal
    centroid = None
    if not cone or depth > 0:
        scale = cfg.sdd_mm / depth if cone else 1.0
        centroid = ((wh - 1) * 0.5 + (center @ basis) * scale).tolist()

    corners = np.array(list(product(*zip(lo, hi)))) * spacing - source
    depths = corners @ normal
    if depths.max() <= 0 or depths.min() >= cfg.sdd_mm:
        return centroid, None
    if cone and depths.min() <= 0:
        bounds = [0, 0, *wh.tolist()]
        interior = False
    else:
        uv = corners @ basis
        if cone:
            uv *= (cfg.sdd_mm / depths)[:, None]
        uv += wh * 0.5  # edge coordinates: pixel (u,v) covers [u,u+1) x [v,v+1)
        low, high = uv.min(axis=0), uv.max(axis=0)
        interior = (
            (low >= 0).all()
            and (high <= wh).all()
            and depths.min() >= 0
            and depths.max() <= cfg.sdd_mm
        )
        low, high = np.maximum(low, 0), np.minimum(high, wh)
        if (low >= high).any():
            return centroid, None
        bounds = [*map(math.floor, low), *map(math.ceil, high)]
    if not has_hits and not interior and not _any_voxel_in_fov(xyz, spacing, cam, cfg):
        return centroid, None
    return centroid, bounds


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


def _rib_reference(raw_ribs, min_rib_fraction):
    counts = np.bincount(raw_ribs.astype(np.intp, copy=False), minlength=25)
    overlaps = {
        name: int(counts[k]) for k, name in RIBSEG_V2_RAW_LABELS.items() if counts[k]
    }
    dominant_fraction = max(overlaps.values(), default=0) / raw_ribs.size
    rib_id, scope = None, "unassigned"
    if not overlaps:
        status = "no_overlap"
    elif len(overlaps) > 1:
        status = "multiple_ribs"
    elif dominant_fraction <= min_rib_fraction:
        status = "insufficient_overlap"
    else:
        rib_id = next(iter(overlaps))
        raw_id = counts[1:].argmax() + 1
        scope = "target_20" if _S1_FOREGROUND[raw_id] else "floating_11_12"
        status = "assigned"
    return (
        rib_id,
        scope,
        {
            "dominant_rib_fraction": dominant_fraction,
            "non_bg_voxel_fraction": (raw_ribs.size - int(counts[0])) / raw_ribs.size,
            "min_rib_fraction_exclusive": min_rib_fraction,
            "overlap_voxels": overlaps,
            "background_voxels": int(counts[0]),
            "status": status,
        },
    )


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
    min_rib_fraction: float = 0.5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return reproducible S1 effective geometry and one candidate per nonzero ID.

    Inputs are aligned canonical (L,P,S) volumes. ``ribs`` uses **raw** RibSeg
    IDs 0..24. Masks are independent HxW bool arrays; boxes are integer detector
    [x0,y0,x1,y1) or None. Zero threshold means any positive path; both comparison
    thresholds use the same exact chords, not the S1 renderer's quadrature.
    Centroids are continuous, unclamped (column,row) with integer pixel centers;
    they are undefined on/behind a cone source. Ignore boxes cover the possible
    footprint, independent of threshold. Rib attribution requires just one rib
    overlapping strictly more than min_rib_fraction of all lesion voxels.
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
    if not 0 <= min_rib_fraction < 1:
        raise ValueError("min_rib_fraction must be in [0, 1)")
    geometry, cam = _camera_geometry(ribs, spacing, camera)
    rays = tuple(cam[key].numpy() for key in ("ray_origins", "ray_dirs", "ray_lengths"))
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
        rib_id, scope, evidence = _rib_reference(ribs[xyz], min_rib_fraction)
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
        centroid, ignore_bbox = _project_extent(
            xyz, lo, hi, spacing, cam, camera, any_count > 0
        )
        if any_count:
            # Float32 S1 rays may hit an adjacent pixel on a mathematically
            # exact voxel face. Keep every observed hit inside the ignore box.
            observed = bbox
            if any_count != selected_r.size:
                observed = [
                    int(cols.min(where=positive, initial=hw[1])),
                    int(rows.min(where=positive, initial=hw[0])),
                    int(cols.max(where=positive, initial=-1)) + 1,
                    int(rows.max(where=positive, initial=-1)) + 1,
                ]
            if ignore_bbox is None:
                ignore_bbox = observed
            else:
                ignore_bbox = [
                    min(ignore_bbox[0], observed[0]),
                    min(ignore_bbox[1], observed[1]),
                    max(ignore_bbox[2], observed[2]),
                    max(ignore_bbox[3], observed[3]),
                ]
        loss_reason = None
        if bbox is None:
            if any_count:
                loss_reason = "below_selected_threshold"
            else:
                loss_reason = (
                    "subpixel_between_rays" if ignore_bbox else "outside_detector_fov"
                )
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
            "loss_reason": loss_reason,
            "overlap_pixels": 0,
            "overlapping_instance_ids": [],
        }
        items.append(
            {
                "instance_id": instance_id,
                "voxel_count": count,
                "mask": mask,
                "bbox_xyxy": bbox,
                "ignore_bbox_xyxy": ignore_bbox,
                "projected_centroid_uv": centroid,
                "rib_id": rib_id,
                "rib_scope": scope,
                "rib_evidence": evidence,
                "threshold_qa": qa,
            }
        )
    if len(items) > 1:
        _record_overlaps(items, hw)
    return geometry, items
