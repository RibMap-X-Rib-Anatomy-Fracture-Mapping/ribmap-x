"""Offline unit and integration tests for Task 2 PA DRR renderer, QA, manifest, and S1 Dataset."""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from ribmapx.drr import (
    LABELS,
    RENDERER_VERSION,
    DRRCameraConfig,
    DRRQAConfig,
    DRRSegmentationDataset,
    RibSegCTDataset,
    RibSegVolume,
    audit_ct_and_label_bytes,
    build_drr_manifest,
    can_resume_existing_record,
    collate_drr,
    compute_overlap_statistics,
    compute_pa_camera_rays,
    compute_ribcage_bbox_mm,
    evaluate_drr_qa,
    export_drr_sample,
    freeze_ct_split_manifest,
    hu_to_linear_attenuation,
    load_drr_camera_config,
    load_drr_qa_config,
    load_resumable_drr_records,
    make_ct_split_manifest,
    merge_drr_manifests,
    open_local_sources,
    render_pa_drr,
    save_drr_qa_overlay,
    validate_drr_manifest,
    validate_view_id,
    write_drr_manifest,
)
from ribmapx.drr.renderer import (
    _accumulate_rib_path_lengths_dense,
    _canonical_digest,
)
from ribmapx.evaluation.metrics import ValidationDiceAccumulator
from ribmapx.preprocessing.vindr import load_config
from ribmapx.segmentation.trainer import Trainer, seed_everything

# ---------------------------------------------------------------------------
# Synthetic Anatomical LPS CT Phantom Helpers
# ---------------------------------------------------------------------------


def _nifti_gz_bytes(data: np.ndarray, affine: np.ndarray) -> bytes:
    img = nib.Nifti1Image(data, affine)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(img.to_bytes())
    return buf.getvalue()


def _make_anatomical_ribcage_phantom(
    shape: tuple[int, int, int] = (96, 64, 96),
    spacing: tuple[float, float, float] = (2.4, 2.4, 2.5),
    *,
    flip_lr_labels: bool = False,
    invert_si_labels: bool = False,
    invert_ct_contrast: bool = False,
    with_overlap: bool = True,
    with_triple_overlap: bool = False,
    include_floating: bool = True,
    missing_raw_ids: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a realistic synthetic thoracic CT + RibSeg v2 24-rib label volume in canonical LPS.

    Each rib sweeps as a curved posterior-to-anterior arc around the thoracic wall so that
    anterior and posterior segments of adjacent ribs naturally overlap under PA projection.
    Raw RibSeg v2 encoding: 1..12 = L1..L12 (Patient Left, high i), 13..24 = R1..R12 (low i).
    """
    nx, ny, nz = shape
    dx, dy, dz = spacing
    missing = missing_raw_ids or set()

    affine = np.array(
        [
            [-dx, 0.0, 0.0, (nx / 2.0) * dx],
            [0.0, -dy, 0.0, (ny / 2.0) * dy],
            [0.0, 0.0, dz, -(nz / 2.0) * dz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    ct = np.full(shape, -1000.0, dtype=np.float32)
    # Elliptical torso soft tissue (~40 HU)
    ii, jj, kk = np.meshgrid(
        np.arange(nx, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nz, dtype=np.float32),
        indexing="ij",
    )
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    rx, ry = nx * 0.42, ny * 0.38
    torso = (((ii - cx) / rx) ** 2 + ((jj - cy) / ry) ** 2) <= 1.0
    torso &= (kk >= 4) & (kk < nz - 4)
    ct[torso] = 40.0

    # Left & Right lung cavities (-780 HU)
    lung_r = (
        (((ii - (cx - nx * 0.17)) / (nx * 0.15)) ** 2 + ((jj - cy) / (ny * 0.24)) ** 2)
        <= 1.0
    ) & ((kk >= 16) & (kk < nz - 12))
    lung_l = (
        (((ii - (cx + nx * 0.17)) / (nx * 0.15)) ** 2 + ((jj - cy) / (ny * 0.24)) ** 2)
        <= 1.0
    ) & ((kk >= 16) & (kk < nz - 12))
    ct[lung_r | lung_l] = -780.0

    # Spine (+450 HU) at posterior midline
    spine = (np.abs(ii - cx) <= 4) & (jj >= ny * 0.65) & (jj <= ny * 0.78) & (kk >= 4)
    ct[spine] = 450.0

    # Cardiac silhouette (+60 HU) slightly toward Patient Left (higher i)
    heart = (
        (
            ((ii - (cx + nx * 0.06)) / (nx * 0.12)) ** 2
            + ((jj - (cy - ny * 0.08)) / (ny * 0.14)) ** 2
        )
        <= 1.0
    ) & ((kk >= 20) & (kk <= nz * 0.55))
    ct[heart] = 60.0

    seg = np.zeros(shape, dtype=np.int16)
    max_rib = 12 if include_floating else 10
    z_levels = np.linspace(nz - 12, 10, 12)
    if invert_si_labels:
        z_levels = z_levels[::-1]

    bone_hu = -950.0 if invert_ct_contrast else 650.0

    for rib_num in range(1, max_rib + 1):
        z_post = float(z_levels[rib_num - 1])
        # Anterior arc drops ~1.5 rib spaces inferiorly when with_overlap=True, causing true
        # anterior/posterior rib crossings on 2D PA projection!
        z_drop = 9.0 if with_overlap else 0.0
        for side in ("R", "L"):
            raw_id = (12 + rib_num) if side == "R" else rib_num
            if raw_id in missing:
                continue
            is_left_geom = (side == "L") ^ flip_lr_labels
            sign_x = 1.0 if is_left_geom else -1.0

            # Posterior horizontal segment at high Y (near source)
            for frac in np.linspace(0.10, 0.36, 18):
                xi = round(cx + sign_x * frac * nx)
                yi = round(cy + 0.26 * ny)
                zi = round(z_post - 2.0 * frac)
                seg[
                    max(0, xi - 1) : min(nx, xi + 2),
                    max(0, yi - 1) : min(ny, yi + 2),
                    max(0, zi - 1) : min(nz, zi + 2),
                ] = raw_id

            # Anterior sloping segment at low Y (near detector) crossing lower ribs
            if with_overlap:
                for frac in np.linspace(0.35, 0.14, 16):
                    xi = round(cx + sign_x * frac * nx)
                    yi = round(cy - 0.24 * ny)
                    zi = round(z_post - z_drop * (0.35 - frac) / 0.21 - 2.0)
                    seg[
                        max(0, xi - 1) : min(nx, xi + 2),
                        max(0, yi - 1) : min(ny, yi + 2),
                        max(0, zi - 1) : min(nz, zi + 2),
                    ] = raw_id

    if with_triple_overlap:
        # Place three distinct ribs along the exact same PA ray at distinct Y depths
        xi_t, zi_t = round(cx - 0.20 * nx), round(nz * 0.5)
        seg[xi_t - 2 : xi_t + 3, 12:16, zi_t - 2 : zi_t + 3] = 15  # R3 (anterior)
        seg[xi_t - 2 : xi_t + 3, 28:32, zi_t - 2 : zi_t + 3] = 16  # R4 (mid)
        seg[xi_t - 2 : xi_t + 3, 44:48, zi_t - 2 : zi_t + 3] = 17  # R5 (posterior)

    ct[seg > 0] = bone_hu
    return ct, seg, affine


def _make_volume_from_arrays(
    ct: np.ndarray,
    seg: np.ndarray,
    affine: np.ndarray,
    *,
    ct_id: str = "RibFrac1",
    split: str | None = "train",
) -> RibSegVolume:
    ct_bytes = _nifti_gz_bytes(ct, affine)
    seg_bytes = _nifti_gz_bytes(seg, affine)
    _, vol = audit_ct_and_label_bytes(
        ct_id,
        ct_bytes,
        seg_bytes,
        split=split,
    )
    assert vol is not None
    return vol


def _fast_camera_config(**overrides: Any) -> DRRCameraConfig:
    defaults: dict[str, Any] = {
        "projection_mode": "perspective_pa",
        "sdd_mm": 1800.0,
        "sod_mm": 1550.0,
        "detector_width_mm": 300.0,
        "detector_height_mm": 300.0,
        "output_height": 128,
        "output_width": 128,
        "ray_step_mm": 2.0,
        "centering_mode": "ribcage_center",
        "mask_hit_threshold_mm": 1.0,
        "slab_chunk_steps": 32,
    }
    defaults.update(overrides)
    return DRRCameraConfig(**defaults)


def _s1_like_config() -> dict[str, Any]:
    return yaml.safe_load(
        Path("configs/segmentation/s0.yaml").read_text(encoding="utf-8")
    )


# ---------------------------------------------------------------------------
# 1. Beer-Lambert Physics & Exact Line Integral Verification
# ---------------------------------------------------------------------------


def test_hu_to_linear_attenuation_physics_and_validation() -> None:
    ct = np.array([[[-2000.0, -1000.0, -500.0, 0.0, 1000.0, 3500.0]]], dtype=np.float32)
    mu = hu_to_linear_attenuation(
        ct, hu_min=-1000.0, hu_max=2000.0, mu_water_per_mm=0.02
    )
    expected = np.array([[[0.0, 0.0, 0.01, 0.02, 0.04, 0.06]]], dtype=np.float32)
    np.testing.assert_allclose(mu, expected, atol=1e-7)

    with pytest.raises(ValueError, match="3D"):
        hu_to_linear_attenuation(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="Non-finite"):
        hu_to_linear_attenuation(np.full((2, 2, 2), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="hu_max"):
        hu_to_linear_attenuation(ct, hu_min=100.0, hu_max=100.0)
    with pytest.raises(ValueError, match="mu_water_per_mm"):
        hu_to_linear_attenuation(ct, mu_water_per_mm=0.0)


@pytest.mark.parametrize(
    "ny_voxels,dy_mm,ray_step_mm", [(40, 2.5, 1.0), (41, 2.45, 1.0)]
)
def test_beer_lambert_orthographic_exact_slab_integral(
    ny_voxels: int, dy_mm: float, ray_step_mm: float
) -> None:
    """Verify exact composite midpoint quadrature on BOTH integer & non-integer slab thicknesses."""
    nx, nz = 32, 32
    dx, dz = 4.0, 4.0
    # Uniform water slab (HU=0 -> mu=0.02 mm^-1) padded with air along Y
    ct = np.full((nx, ny_voxels, nz), -1000.0, dtype=np.float32)
    slab_y0, slab_y1 = 4, ny_voxels - 4
    ct[4 : nx - 4, slab_y0:slab_y1, 4 : nz - 4] = 0.0
    seg = np.zeros((nx, ny_voxels, nz), dtype=np.int16)
    affine = np.diag([-dx, -dy_mm, dz, 1.0]).astype(np.float64)
    vol = _make_volume_from_arrays(ct, seg, affine)

    cfg = DRRCameraConfig(
        projection_mode="orthographic_pa",
        sdd_mm=1800.0,
        sod_mm=1550.0,
        detector_width_mm=120.0,
        detector_height_mm=120.0,
        output_height=32,
        output_width=32,
        ray_step_mm=ray_step_mm,
        centering_mode="volume_center",
        mu_water_per_mm=0.02,
    )
    res = render_pa_drr(vol, cfg, device="cpu")
    expected_integral = 0.02 * (slab_y1 - slab_y0) * dy_mm
    center_val = float(res.drr_attenuation[16, 16])
    center_trans = float(res.drr_transmission[16, 16])

    assert abs(center_val - expected_integral) / expected_integral < 0.015
    assert abs(center_trans - float(np.exp(-center_val))) < 1e-6


def test_slab_chunk_steps_numerical_invariance() -> None:
    ct, seg, affine = _make_anatomical_ribcage_phantom()
    vol = _make_volume_from_arrays(ct, seg, affine)
    r_small = render_pa_drr(vol, _fast_camera_config(slab_chunk_steps=5), device="cpu")
    r_large = render_pa_drr(vol, _fast_camera_config(slab_chunk_steps=64), device="cpu")

    np.testing.assert_allclose(
        r_small.drr_attenuation, r_large.drr_attenuation, atol=1e-5
    )
    np.testing.assert_array_equal(r_small.masks, r_large.masks)
    # Float32 chunk reduction order can round by at most 1 LSB in 16-bit quantization
    max_u16_diff = int(
        np.max(
            np.abs(
                r_small.drr_uint16.astype(np.int32)
                - r_large.drr_uint16.astype(np.int32)
            )
        )
    )
    assert max_u16_diff <= 1


# ---------------------------------------------------------------------------
# 2. PA Cone-Beam Geometry, Perspective Magnification & RAS->LPS Equivalence
# ---------------------------------------------------------------------------


def test_camera_config_validation_and_rays() -> None:
    with pytest.raises(ValueError, match="sod_mm"):
        DRRCameraConfig(sdd_mm=1800.0, sod_mm=1800.0)
    with pytest.raises(ValueError, match="projection_mode"):
        DRRCameraConfig(projection_mode="ap_invalid")
    with pytest.raises(ValueError, match="centering_mode"):
        DRRCameraConfig(centering_mode="invalid")
    with pytest.raises(ValueError, match="ray_step_mm"):
        DRRCameraConfig(ray_step_mm=-1.0)
    with pytest.raises(ValueError, match="yaw_deg"):
        DRRCameraConfig(yaw_deg=float("nan"))

    cfg = _fast_camera_config()
    cam = compute_pa_camera_rays((96, 64, 96), (3.5, 3.5, 3.0), cfg)
    # Source sits Posterior (+Y), detector sits Anterior (-Y), central ray points -Y
    assert cam["source_mm"][1] > cam["isocenter_mm"][1] > cam["detector_center_mm"][1]
    np.testing.assert_allclose(cam["u_axis"], [1.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(cam["v_axis"], [0.0, 0.0, -1.0], atol=1e-7)
    np.testing.assert_allclose(cam["central_ray_dir"], [0.0, -1.0, 0.0], atol=1e-7)
    norms = torch.linalg.norm(cam["ray_dirs"], dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_perspective_pa_magnifies_posterior_more_than_anterior() -> None:
    """Verify PA cone-beam physics: posterior rib (near source) magnifies > anterior rib (near detector)."""
    shape = (64, 64, 64)
    ct = np.full(shape, -1000.0, dtype=np.float32)
    seg = np.zeros(shape, dtype=np.int16)

    # Identical 8x4x8 blocks: R2 (raw 14) placed Anterior (y=12..16), L2 (raw 2) placed Posterior (y=48..52)
    seg[12:20, 12:16, 28:36] = 14  # R2 anterior
    seg[44:52, 48:52, 28:36] = 2  # L2 posterior
    ct[seg > 0] = 700.0
    affine = np.diag([-4.0, -4.0, 4.0, 1.0]).astype(np.float64)
    vol = _make_volume_from_arrays(ct, seg, affine)

    persp = render_pa_drr(
        vol,
        _fast_camera_config(
            projection_mode="perspective_pa",
            sdd_mm=1200.0,
            sod_mm=900.0,
            detector_width_mm=320.0,
            detector_height_mm=320.0,
            centering_mode="volume_center",
            ray_step_mm=1.0,
        ),
        device="cpu",
    )
    area_ant = int(persp.masks[1].sum())  # R2
    area_post = int(persp.masks[11].sum())  # L2
    assert area_post > area_ant * 1.25
    assert (
        persp.effective_geometry["magnification_posterior_rib"]
        > (persp.effective_geometry["magnification_anterior_rib"])
    )

    ortho = render_pa_drr(
        vol,
        _fast_camera_config(
            projection_mode="orthographic_pa",
            detector_width_mm=320.0,
            detector_height_mm=320.0,
            centering_mode="volume_center",
            ray_step_mm=1.0,
        ),
        device="cpu",
    )
    assert abs(int(ortho.masks[1].sum()) - int(ortho.masks[11].sum())) <= 2


def test_native_ras_and_native_lps_render_identically() -> None:
    """RibFrac491 regression test: native RAS CT must render identically to its LPS equivalent."""
    ct_lps, seg_lps, affine_lps_ras = _make_anatomical_ribcage_phantom()
    vol_lps = _make_volume_from_arrays(
        ct_lps, seg_lps, affine_lps_ras, ct_id="RibFrac1"
    )

    # Physically identical scan stored with RAS+ array axes (flipped along X and Y)
    nx, ny, _ = ct_lps.shape
    ct_ras = np.ascontiguousarray(ct_lps[::-1, ::-1, :])
    seg_ras = np.ascontiguousarray(seg_lps[::-1, ::-1, :])
    flip_xy = np.array(
        [
            [-1.0, 0.0, 0.0, float(nx - 1)],
            [0.0, -1.0, 0.0, float(ny - 1)],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    affine_ras = affine_lps_ras @ flip_xy
    assert tuple(nib.aff2axcodes(affine_ras)) == ("R", "A", "S")
    vol_ras = _make_volume_from_arrays(ct_ras, seg_ras, affine_ras, ct_id="RibFrac491")
    assert vol_ras.audit.orientation_original == "RAS"
    assert vol_ras.orientation == ("L", "P", "S")

    cfg = _fast_camera_config()
    res_lps = render_pa_drr(vol_lps, cfg, device="cpu")
    res_ras = render_pa_drr(vol_ras, cfg, device="cpu")

    np.testing.assert_allclose(
        res_lps.drr_attenuation, res_ras.drr_attenuation, atol=1e-6
    )
    np.testing.assert_array_equal(res_lps.masks, res_ras.masks)
    assert res_lps.qa_status == "valid"
    assert res_ras.qa_status == "valid"


def test_renderer_rejects_non_lps_or_misaligned_volume() -> None:
    ct, seg, affine = _make_anatomical_ribcage_phantom()
    vol = _make_volume_from_arrays(ct, seg, affine)
    bad_ori = copy.copy(vol)
    bad_ori.orientation = ("R", "A", "S")
    with pytest.raises(ValueError, match="canonical LPS"):
        render_pa_drr(bad_ori, _fast_camera_config(), device="cpu")

    bad_shape = copy.copy(vol)
    bad_shape.label_map_lps = vol.label_map_lps[:-1]
    with pytest.raises(ValueError, match="Misaligned"):
        render_pa_drr(bad_shape, _fast_camera_config(), device="cpu")


# ---------------------------------------------------------------------------
# 3. 20-Channel Independence, Overlap Preservation & Registration Accuracy
# ---------------------------------------------------------------------------


def test_20ch_overlap_preservation_no_argmax_and_registration() -> None:
    ct, seg, affine = _make_anatomical_ribcage_phantom(
        with_overlap=True, with_triple_overlap=True
    )
    vol = _make_volume_from_arrays(ct, seg, affine)
    res = render_pa_drr(
        vol, _fast_camera_config(), device="cpu", return_path_lengths=True
    )

    assert res.masks.shape == (20, 128, 128)
    assert res.masks.dtype == np.uint8
    assert set(np.unique(res.masks)).issubset({0, 1})
    assert int(res.valid_channels.sum()) == 20
    assert res.qa_status == "valid", f"Unexpected QA failure: {res.qa_reasons}"

    # Verify anatomical overlap preservation (including 3-rib simultaneous crossing!)
    assert res.overlap_stats["overlap_pixel_count"] >= 50
    assert res.overlap_stats["max_overlapping_ribs"] >= 3
    assert res.mask_path_length_mm is not None
    expected_from_pl = (
        (res.mask_path_length_mm > 0.0)
        & (res.mask_path_length_mm >= res.camera_config.mask_hit_threshold_mm - 1e-5)
    ).astype(np.uint8)
    np.testing.assert_array_equal(res.masks, expected_from_pl)

    # Verify Radiological PA Orientation: R1..R10 on viewer LEFT, L1..L10 on viewer RIGHT
    ori = res.qa_checks["orientation_integrity"]
    assert ori["lr_separation_px"] > 30.0
    assert ori["side_swapped_ribs"] == []
    assert ori["top_above_bottom"] == {"R": True, "L": True}

    # Verify positive local bone ridge contrast (MONOCHROME2 polarity + mask alignment)
    reg = res.qa_checks["registration_contrast"]
    assert reg["local_highpass_bone_contrast"] > 0.0


def test_exact_pixel_registration_between_bone_and_mask() -> None:
    """Single isolated bone block in air: intensity peak centroid must match mask centroid < 0.5 px."""
    shape = (48, 48, 48)
    ct = np.full(shape, -1000.0, dtype=np.float32)
    seg = np.zeros(shape, dtype=np.int16)
    seg[10:18, 20:28, 30:38] = 13  # R1
    ct[10:18, 20:28, 30:38] = 800.0
    affine = np.diag([-3.0, -3.0, 3.0, 1.0]).astype(np.float64)
    vol = _make_volume_from_arrays(ct, seg, affine)

    res = render_pa_drr(
        vol,
        _fast_camera_config(centering_mode="volume_center", ray_step_mm=0.75),
        device="cpu",
    )
    m = res.masks[0] > 0
    assert m.any()
    yy_m, xx_m = np.nonzero(m)
    cy_m, cx_m = float(yy_m.mean()), float(xx_m.mean())

    w_img = np.clip(res.drr_attenuation, 0.0, None)
    yy_grid, xx_grid = np.indices(w_img.shape)
    cy_i = float((yy_grid * w_img).sum() / w_img.sum())
    cx_i = float((xx_grid * w_img).sum() / w_img.sum())

    assert abs(cx_m - cx_i) < 0.5
    assert abs(cy_m - cy_i) < 0.5


# ---------------------------------------------------------------------------
# 4. Quantitative DRR QA Rejection Paths & Overlay Rendering
# ---------------------------------------------------------------------------


def test_qa_detects_orientation_contrast_overlap_clipping_and_nan_failures(
    tmp_path: Path,
) -> None:
    # A. Side-flipped labels -> pa_left_right_orientation_violation
    ct_f, seg_f, aff_f = _make_anatomical_ribcage_phantom(flip_lr_labels=True)
    vol_f = _make_volume_from_arrays(ct_f, seg_f, aff_f)
    res_f = render_pa_drr(vol_f, _fast_camera_config(), device="cpu")
    assert res_f.qa_status == "excluded"
    assert "pa_left_right_orientation_violation" in res_f.qa_reasons

    # B. Superior-inferior inverted labels -> superior_inferior_inverted_R & _L
    ct_si, seg_si, aff_si = _make_anatomical_ribcage_phantom(invert_si_labels=True)
    vol_si = _make_volume_from_arrays(ct_si, seg_si, aff_si)
    res_si = render_pa_drr(vol_si, _fast_camera_config(), device="cpu")
    assert res_si.qa_status == "excluded"
    assert "superior_inferior_inverted_R" in res_si.qa_reasons
    assert "superior_inferior_inverted_L" in res_si.qa_reasons

    # C. Inverted contrast (bone darker than intercostal) -> inverted_contrast_or_mask_misregistration
    ct_inv, seg_inv, aff_inv = _make_anatomical_ribcage_phantom(invert_ct_contrast=True)
    vol_inv = _make_volume_from_arrays(ct_inv, seg_inv, aff_inv)
    res_inv = render_pa_drr(vol_inv, _fast_camera_config(), device="cpu")
    assert res_inv.qa_status == "excluded"
    assert "inverted_contrast_or_mask_misregistration" in res_inv.qa_reasons

    # D. No overlap when overlap required -> insufficient_anatomical_rib_overlap
    ct_no, seg_no, aff_no = _make_anatomical_ribcage_phantom(with_overlap=False)
    vol_no = _make_volume_from_arrays(ct_no, seg_no, aff_no)
    res_no = render_pa_drr(vol_no, _fast_camera_config(), device="cpu")
    assert res_no.qa_status == "excluded"
    assert "insufficient_anatomical_rib_overlap" in res_no.qa_reasons

    # E. Tiny detector clips ribs out of FOV -> dropped_3d_ribs_in_projection / border clipping
    ct_ok, seg_ok, aff_ok = _make_anatomical_ribcage_phantom()
    vol_ok = _make_volume_from_arrays(ct_ok, seg_ok, aff_ok)
    res_clip = render_pa_drr(
        vol_ok,
        _fast_camera_config(detector_width_mm=120.0, detector_height_mm=120.0),
        device="cpu",
    )
    assert res_clip.qa_status == "excluded"
    assert (
        "dropped_3d_ribs_in_projection" in res_clip.qa_reasons
        or "excessive_detector_border_clipping" in res_clip.qa_reasons
    )

    # F. Anterior ribs intersecting detector plane (SOD too close to SDD)
    res_det = render_pa_drr(
        vol_ok,
        _fast_camera_config(sdd_mm=1800.0, sod_mm=1780.0),
        device="cpu",
    )
    assert res_det.qa_status == "excluded"
    assert "anterior_ribs_intersect_detector_plane" in res_det.qa_reasons

    # G. Non-finite DRR pixel direct QA call must not crash (no KeyError on overlap_stats)
    nan_drr = np.full((32, 32), np.nan, dtype=np.float32)
    zero_masks = np.zeros((20, 32, 32), dtype=np.uint8)
    status, checks, reasons, _ = evaluate_drr_qa(
        nan_drr,
        zero_masks,
        np.ones(20, dtype=bool),
        _fast_camera_config(output_height=32, output_width=32),
        {},
    )
    assert status == "excluded"
    assert "non_finite_drr_pixels" in reasons
    assert "overlap_stats" in checks

    # H. Save 4-panel QA overlay PNG and verify dimensions & readability
    res_ok = render_pa_drr(vol_ok, _fast_camera_config(), device="cpu")
    ov_path = save_drr_qa_overlay(res_ok, tmp_path / "qa_overlay.png")
    assert ov_path.is_file()
    with Image.open(ov_path) as im:
        assert im.mode == "RGB"
        assert im.size == (2 * 128 + 6, 56 + 2 * 128 + 6)


def test_load_yaml_camera_and_qa_configs(tmp_path: Path) -> None:
    cfg_path = tmp_path / "pa_test.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "camera": {
                    "projection_mode": "perspective_pa",
                    "sdd_mm": 1800.0,
                    "sod_mm": 1550.0,
                    "detector_width_mm": 460.0,
                    "detector_height_mm": 460.0,
                    "output_size": [512, 512],
                    "ray_step_mm": 1.0,
                    "centering_mode": "ribcage_center",
                    "mask_hit_threshold_mm": 1.0,
                },
                "qa": {
                    "min_valid_ribs": 18,
                    "min_overlap_pixels": 100,
                },
            }
        ),
        encoding="utf-8",
    )
    cam = load_drr_camera_config(cfg_path)
    qa = load_drr_qa_config(cfg_path)
    assert cam.sdd_mm == 1800.0
    assert cam.detector_width_mm == 460.0
    assert cam.output_height == 512 and cam.output_width == 512
    assert qa.min_valid_ribs == 18
    assert qa.min_overlap_pixels == 100

    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_drr_camera_config(bad_path)
    with pytest.raises(TypeError):
        load_drr_qa_config(bad_path)


# ---------------------------------------------------------------------------
# 5. Export, Manifest Integrity, Anti-Leakage, Resume & Shard Merging
# ---------------------------------------------------------------------------


def _audit_records_for_split(ct_ids: list[str]) -> list[dict[str, Any]]:
    return [{"ct_id": cid, "qa_status": "valid"} for cid in ct_ids]


def _build_demo_drr_dataset(
    root: Path,
    *,
    num_cts: int = 5,
    camera_cfg: DRRCameraConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    cam = camera_cfg or _fast_camera_config()
    ct_ids = [f"RibFrac{i}" for i in range(1, num_cts + 1)]
    split_manifest = make_ct_split_manifest(
        _audit_records_for_split(ct_ids), val_fraction=0.2, seed=42
    )

    ct, seg, affine = _make_anatomical_ribcage_phantom()
    records: list[dict[str, Any]] = []
    for cid in ct_ids:
        sp = split_manifest["case_to_split"][cid]
        vol = _make_volume_from_arrays(ct, seg, affine, ct_id=cid, split=sp)
        res = render_pa_drr(vol, cam, view_id="pa_00", device="cpu")
        assert res.qa_status == "valid"
        rec = export_drr_sample(res, root, split_manifest=split_manifest)
        records.append(rec)

    manifest = write_drr_manifest(
        root / "drr_manifest.json", records, split_manifest, cam
    )
    return split_manifest, manifest, records


def test_export_lossless_16bit_png_manifest_checksums_and_tampering(
    tmp_path: Path,
) -> None:
    drr_root = tmp_path / "drr_out"
    split_manifest, manifest, records = _build_demo_drr_dataset(drr_root, num_cts=5)

    # Verify full manifest + SHA-256 of every PNG and NPZ
    validate_drr_manifest(
        manifest,
        split_manifest=split_manifest,
        dataset_root=drr_root,
        verify_file_checksums=True,
    )
    assert manifest["counts"]["total_rendered"] == 5
    assert manifest["counts"]["valid"] == 5
    assert manifest["counts"]["train_valid"] + manifest["counts"]["val_valid"] == 5
    assert manifest["renderer_version"] == RENDERER_VERSION

    # Verify 16-bit lossless grayscale PNG & 20-channel NPZ format
    rec0 = records[0]
    with Image.open(drr_root / rec0["image_relpath"]) as im:
        assert im.mode == "I;16"
        arr = np.asarray(im)
        assert arr.dtype == np.uint16
        assert arr.shape == (128, 128)
        assert int(arr.max()) > 255  # Genuine >8-bit dynamic range preserved
    with np.load(drr_root / rec0["mask_relpath"]) as npz:
        assert npz["masks"].shape == (20, 128, 128)
        assert npz["masks"].dtype == np.uint8
        assert tuple(npz["label_order"].tolist()) == LABELS
        assert int((npz["masks"] > 0).sum(axis=0).max()) >= 2

    # Tamper manifest JSON -> rejected
    tampered = copy.deepcopy(manifest)
    tampered["counts"]["valid"] = 999
    with pytest.raises(ValueError, match="sha256 mismatch"):
        validate_drr_manifest(tampered)

    # Tamper image PNG on disk -> checksum mismatch rejected
    img_path = drr_root / rec0["image_relpath"]
    orig_bytes = img_path.read_bytes()
    img_path.write_bytes(orig_bytes + b"\x00")
    with pytest.raises(ValueError, match="Image SHA-256 mismatch"):
        validate_drr_manifest(
            manifest,
            split_manifest=split_manifest,
            dataset_root=drr_root,
            verify_file_checksums=True,
        )
    assert not can_resume_existing_record(rec0, drr_root)
    img_path.write_bytes(orig_bytes)
    assert can_resume_existing_record(rec0, drr_root)


def test_anti_leakage_multiview_and_patient_group_enforcement(tmp_path: Path) -> None:
    ct_ids = [f"RibFrac{i}" for i in range(1, 7)]
    # Group RibFrac1 & RibFrac2 into the SAME patient group
    groups = {
        "RibFrac1": "PAT_A",
        "RibFrac2": "PAT_A",
        "RibFrac3": "PAT_B",
        "RibFrac4": "PAT_C",
        "RibFrac5": "PAT_D",
        "RibFrac6": "PAT_E",
    }
    split_manifest = make_ct_split_manifest(
        _audit_records_for_split(ct_ids), val_fraction=0.2, seed=42, groups=groups
    )
    assert (
        split_manifest["case_to_split"]["RibFrac1"]
        == split_manifest["case_to_split"]["RibFrac2"]
    )

    cam = _fast_camera_config()
    ct, seg, affine = _make_anatomical_ribcage_phantom()
    sp1 = split_manifest["case_to_split"]["RibFrac1"]
    other_sp = "val" if sp1 == "train" else "train"

    vol1 = _make_volume_from_arrays(ct, seg, affine, ct_id="RibFrac1", split=sp1)
    res_a = render_pa_drr(vol1, cam, view_id="pa_00", device="cpu")
    res_b = render_pa_drr(vol1, cam, view_id="rao_05", device="cpu")
    rec_a = export_drr_sample(res_a, tmp_path, split_manifest=split_manifest)
    rec_b = export_drr_sample(res_b, tmp_path, split_manifest=split_manifest)

    # Multi-view of SAME CT in SAME split passes cleanly
    mv_manifest = build_drr_manifest([rec_a, rec_b], split_manifest, cam)
    validate_drr_manifest(mv_manifest, split_manifest=split_manifest)
    assert mv_manifest["counts"]["unique_valid_cts"] == 1
    assert mv_manifest["counts"]["valid"] == 2

    # Leakage: putting second view in opposite split MUST fail against frozen split
    leaked_b = dict(rec_b)
    leaked_b["split"] = other_sp
    with pytest.raises(ValueError, match="assigned to"):
        build_drr_manifest([rec_a, leaked_b], split_manifest, cam)

    # Also verify standalone validate_drr_manifest catches CT leakage across train/val
    # even when split_manifest is not provided (construct a self-consistent tampered sha)
    from ribmapx.drr.renderer import _canonical_digest

    leaked_body = {k: v for k, v in mv_manifest.items() if k != "sha256"}
    leaked_body = copy.deepcopy(leaked_body)
    leaked_body["samples"][1]["split"] = other_sp
    leaked_manifest = {**leaked_body, "sha256": _canonical_digest(leaked_body)}
    with pytest.raises(ValueError, match="CT leakage"):
        validate_drr_manifest(leaked_manifest)

    # Exporting with wrong split against frozen split_manifest MUST fail
    wrong_vol = _make_volume_from_arrays(
        ct, seg, affine, ct_id="RibFrac1", split=other_sp
    )
    wrong_res = render_pa_drr(wrong_vol, cam, view_id="pa_00", device="cpu")
    with pytest.raises(ValueError, match="Split mismatch"):
        export_drr_sample(wrong_res, tmp_path, split_manifest=split_manifest)


def test_resume_and_shard_manifest_merging(tmp_path: Path) -> None:
    drr_root = tmp_path / "sharded"
    cam = _fast_camera_config()
    ct_ids = [f"RibFrac{i}" for i in range(1, 7)]
    split_manifest = make_ct_split_manifest(
        _audit_records_for_split(ct_ids), val_fraction=0.2, seed=42
    )
    ct, seg, affine = _make_anatomical_ribcage_phantom()

    shard0_recs, shard1_recs = [], []
    for idx, cid in enumerate(ct_ids):
        sp = split_manifest["case_to_split"][cid]
        vol = _make_volume_from_arrays(ct, seg, affine, ct_id=cid, split=sp)
        res = render_pa_drr(vol, cam, view_id="pa_00", device="cpu")
        rec = export_drr_sample(res, drr_root, split_manifest=split_manifest)
        (shard0_recs if idx % 2 == 0 else shard1_recs).append(rec)

    s0_path = drr_root / "drr_manifest_shard000of002.json"
    s1_path = drr_root / "drr_manifest_shard001of002.json"
    write_drr_manifest(s0_path, shard0_recs, split_manifest, cam)
    write_drr_manifest(s1_path, shard1_recs, split_manifest, cam)

    # Resume check: same camera config reuses records; changed camera config invalidates cache
    reused = load_resumable_drr_records(s0_path, drr_root, cam, split_manifest)
    assert len(reused) == 3
    different_cam = _fast_camera_config(sod_mm=1600.0)
    assert (
        load_resumable_drr_records(s0_path, drr_root, different_cam, split_manifest)
        == {}
    )

    # Merge shards into unified drr_manifest.json and verify all file checksums
    merged_path = drr_root / "drr_manifest.json"
    merged = merge_drr_manifests(
        [s0_path, s1_path],
        split_manifest,
        output_path=merged_path,
        dataset_root=drr_root,
        verify_file_checksums=True,
    )
    assert merged["counts"]["valid"] == 6
    assert merged["counts"]["unique_valid_cts"] == 6
    assert merged_path.is_file()

    # Duplicate sample across shards must fail
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        merge_drr_manifests([s0_path, s0_path], split_manifest)


# ---------------------------------------------------------------------------
# 6. S1 PyTorch Dataset & Trainer End-to-End Integration
# ---------------------------------------------------------------------------


class _TinySegNet(nn.Module):
    """Minimal 3->20 convolutional head for fast offline Trainer smoke testing."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Conv2d(3, 20, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _SimpleMacroDiceMetric:
    def __init__(self) -> None:
        self.scores: list[float] = []

    def update(self, logits: torch.Tensor, batch: dict[str, Any]) -> None:
        preds = (logits.sigmoid() >= 0.5).float()
        targets = batch["masks"].float()
        valid = batch["valid_channels"]
        for b in range(preds.shape[0]):
            rib_dices = []
            for c in range(20):
                if not valid[b, c]:
                    continue
                inter = float((preds[b, c] * targets[b, c]).sum().item())
                denom = float(preds[b, c].sum().item() + targets[b, c].sum().item())
                rib_dices.append(2.0 * inter / denom if denom > 0 else 0.0)
            if rib_dices:
                self.scores.append(float(np.mean(rib_dices)))

    def compute(self) -> dict[str, float]:
        return {"macro_dice": float(np.mean(self.scores)) if self.scores else 0.0}


def test_drr_segmentation_dataset_and_trainer_parity(tmp_path: Path) -> None:
    drr_root = tmp_path / "drr_s1"
    split_manifest, manifest, _ = _build_demo_drr_dataset(drr_root, num_cts=5)
    cfg = _s1_like_config()
    cfg["preprocessing"]["input_size"] = [128, 128]
    cfg["training"]["max_epochs"] = 1
    cfg["training"]["gradient_accumulation_steps"] = 2

    # Guardrails: no augmentation on val, no test split, no flip augmentation
    with pytest.raises(ValueError, match="prohibited"):
        DRRSegmentationDataset(
            drr_root, manifest, cfg, "val", split_manifest=split_manifest, augment=True
        )
    with pytest.raises(ValueError, match="only supports"):
        DRRSegmentationDataset(drr_root, manifest, cfg, "test")

    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["training"]["augmentations"]["horizontal_flip"] = True
    with pytest.raises(ValueError, match="disallows"):
        DRRSegmentationDataset(drr_root, manifest, bad_cfg, "train")

    train_ds = DRRSegmentationDataset(
        drr_root,
        drr_root / "drr_manifest.json",
        cfg,
        "train",
        split_manifest=split_manifest,
        verify_checksums=True,
    )
    val_ds = DRRSegmentationDataset(
        drr_root,
        drr_root / "drr_manifest.json",
        cfg,
        "val",
        split_manifest=split_manifest,
        verify_checksums=True,
    )
    assert len(train_ds) == 4
    assert len(val_ds) == 1

    sample = train_ds[0]
    assert sample["image"].shape == (3, 128, 128)
    assert sample["image"].dtype == torch.float32
    assert torch.isfinite(sample["image"]).all()
    assert sample["masks"].shape == (20, 128, 128)
    assert set(torch.unique(sample["masks"]).tolist()).issubset({0.0, 1.0})
    assert sample["valid_channels"].shape == (20,)
    assert sample["valid_channels"].dtype == torch.bool
    assert sample["metadata"]["drr_manifest_sha256"] == manifest["sha256"]
    assert sample["metadata"]["split_sha256"] == split_manifest["sha256"]
    # Verify overlap survives preprocessing!
    assert int((sample["masks"] > 0.5).sum(dim=0).max().item()) >= 2

    # Smoke-run 1 epoch through production S0/S1 Trainer with MaskedBCESoftDiceLoss
    seed_everything(42)
    train_loader = DataLoader(
        train_ds, batch_size=1, shuffle=False, collate_fn=collate_drr
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_drr)
    trainer = Trainer(
        _TinySegNet(),
        cfg,
        seed=42,
        device="cpu",
        run_dir=tmp_path / "run_s1_smoke",
        metric_factory=_SimpleMacroDiceMetric,
        metadata={
            "split_sha256": split_manifest["sha256"],
            "dataset_sha256": manifest["sha256"],
        },
    )
    history = trainer.fit(train_loader, val_loader)
    assert len(history) == 1
    assert np.isfinite(history[0]["train_loss"])
    assert 0.0 <= history[0]["val_macro_dice"] <= 1.0
    assert (tmp_path / "run_s1_smoke" / "best.pt").is_file()


# ---------------------------------------------------------------------------
# 7. CLI End-to-End Test (render, resume, sharding, merge-shards, verify)
# ---------------------------------------------------------------------------


def test_render_drr_dataset_cli_end_to_end(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path("scripts").resolve()))
    import render_drr_dataset as cli

    ct_dir = tmp_path / "raw_ct"
    seg_dir = tmp_path / "raw_seg"
    ct_dir.mkdir()
    seg_dir.mkdir()

    ct, seg, affine = _make_anatomical_ribcage_phantom()
    ct_ids = ["RibFrac1", "RibFrac2", "RibFrac3", "RibFrac4", "RibFrac5"]
    for cid in ct_ids:
        (ct_dir / f"{cid}-image.nii.gz").write_bytes(_nifti_gz_bytes(ct, affine))
        (seg_dir / f"{cid}-rib-seg.nii.gz").write_bytes(_nifti_gz_bytes(seg, affine))

    split_path = tmp_path / "ribseg_ct_v1.json"
    split_manifest = make_ct_split_manifest(
        _audit_records_for_split(ct_ids), val_fraction=0.2, seed=42
    )
    split_path.write_text(json.dumps(split_manifest), encoding="utf-8")

    cam_cfg_path = tmp_path / "pa_cfg.yaml"
    cam_cfg_path.write_text(
        yaml.safe_dump({"camera": _fast_camera_config().to_dict(), "qa": {}}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "drr_cli_out"
    ov_dir = tmp_path / "drr_cli_qa"

    # 1. Sharded render (2 shards)
    for shard in (0, 1):
        rc = cli.main(
            [
                "--ct-source",
                str(ct_dir),
                "--seg-source",
                str(seg_dir),
                "--camera-config",
                str(cam_cfg_path),
                "--split-manifest",
                str(split_path),
                "--ct-manifest",
                str(tmp_path / "nonexistent_ct_manifest.json"),
                "--output-dir",
                str(out_dir),
                "--qa-overlays-dir",
                str(ov_dir),
                "--qa-overlays-limit",
                "2",
                "--device",
                "cpu",
                "--num-shards",
                "2",
                "--shard-index",
                str(shard),
                "--checkpoint-every",
                "1",
            ]
        )
        assert rc == 0

    # 2. Resume shard 0 (should reuse existing verified exports cleanly)
    rc_resume = cli.main(
        [
            "--ct-source",
            str(ct_dir),
            "--seg-source",
            str(seg_dir),
            "--camera-config",
            str(cam_cfg_path),
            "--split-manifest",
            str(split_path),
            "--ct-manifest",
            str(tmp_path / "nonexistent_ct_manifest.json"),
            "--output-dir",
            str(out_dir),
            "--qa-overlays-limit",
            "0",
            "--device",
            "cpu",
            "--num-shards",
            "2",
            "--shard-index",
            "0",
            "--resume",
        ]
    )
    assert rc_resume == 0

    # 3. Merge shards into unified drr_manifest.json with full checksum verification
    rc_merge = cli.main(
        [
            "--merge-shards",
            str(out_dir / "drr_manifest_shard000of002.json"),
            str(out_dir / "drr_manifest_shard001of002.json"),
            "--split-manifest",
            str(split_path),
            "--output-dir",
            str(out_dir),
            "--verify-checksums",
        ]
    )
    assert rc_merge == 0

    # 4. Read-only manifest + SHA-256 verification (must actually have rendered & merged all 5 CTs!)
    merged_json = json.loads(
        (out_dir / "drr_manifest.json").read_text(encoding="utf-8")
    )
    assert merged_json["counts"]["total_rendered"] == 5
    assert merged_json["counts"]["valid"] == 5
    assert merged_json["counts"]["train_valid"] == 4
    assert merged_json["counts"]["val_valid"] == 1
    assert len(list((out_dir / "images").rglob("*.png"))) == 5
    assert len(list((out_dir / "masks").rglob("*.npz"))) == 5

    rc_verify = cli.main(
        [
            "--verify-manifest",
            str(out_dir / "drr_manifest.json"),
            "--split-manifest",
            str(split_path),
            "--verify-checksums",
        ]
    )
    assert rc_verify == 0
    # Verify per-shard QA summaries were written without overwriting each other
    assert (ov_dir / "drr_qa_summary_shard000of002.json").is_file()
    assert (ov_dir / "drr_qa_summary_shard001of002.json").is_file()
    assert not (ov_dir / "drr_qa_summary.json").exists()

    # Explicitly passed nonexistent --split-manifest MUST fail closed (never silently skip!)
    with pytest.raises(FileNotFoundError, match="Explicitly requested"):
        cli.main(
            [
                "--verify-manifest",
                str(out_dir / "drr_manifest.json"),
                "--split-manifest",
                str(tmp_path / "typo_nonexistent_split.json"),
            ]
        )

    # Unsafe --view-id and negative --checkpoint-every / --qa-overlays-limit fail closed
    with pytest.raises(ValueError, match="view_id"):
        cli.main(
            [
                "--ct-source",
                str(ct_dir),
                "--seg-source",
                str(seg_dir),
                "--split-manifest",
                str(split_path),
                "--view-id",
                "../evil",
            ]
        )
    with pytest.raises(ValueError, match="checkpoint-every"):
        cli.main(
            [
                "--ct-source",
                str(ct_dir),
                "--seg-source",
                str(seg_dir),
                "--split-manifest",
                str(split_path),
                "--checkpoint-every",
                "-1",
            ]
        )
    assert (
        compute_ribcage_bbox_mm(np.zeros((4, 4, 4), dtype=np.uint8), (1.0, 1.0, 1.0))
        is None
    )


# ---------------------------------------------------------------------------
# 8. Multi-Orientation Invariance, Analytical Mag, ZIP CLI, Locked Configs & Regressions
# ---------------------------------------------------------------------------


def _reorient_volume_to_axcodes(
    data: np.ndarray, affine_ras: np.ndarray, target_codes: tuple[str, str, str]
) -> tuple[np.ndarray, np.ndarray]:
    src_ornt = nib.io_orientation(affine_ras)
    dst_ornt = nib.orientations.axcodes2ornt(target_codes)
    transform = nib.orientations.ornt_transform(src_ornt, dst_ornt)
    out_data = np.ascontiguousarray(nib.orientations.apply_orientation(data, transform))
    out_aff = affine_ras @ nib.orientations.inv_ornt_aff(transform, data.shape)
    assert nib.aff2axcodes(out_aff) == target_codes
    return out_data, out_aff


@pytest.mark.parametrize(
    "native_codes",
    [
        ("L", "P", "S"),
        ("R", "A", "S"),
        ("L", "A", "S"),
        ("R", "P", "I"),
        ("P", "I", "R"),
    ],
)
def test_pa_drr_invariant_across_five_native_nifti_orientations(
    native_codes: tuple[str, str, str],
) -> None:
    ct_ref, seg_ref, aff_ref = _make_anatomical_ribcage_phantom()
    vol_ref = _make_volume_from_arrays(ct_ref, seg_ref, aff_ref, ct_id="ref_lps")
    cfg = _fast_camera_config()
    res_ref = render_pa_drr(vol_ref, cfg, device="cpu")
    assert res_ref.qa_status == "valid", f"Reference QA failed: {res_ref.qa_reasons}"

    ct_nat, aff_nat = _reorient_volume_to_axcodes(ct_ref, aff_ref, native_codes)
    seg_nat, _ = _reorient_volume_to_axcodes(seg_ref, aff_ref, native_codes)
    vol_nat = _make_volume_from_arrays(
        ct_nat, seg_nat, aff_nat, ct_id=f"case_{''.join(native_codes)}"
    )
    res_nat = render_pa_drr(vol_nat, cfg, device="cpu")

    assert res_nat.qa_status == "valid", (
        f"{native_codes} QA failed: {res_nat.qa_reasons}"
    )
    np.testing.assert_allclose(
        res_nat.drr_attenuation, res_ref.drr_attenuation, atol=1e-5
    )
    np.testing.assert_array_equal(res_nat.masks, res_ref.masks)
    np.testing.assert_array_equal(res_nat.valid_channels, res_ref.valid_channels)

    centroids = res_nat.qa_checks["orientation_integrity"]["rib_centroids_2d_px"]
    r_mean_x = float(np.mean([centroids[f"R{i}"][0] for i in range(1, 11)]))
    l_mean_x = float(np.mean([centroids[f"L{i}"][0] for i in range(1, 11)]))
    assert r_mean_x < cfg.output_width / 2.0 < l_mean_x
    assert centroids["R1"][1] < centroids["R10"][1]
    assert centroids["L1"][1] < centroids["L10"][1]
    assert (
        res_nat.qa_checks["orientation_integrity"][
            "cardiac_left_minus_right_attenuation"
        ]
        > 0.0
    )


def test_analytical_perspective_magnification_ratio() -> None:
    shape = (80, 60, 40)
    spacing = (4.0, 4.0, 4.0)
    ct = np.full(shape, -1000.0, dtype=np.float32)
    label_map = np.zeros(shape, dtype=np.uint8)
    label_map[25:55, 5:7, 16:24] = 1  # Anterior rod (y ~ 24 mm)
    ct[25:55, 5:7, 16:24] = 800.0
    label_map[25:55, 53:55, 16:24] = 2  # Posterior rod (y ~ 216 mm)
    ct[25:55, 53:55, 16:24] = 800.0

    valid = np.zeros(20, dtype=bool)
    valid[:2] = True
    vol = RibSegVolume(
        ct_id="mag_ratio",
        internal_id="CT-mag_ratio",
        ct_lps=ct,
        label_map_lps=label_map,
        valid_channels=valid,
        spacing_lps=spacing,
        affine_ras=np.diag([-4.0, -4.0, 4.0, 1.0]),
        affine_lps=np.diag([4.0, 4.0, 4.0, 1.0]),
        audit=None,  # type: ignore[arg-type]
        split="train",
    )
    cfg = DRRCameraConfig(
        projection_mode="perspective_pa",
        sdd_mm=1200.0,
        sod_mm=900.0,
        detector_width_mm=320.0,
        detector_height_mm=320.0,
        output_height=160,
        output_width=160,
        ray_step_mm=1.0,
        centering_mode="volume_center",
        mask_hit_threshold_mm=0.5,
    )
    res = render_pa_drr(vol, cfg, device="cpu")
    ant_cols = np.where(res.masks[0].any(axis=0))[0]
    post_cols = np.where(res.masks[1].any(axis=0))[0]
    ant_w_px = int(ant_cols[-1] - ant_cols[0] + 1)
    post_w_px = int(post_cols[-1] - post_cols[0] + 1)
    assert (post_w_px / ant_w_px) == pytest.approx(996.0 / 804.0, rel=0.05)


def test_qa_detects_single_rib_swap_shifted_mask_and_argmax_collapse() -> None:
    ct, seg, aff = _make_anatomical_ribcage_phantom()
    vol = _make_volume_from_arrays(ct, seg, aff)
    cfg = _fast_camera_config()
    qa_cfg = DRRQAConfig()
    res = render_pa_drr(vol, cfg, qa_config=qa_cfg, device="cpu")
    assert res.qa_status == "valid"

    # 1. Single-rib L/R swap (R4 <-> L4)
    single_swap = res.masks.copy()
    single_swap[3], single_swap[13] = res.masks[13].copy(), res.masks[3].copy()
    st, _, reasons, _ = evaluate_drr_qa(
        res.drr_attenuation,
        single_swap,
        vol.valid_channels,
        cfg,
        res.effective_geometry,
        qa_cfg,
    )
    assert st == "excluded"
    assert "per_rib_pa_side_mismatch" in reasons

    # 2. Spatially misregistered (shifted half a rib period off-bone into intercostal lung) masks
    shifted = np.roll(res.masks, shift=4, axis=1)
    st, _, reasons, _ = evaluate_drr_qa(
        res.drr_attenuation,
        shifted,
        vol.valid_channels,
        cfg,
        res.effective_geometry,
        qa_cfg,
    )
    assert st == "excluded"
    assert "inverted_contrast_or_mask_misregistration" in reasons

    # 3. Argmax-collapsed masks (destroying all anatomical overlap)
    collapsed = np.zeros_like(res.masks)
    taken = np.zeros(res.masks.shape[1:], dtype=bool)
    for c in range(20):
        m = (res.masks[c] > 0) & (~taken)
        collapsed[c] = m.astype(np.uint8)
        taken |= m
    assert compute_overlap_statistics(collapsed)["overlap_pixel_count"] == 0
    st, _, reasons, _ = evaluate_drr_qa(
        res.drr_attenuation,
        collapsed,
        vol.valid_channels,
        cfg,
        res.effective_geometry,
        qa_cfg,
    )
    assert st == "excluded"
    assert "insufficient_anatomical_rib_overlap" in reasons


def test_renderer_input_validation_deterministic_accumulator_and_nan_overlay(
    tmp_path: Path,
) -> None:
    # 1. Config defaults, SHA sensitivity, bool-as-int, bad output_size, null YAML & DRRQAConfig bounds
    default_cam = DRRCameraConfig()
    assert default_cam.odd_mm == pytest.approx(250.0)
    assert default_cam.nominal_magnification == pytest.approx(1800.0 / 1550.0)
    assert default_cam.pixel_pitch_mm == pytest.approx((460.0 / 512.0, 460.0 / 512.0))
    assert default_cam.sha256() == DRRCameraConfig().sha256()
    assert default_cam.sha256() != DRRCameraConfig(sod_mm=1600.0).sha256()
    assert (
        DRRCameraConfig(projection_mode="orthographic_pa").nominal_magnification == 1.0
    )
    with pytest.raises(ValueError, match="attenuation_mode"):
        DRRCameraConfig(attenuation_mode="linear_raw")
    with pytest.raises(ValueError, match="HU clip window"):
        DRRCameraConfig(hu_min=500.0, hu_max=500.0)
    with pytest.raises(ValueError, match="mask_hit_threshold_mm"):
        DRRCameraConfig(mask_hit_threshold_mm=0.0)
    with pytest.raises(ValueError, match="output_height"):
        DRRCameraConfig(output_height=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="slab_chunk_steps"):
        DRRCameraConfig(slab_chunk_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="output_size"):
        DRRCameraConfig.from_mapping({"output_size": [512, 512, 3]})
    assert DRRCameraConfig.from_mapping({"camera": None}) == DRRCameraConfig()
    assert DRRQAConfig.from_mapping({"camera": {}, "qa": None}) == DRRQAConfig()
    with pytest.raises(TypeError, match="qa"):
        DRRQAConfig.from_mapping({"qa": ["not", "a", "mapping"]})
    with pytest.raises(ValueError, match="min_valid_ribs"):
        DRRQAConfig(min_valid_ribs=-1)
    with pytest.raises(ValueError, match="max_saturated_high_fraction"):
        DRRQAConfig(max_saturated_high_fraction=1.5)

    # 2. render_pa_drr rejects raw unmapped labels (24), negative labels, bad spacing, bad view_id
    def _minimal_vol(**overrides: Any) -> RibSegVolume:
        base: dict[str, Any] = {
            "ct_id": "RibFrac1",
            "internal_id": "RIBSEG-0001",
            "ct_lps": np.full((16, 16, 16), -500.0, dtype=np.float32),
            "label_map_lps": np.zeros((16, 16, 16), dtype=np.uint8),
            "valid_channels": np.zeros(20, dtype=bool),
            "spacing_lps": (2.0, 2.0, 2.0),
            "affine_ras": np.diag([-2.0, -2.0, 2.0, 1.0]),
            "affine_lps": np.diag([2.0, 2.0, 2.0, 1.0]),
            "audit": None,
            "split": "train",
        }
        base.update(overrides)
        return RibSegVolume(**base)

    with pytest.raises(ValueError, match="mapped into 0..20"):
        render_pa_drr(
            _minimal_vol(label_map_lps=np.full((16, 16, 16), 24, dtype=np.uint8)),
            _fast_camera_config(output_height=32, output_width=32),
            device="cpu",
        )
    with pytest.raises(ValueError, match="mapped into 0..20"):
        render_pa_drr(
            _minimal_vol(label_map_lps=np.full((16, 16, 16), -1, dtype=np.int16)),
            _fast_camera_config(output_height=32, output_width=32),
            device="cpu",
        )
    with pytest.raises(ValueError, match="spacing_lps"):
        render_pa_drr(
            _minimal_vol(spacing_lps=(0.0, 2.0, 2.0)),
            _fast_camera_config(output_height=32, output_width=32),
            device="cpu",
        )
    with pytest.raises(ValueError, match="spacing_lps"):
        render_pa_drr(
            _minimal_vol(spacing_lps=(float("nan"), 2.0, 2.0)),
            _fast_camera_config(output_height=32, output_width=32),
            device="cpu",
        )
    with pytest.raises(ValueError, match="valid_channels"):
        render_pa_drr(
            _minimal_vol(valid_channels=np.zeros(10, dtype=bool)),
            _fast_camera_config(output_height=32, output_width=32),
            device="cpu",
        )
    for bad_vid in ("", "sub/dir", "pa 00", "../evil"):
        with pytest.raises(ValueError, match="view_id"):
            validate_view_id(bad_vid)
        with pytest.raises(ValueError, match="view_id"):
            render_pa_drr(
                _minimal_vol(),
                _fast_camera_config(output_height=32, output_width=32),
                view_id=bad_vid,
                device="cpu",
            )

    # 3. Deterministic per-channel accumulator matches index_add_ bit-for-bit
    c_steps, h, w = 8, 32, 32
    rng = np.random.default_rng(42)
    lbl = torch.from_numpy(rng.integers(0, 21, size=(c_steps, h, w), dtype=np.uint8))
    step_w = torch.linspace(0.5, 1.2, c_steps, dtype=torch.float32)
    ws = step_w.view(c_steps, 1, 1)

    dense_acc = torch.zeros(20 * h * w, dtype=torch.float32)
    _accumulate_rib_path_lengths_dense(dense_acc, lbl, ws, 20, h, w)

    sparse_acc = torch.zeros(20 * h * w, dtype=torch.float32)
    nz = torch.nonzero(lbl, as_tuple=False)
    s_hit, r_hit, c_hit = nz[:, 0], nz[:, 1], nz[:, 2]
    ch_hit = lbl[s_hit, r_hit, c_hit].long() - 1
    flat_bin = ch_hit * (h * w) + r_hit * w + c_hit
    sparse_acc.index_add_(0, flat_bin, step_w[s_hit])
    torch.testing.assert_close(dense_acc, sparse_acc, atol=1e-6, rtol=0.0)

    # 4. NaN DRR overlay saves cleanly with zero RuntimeWarning
    res_nan = render_pa_drr(
        _minimal_vol(),
        _fast_camera_config(output_height=32, output_width=32),
        device="cpu",
    )
    res_nan.drr_attenuation[:] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out_png = save_drr_qa_overlay(res_nan, tmp_path / "nan_ok.png")
    assert out_png.is_file()


def test_manifest_merge_atomicity_strict_validation_and_npz_label_order(
    tmp_path: Path,
) -> None:
    split_m = make_ct_split_manifest(
        _audit_records_for_split([f"RibFrac{i}" for i in range(1, 6)]),
        val_fraction=0.2,
        seed=42,
    )
    cam = _fast_camera_config(output_height=32, output_width=32)

    def _mk_rec(i: int, *, qa_status: str = "valid") -> dict[str, Any]:
        cid = f"RibFrac{i}"
        sp = split_m["case_to_split"][cid]
        return {
            "sample_id": f"RIBSEG-000{i}_pa_00",
            "ct_id": cid,
            "internal_id": f"RIBSEG-000{i}",
            "view_id": "pa_00",
            "split": sp,
            "qa_status": qa_status,
            "qa_reasons": [] if qa_status == "valid" else ["excluded"],
            "qa_warnings": [],
            "image_relpath": f"images/{sp}/RIBSEG-000{i}_pa_00.png",
            "mask_relpath": f"masks/{sp}/RIBSEG-000{i}_pa_00_masks.npz",
            "image_sha256": "a" * 64,
            "mask_sha256": "b" * 64,
        }

    # 1. merge_drr_manifests must validate checksums BEFORE writing output_path
    s0 = build_drr_manifest([_mk_rec(1)], split_m, cam)
    out_m = tmp_path / "merged_should_not_exist.json"
    with pytest.raises(FileNotFoundError, match="Missing DRR image"):
        merge_drr_manifests(
            [s0],
            split_m,
            output_path=out_m,
            dataset_root=tmp_path,
            verify_file_checksums=True,
        )
    assert not out_m.exists()

    # 2. merge_drr_manifests rejects mismatched ct_manifest_sha256 (even None vs hash)
    sh_none = build_drr_manifest([_mk_rec(1)], split_m, cam, ct_manifest_sha256=None)
    sh_hash = build_drr_manifest(
        [_mk_rec(2)], split_m, cam, ct_manifest_sha256="c" * 64
    )
    with pytest.raises(ValueError, match="ct_manifest_sha256 mismatch"):
        merge_drr_manifests([sh_none, sh_hash], split_m)
    with pytest.raises(ValueError, match="ct_manifest_sha256 mismatch"):
        merge_drr_manifests([sh_hash, sh_none], split_m)

    # 3. merge_drr_manifests rejects mismatched renderer_version across shards
    sh_v2_body = {k: v for k, v in sh_none.items() if k != "sha256"}
    sh_v2_body = copy.deepcopy(sh_v2_body)
    sh_v2_body["renderer_version"] = "ribmapx-pa-drr-v9.9"
    sh_v2_body["samples"] = [_mk_rec(2)]
    sh_v2_body["partitions"] = {
        "train": [
            r["sample_id"] for r in sh_v2_body["samples"] if r["split"] == "train"
        ],
        "val": [r["sample_id"] for r in sh_v2_body["samples"] if r["split"] == "val"],
    }
    sh_v2_body["counts"] = {
        "total_rendered": 1,
        "valid": 1,
        "excluded": 0,
        "train_valid": len(sh_v2_body["partitions"]["train"]),
        "val_valid": len(sh_v2_body["partitions"]["val"]),
        "unique_valid_cts": 1,
    }
    sh_v2 = {**sh_v2_body, "sha256": _canonical_digest(sh_v2_body)}
    with pytest.raises(ValueError, match="renderer_version mismatch"):
        merge_drr_manifests([sh_none, sh_v2], split_m)

    # 4. validate_drr_manifest rejects bogus qa_status and missing/malformed image_sha256
    with pytest.raises(ValueError, match="Invalid qa_status"):
        build_drr_manifest([_mk_rec(1, qa_status="bogus")], split_m, cam)

    missing_sha_rec = _mk_rec(1)
    del missing_sha_rec["image_sha256"]
    m_missing_sha = build_drr_manifest([missing_sha_rec], split_m, cam)
    with pytest.raises(ValueError, match="image_sha256"):
        validate_drr_manifest(m_missing_sha, split_manifest=split_m)

    # 5. export_drr_sample rejects unsafe view_id / internal_id and excluded CTs
    res_bad = render_pa_drr(
        _make_volume_from_arrays(
            *_make_anatomical_ribcage_phantom(), ct_id="RibFrac99", split="train"
        ),
        cam,
        device="cpu",
    )
    with pytest.raises(KeyError, match="excluded or absent"):
        export_drr_sample(res_bad, tmp_path / "excl_out", split_manifest=split_m)
    res_bad_vid = copy.copy(res_bad)
    res_bad_vid.ct_id = split_m["partitions"]["train"][0]
    res_bad_vid.view_id = "../evil"
    with pytest.raises(ValueError, match="view_id"):
        export_drr_sample(res_bad_vid, tmp_path / "bad_vid_out", split_manifest=split_m)
    res_bad_iid = copy.copy(res_bad)
    res_bad_iid.ct_id = split_m["partitions"]["train"][0]
    res_bad_iid.internal_id = "bad/id"
    with pytest.raises(ValueError, match="internal_id"):
        export_drr_sample(res_bad_iid, tmp_path / "bad_iid_out", split_manifest=split_m)

    # 6. DRRSegmentationDataset rejects .npz with flipped L/R label_order
    ds_root = tmp_path / "flipped_order_ds"
    cid = split_m["partitions"]["train"][0]
    (ds_root / "images/train").mkdir(parents=True)
    (ds_root / "masks/train").mkdir(parents=True)
    img_p = ds_root / "images/train/RIBSEG-0001_pa_00.png"
    mask_p = ds_root / "masks/train/RIBSEG-0001_pa_00_masks.npz"
    Image.fromarray(np.full((32, 32), 1000, dtype=np.uint16)).save(img_p)
    np.savez_compressed(
        mask_p,
        masks=np.zeros((20, 32, 32), dtype=np.uint8),
        valid_channels=np.ones(20, dtype=bool),
        label_order=np.asarray(list(LABELS[10:]) + list(LABELS[:10])),
    )
    rec = {
        "sample_id": "RIBSEG-0001_pa_00",
        "ct_id": cid,
        "internal_id": "RIBSEG-0001",
        "view_id": "pa_00",
        "split": "train",
        "qa_status": "valid",
        "qa_reasons": [],
        "qa_warnings": [],
        "image_relpath": "images/train/RIBSEG-0001_pa_00.png",
        "mask_relpath": "masks/train/RIBSEG-0001_pa_00_masks.npz",
        "image_sha256": hashlib.sha256(img_p.read_bytes()).hexdigest(),
        "mask_sha256": hashlib.sha256(mask_p.read_bytes()).hexdigest(),
    }
    m_flip = write_drr_manifest(ds_root / "drr_manifest.json", [rec], split_m, cam)
    s1_cfg = load_config("configs/segmentation/s1_pretrain.yaml")
    ds_flip = DRRSegmentationDataset(
        ds_root, m_flip, s1_cfg, "train", split_manifest=split_m, verify_checksums=True
    )
    with pytest.raises(ValueError, match="label_order mismatch"):
        _ = ds_flip[0]


def test_trainer_with_real_validation_dice_accumulator_and_zip_cli(
    tmp_path: Path,
) -> None:
    # 1. ZIP archive subprocess CLI end-to-end with native RAS case
    ct_ok, seg_ok, aff_ok = _make_anatomical_ribcage_phantom()
    ct_ras, aff_ras = _reorient_volume_to_axcodes(ct_ok, aff_ok, ("R", "A", "S"))
    seg_ras, _ = _reorient_volume_to_axcodes(seg_ok, aff_ok, ("R", "A", "S"))

    ct_zip = tmp_path / "ribfrac.zip"
    seg_zip = tmp_path / "ribseg_v2.zip"
    with zipfile.ZipFile(ct_zip, "w") as zc, zipfile.ZipFile(seg_zip, "w") as zs:
        for i in (1, 2, 3, 4):
            zc.writestr(
                f"Part1/RibFrac{i}-image.nii.gz", _nifti_gz_bytes(ct_ok, aff_ok)
            )
            zs.writestr(
                f"ribseg_v2/seg/RibFrac{i}-rib-seg.nii.gz",
                _nifti_gz_bytes(seg_ok, aff_ok),
            )
        zc.writestr("Part1/RibFrac5-image.nii.gz", _nifti_gz_bytes(ct_ras, aff_ras))
        zs.writestr(
            "ribseg_v2/seg/RibFrac5-rib-seg.nii.gz", _nifti_gz_bytes(seg_ras, aff_ras)
        )

    split_manifest = make_ct_split_manifest(
        _audit_records_for_split([f"RibFrac{i}" for i in range(1, 6)]),
        seed=42,
        val_fraction=0.20,
    )
    split_path = tmp_path / "ribseg_ct_v1.json"
    freeze_ct_split_manifest(split_path, split_manifest)

    cam_yaml = tmp_path / "pa_zip.yaml"
    cam_yaml.write_text(
        yaml.safe_dump({"camera": _fast_camera_config().to_dict(), "qa": {}}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "drr_zip_out"
    script = Path(__file__).parents[1] / "scripts" / "render_drr_dataset.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--ct-source",
            str(ct_zip),
            "--seg-source",
            str(seg_zip),
            "--camera-config",
            str(cam_yaml),
            "--split-manifest",
            str(split_path),
            "--ct-manifest",
            str(tmp_path / "nonexistent_ct_manifest.json"),
            "--output-dir",
            str(out_dir),
            "--qa-overlays-limit",
            "0",
            "--device",
            "cpu",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["counts"]["valid"] == 5

    # 2. Smoke fit through real Trainer + ValidationDiceAccumulator using s1_pretrain.yaml
    smoke_cfg = copy.deepcopy(load_config("configs/segmentation/s1_pretrain.yaml"))
    smoke_cfg["preprocessing"]["input_size"] = [64, 64]
    smoke_cfg["training"]["max_epochs"] = 1
    smoke_cfg["training"]["gradient_accumulation_steps"] = 2
    smoke_cfg["training"]["precision"]["cuda_amp"] = False

    seed_everything(42)
    train_ds = DRRSegmentationDataset(
        out_dir,
        out_dir / "drr_manifest.json",
        smoke_cfg,
        "train",
        split_manifest=split_manifest,
        verify_checksums=True,
    )
    val_ds = DRRSegmentationDataset(
        out_dir,
        out_dir / "drr_manifest.json",
        smoke_cfg,
        "val",
        split_manifest=split_manifest,
        verify_checksums=True,
    )
    # Deterministic val & seeded repeatable train augmentation
    assert torch.equal(val_ds[0]["image"], val_ds[0]["image"])
    torch.manual_seed(42)
    t1 = train_ds[0]
    torch.manual_seed(42)
    t2 = train_ds[0]
    assert torch.equal(t1["image"], t2["image"])
    assert torch.equal(t1["masks"], t2["masks"])

    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(42),
        collate_fn=collate_drr,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_drr
    )
    trainer = Trainer(
        model=_TinySegNet(),
        config=smoke_cfg,
        seed=42,
        device="cpu",
        run_dir=tmp_path / "run_s1_real_metric",
        metric_factory=ValidationDiceAccumulator,
        metadata={
            "drr_manifest_sha256": summary["drr_manifest_sha256"],
            "split_sha256": split_manifest["sha256"],
        },
    )
    history = trainer.fit(train_loader, val_loader)
    assert len(history) == 1
    assert np.isfinite(history[0]["train_loss"])
    assert 0.0 <= history[0]["val_macro_dice"] <= 1.0


def test_locked_calibrated_pa_and_s1_pretrain_configs() -> None:
    repo_root = Path(__file__).parents[1]
    pa_path = repo_root / "configs/drr/pa_calibrated_v1.yaml"
    assert pa_path.is_file()
    cam = load_drr_camera_config(pa_path)
    qa = load_drr_qa_config(pa_path)
    assert cam.projection_mode == "perspective_pa"
    assert cam.output_height == 512 and cam.output_width == 512
    assert cam.sdd_mm == 1800.0
    assert cam.sod_mm == 1600.0
    assert cam.detector_width_mm == 460.0 and cam.detector_height_mm == 460.0
    assert cam.yaw_deg == 0.0 and cam.pitch_deg == 0.0 and cam.roll_deg == 0.0
    assert cam.hu_min == -1000.0
    assert qa.require_anatomical_overlap is True
    assert qa.require_zero_dropped_ribs is True

    s0_cfg = load_config(repo_root / "configs/segmentation/s0.yaml")
    s1_cfg = load_config(repo_root / "configs/segmentation/s1_pretrain.yaml")
    assert s1_cfg["experiment"]["protocol_version"] == "1.1"
    assert s1_cfg["experiment"]["seeds"] == [42]
    assert s1_cfg["preprocessing"] == s0_cfg["preprocessing"]
    assert s1_cfg["training"]["augmentations"] == s0_cfg["training"]["augmentations"]
    assert s1_cfg["model"]["architecture"] == s0_cfg["model"]["architecture"]
    assert s1_cfg["model"]["encoder"] == s0_cfg["model"]["encoder"]
    assert s1_cfg["model"]["encoder_weights"] == "imagenet"
    assert s1_cfg["model"]["init_from_s0_checkpoint"] is False
    assert s1_cfg["model"]["activation_for_inference"] == "sigmoid"
    assert s1_cfg["model"]["out_channels"] == 20
    assert s1_cfg["training"]["max_epochs"] == 60
    assert s1_cfg["training"]["optimizer"]["learning_rate"] == pytest.approx(3e-4)
    assert s1_cfg["training"]["early_stopping"]["patience"] == 12
    assert s1_cfg["training"]["effective_batch_size"] == 16
    assert s1_cfg["training"]["loss"] == s0_cfg["training"]["loss"]
    assert qa.min_detector_clearance_mm == 0.0
    assert DRRQAConfig().min_detector_clearance_mm == 0.0


def test_review_regressions_yaw_wrap_clearance_valid_mask_resume_and_real_s1_unetpp(
    tmp_path: Path,
) -> None:
    from ribmapx.segmentation.model import build_model

    ct, seg, aff = _make_anatomical_ribcage_phantom()
    vol = _make_volume_from_arrays(ct, seg, aff, ct_id="RibFrac1")
    cfg_0 = _fast_camera_config(yaw_deg=0.0)
    cfg_360 = _fast_camera_config(yaw_deg=360.0)
    qa_cfg = DRRQAConfig()
    res = render_pa_drr(vol, cfg_0, qa_config=qa_cfg, device="cpu")
    assert res.qa_status == "valid"

    # 1. yaw_deg=360.0 (physically identical to PA 0 deg) must NOT bypass L/R QA
    swapped_lr = np.concatenate([res.masks[10:], res.masks[:10]], axis=0)
    st_360, _, reasons_360, _ = evaluate_drr_qa(
        res.drr_attenuation,
        swapped_lr,
        vol.valid_channels,
        cfg_360,
        res.effective_geometry,
        qa_cfg,
    )
    assert st_360 == "excluded"
    assert "pa_left_right_orientation_violation" in reasons_360

    # 2. Strict physical detector clearance: -2.0 mm intersection must be rejected
    bad_clear = {**res.effective_geometry, "detector_clearance_from_ant_rib_mm": -2.0}
    st_clr, _, reasons_clr, _ = evaluate_drr_qa(
        res.drr_attenuation, res.masks, vol.valid_channels, cfg_0, bad_clear, qa_cfg
    )
    assert st_clr == "excluded"
    assert "anterior_ribs_intersect_detector_plane" in reasons_clr

    # 3. Invalid 3D valid_channels[0]=False must emit zero 2D mask pixels
    vc_masked_vol = copy.copy(vol)
    vc = vol.valid_channels.copy()
    vc[0] = False
    vc_masked_vol.valid_channels = vc
    res_vc = render_pa_drr(vc_masked_vol, cfg_0, device="cpu")
    assert not res_vc.valid_channels[0]
    assert int(res_vc.masks[0].sum()) == 0

    # 4. load_resumable_drr_records must reject stale renderer_version manifests
    ds_root = tmp_path / "drr_regressions"
    split_manifest, manifest, records = _build_demo_drr_dataset(ds_root, num_cts=5)
    stale_body = {k: v for k, v in manifest.items() if k != "sha256"}
    stale_body["renderer_version"] = "ribmapx-pa-drr-v0.0-stale"
    stale_m = {**stale_body, "sha256": _canonical_digest(stale_body)}
    stale_path = ds_root / "stale_manifest.json"
    stale_path.write_text(json.dumps(stale_m), encoding="utf-8")
    assert (
        load_resumable_drr_records(
            stale_path, ds_root, _fast_camera_config(), split_manifest
        )
        == {}
    )

    # 5. DRRSegmentationDataset must reject NPZ missing required 'label_order'
    rec0 = records[0]
    mask_p = ds_root / rec0["mask_relpath"]
    with np.load(mask_p) as npz:
        m_arr = npz["masks"].copy()
        v_arr = npz["valid_channels"].copy()
        orig_order = npz["label_order"].copy()
    np.savez_compressed(mask_p, masks=m_arr, valid_channels=v_arr)
    miss_rec = {**rec0, "mask_sha256": hashlib.sha256(mask_p.read_bytes()).hexdigest()}
    miss_m = build_drr_manifest([miss_rec], split_manifest, _fast_camera_config())
    s1_cfg = load_config("configs/segmentation/s1_pretrain.yaml")
    ds_miss = DRRSegmentationDataset(
        ds_root,
        miss_m,
        s1_cfg,
        miss_rec["split"],
        split_manifest=split_manifest,
        augment=False,
    )
    with pytest.raises(ValueError, match="missing required 'label_order'"):
        _ = ds_miss[0]
    # Restore valid NPZ
    np.savez_compressed(
        mask_p, masks=m_arr, valid_channels=v_arr, label_order=orig_order
    )

    # 6. End-to-end 1-epoch smoke fit with REAL UnetPlusPlus/EfficientNet-B0 via build_model(s1_pretrain.yaml)
    smoke_cfg = copy.deepcopy(s1_cfg)
    smoke_cfg["preprocessing"]["input_size"] = [64, 64]
    smoke_cfg["training"]["max_epochs"] = 1
    smoke_cfg["training"]["gradient_accumulation_steps"] = 2
    smoke_cfg["training"]["precision"]["cuda_amp"] = False

    seed_everything(42)
    real_model = build_model(smoke_cfg, pretrained=False)
    train_ds = DRRSegmentationDataset(
        ds_root,
        ds_root / "drr_manifest.json",
        smoke_cfg,
        "train",
        split_manifest=split_manifest,
        verify_checksums=True,
    )
    val_ds = DRRSegmentationDataset(
        ds_root,
        ds_root / "drr_manifest.json",
        smoke_cfg,
        "val",
        split_manifest=split_manifest,
        verify_checksums=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(42),
        collate_fn=collate_drr,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_drr
    )
    trainer = Trainer(
        model=real_model,
        config=smoke_cfg,
        seed=42,
        device="cpu",
        run_dir=tmp_path / "run_s1_real_unetpp",
        metric_factory=ValidationDiceAccumulator,
        metadata={
            "drr_manifest_sha256": manifest["sha256"],
            "split_sha256": split_manifest["sha256"],
        },
    )
    history = trainer.fit(train_loader, val_loader)
    assert len(history) == 1
    assert np.isfinite(history[0]["train_loss"])
    assert 0.0 <= history[0]["val_macro_dice"] <= 1.0
    assert (tmp_path / "run_s1_real_unetpp" / "best.pt").is_file()


def test_task1_ribseg_ct_dataset_to_task2_drr_handoff_and_qa_guards(
    tmp_path: Path,
) -> None:
    """Verify end-to-end Task 1 RibSegCTDataset -> Task 2 render/export -> S1 Dataset,
    plus QA shape guards, wrapped yaw, uniform dense accumulator, and offline CLI resume.
    """
    ct, seg, affine = _make_anatomical_ribcage_phantom()
    ct_zip = tmp_path / "ribfrac_handoff.zip"
    seg_zip = tmp_path / "ribseg_handoff.zip"
    ct_ids = [f"RibFrac{i}" for i in range(1, 6)]
    with zipfile.ZipFile(ct_zip, "w") as zc, zipfile.ZipFile(seg_zip, "w") as zs:
        for cid in ct_ids:
            zc.writestr(f"Part1/{cid}-image.nii.gz", _nifti_gz_bytes(ct, affine))
            zs.writestr(
                f"ribseg_v2/seg/{cid}-rib-seg.nii.gz", _nifti_gz_bytes(seg, affine)
            )

    split_manifest = make_ct_split_manifest(
        _audit_records_for_split(ct_ids), val_fraction=0.2, seed=42
    )
    ct_src = open_local_sources(ct_zip)
    seg_src = open_local_sources(seg_zip)
    cam = _fast_camera_config()
    out_dir = tmp_path / "handoff_drr"

    # Consume Task 1 RibSegCTDataset directly into Task 2 render_pa_drr & export_drr_sample
    records: list[dict[str, Any]] = []
    for sp in ("train", "val"):
        ct_ds = RibSegCTDataset(ct_src, seg_src, split_manifest, sp)
        for i in range(len(ct_ds)):
            vol = ct_ds[i]
            assert vol.split == sp
            res = render_pa_drr(vol, cam, view_id="pa_00", device="cpu")
            assert res.qa_status == "valid"
            records.append(
                export_drr_sample(res, out_dir, split_manifest=split_manifest)
            )

    manifest_path = out_dir / "drr_manifest.json"
    write_drr_manifest(manifest_path, records, split_manifest, cam)
    s1_cfg = load_config("configs/segmentation/s1_pretrain.yaml")
    train_s1 = DRRSegmentationDataset(
        out_dir,
        manifest_path,
        s1_cfg,
        "train",
        split_manifest=split_manifest,
        verify_checksums=True,
    )
    val_s1 = DRRSegmentationDataset(
        out_dir,
        manifest_path,
        s1_cfg,
        "val",
        split_manifest=split_manifest,
        verify_checksums=True,
    )
    assert len(train_s1) == 4 and len(val_s1) == 1
    assert val_s1[0]["image"].shape == (3, 512, 512)
    assert val_s1[0]["masks"].shape == (20, 512, 512)

    # 1. evaluate_drr_qa strict shape & wrapped-yaw guards
    with pytest.raises(ValueError, match="2D drr_attenuation"):
        evaluate_drr_qa(
            np.zeros((1, 32, 32), dtype=np.float32),
            np.zeros((20, 32, 32), dtype=np.uint8),
            np.ones(20, dtype=bool),
            cam,
            {},
        )
    with pytest.raises(ValueError, match="masks shape"):
        evaluate_drr_qa(
            np.zeros((32, 32), dtype=np.float32),
            np.zeros((20, 64, 64), dtype=np.uint8),
            np.ones(20, dtype=bool),
            cam,
            {},
        )
    with pytest.raises(ValueError, match="valid_channels_3d"):
        evaluate_drr_qa(
            np.zeros((32, 32), dtype=np.float32),
            np.zeros((20, 32, 32), dtype=np.uint8),
            np.ones(10, dtype=bool),
            cam,
            {},
        )

    # Wrapped yaw_deg=360.0 must still enforce frontal PA L/R side check
    vol_flip = _make_volume_from_arrays(
        *_make_anatomical_ribcage_phantom(flip_lr_labels=True)
    )
    res_360 = render_pa_drr(vol_flip, _fast_camera_config(yaw_deg=360.0), device="cpu")
    assert res_360.qa_status == "excluded"
    assert "pa_left_right_orientation_violation" in res_360.qa_reasons

    # 2. Uniform-step fast path in _accumulate_rib_path_lengths_dense matches general & sparse
    #    bit-for-bit under strict torch.use_deterministic_algorithms(True)
    was_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        c_steps, h, w = 8, 32, 32
        rng = np.random.default_rng(7)
        lbl = torch.from_numpy(
            rng.integers(0, 21, size=(c_steps, h, w), dtype=np.uint8)
        )
        ws_u = torch.full((c_steps, 1, 1), 1.5, dtype=torch.float32)
        acc_uniform = torch.zeros(20 * h * w, dtype=torch.float32)
        acc_general = torch.zeros(20 * h * w, dtype=torch.float32)
        _accumulate_rib_path_lengths_dense(
            acc_uniform, lbl, ws_u, 20, h, w, uniform_step_width=1.5
        )
        _accumulate_rib_path_lengths_dense(
            acc_general, lbl, ws_u, 20, h, w, uniform_step_width=None
        )
        torch.testing.assert_close(acc_uniform, acc_general, atol=0.0, rtol=0.0)
    finally:
        torch.use_deterministic_algorithms(was_det)

    # 3. CLI fail-closed --verify-manifest --split-manifest <missing>, AND offline --resume
    #    when 100% of samples are already verified (succeeds without opening sources!)
    script = Path(__file__).parents[1] / "scripts" / "render_drr_dataset.py"
    split_path = tmp_path / "ribseg_ct_v1.json"
    freeze_ct_split_manifest(split_path, split_manifest)
    cam_yaml = tmp_path / "pa_handoff.yaml"
    cam_yaml.write_text(
        yaml.safe_dump({"camera": cam.to_dict(), "qa": {}}), encoding="utf-8"
    )

    bad_verify = subprocess.run(
        [
            sys.executable,
            str(script),
            "--verify-manifest",
            str(manifest_path),
            "--split-manifest",
            str(tmp_path / "missing_split.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_verify.returncode != 0

    offline_resume = subprocess.run(
        [
            sys.executable,
            str(script),
            "--remote",
            "--camera-config",
            str(cam_yaml),
            "--split-manifest",
            str(split_path),
            "--ct-manifest",
            str(tmp_path / "nonexistent_ct_manifest.json"),
            "--output-dir",
            str(out_dir),
            "--qa-overlays-limit",
            "0",
            "--device",
            "cpu",
            "--resume",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    resumed_summary = json.loads(offline_resume.stdout)
    assert resumed_summary["counts"]["valid"] == 5
    assert "reused verified export" in offline_resume.stderr
    assert "Connecting to zero-download remote streams" not in offline_resume.stderr


def test_hybrid_remote_ct_with_local_temp_seg_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Method 3 hybrid mode: --remote + --seg-source uses local/temp labels without GDrive."""
    import sys

    sys.path.insert(0, str(Path("scripts").resolve()))
    import inspect_ribseg as inspect_cli
    import render_drr_dataset as render_cli

    from ribmapx.drr.ribseg_data import LocalNiftiSource

    ct, seg, affine = _make_anatomical_ribcage_phantom()
    ct_dir = tmp_path / "remote_ct_mock"
    ct_dir.mkdir()
    seg_zip = tmp_path / "temp_ribseg_v2.zip"
    ct_ids = ["RibFrac1", "RibFrac2", "RibFrac3", "RibFrac4", "RibFrac5"]
    with zipfile.ZipFile(seg_zip, "w") as zs:
        for cid in ct_ids:
            (ct_dir / f"{cid}-image.nii.gz").write_bytes(_nifti_gz_bytes(ct, affine))
            zs.writestr(
                f"ribseg_v2/seg/{cid}-rib-seg.nii.gz", _nifti_gz_bytes(seg, affine)
            )

    local_ct_src = LocalNiftiSource(ct_dir)
    split_path = tmp_path / "ribseg_ct_v1.json"
    split_manifest = make_ct_split_manifest(
        _audit_records_for_split(ct_ids), val_fraction=0.2, seed=42
    )
    freeze_ct_split_manifest(split_path, split_manifest)

    def _forbid_gdrive(*_args, **_kwargs):
        raise AssertionError(
            "Should not open RemoteZipNiftiSource for local --seg-source"
        )

    class _MockHybridCT(LocalNiftiSource):
        def __init__(self, *, needed_ids=None, cache_dir=None):
            super().__init__(ct_dir)

    monkeypatch.setattr(render_cli, "RemoteZipNiftiSource", _forbid_gdrive)
    monkeypatch.setattr(render_cli, "_HybridRemoteCTSource", _MockHybridCT)
    monkeypatch.setattr(render_cli, "_fetch_errata", lambda *_a, **_kw: {})

    cam_yaml = tmp_path / "pa_hybrid.yaml"
    cam_yaml.write_text(
        yaml.safe_dump({"camera": _fast_camera_config().to_dict(), "qa": {}}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "hybrid_drr_out"
    rc = render_cli.main(
        [
            "--remote",
            "--seg-source",
            str(seg_zip),
            "--camera-config",
            str(cam_yaml),
            "--split-manifest",
            str(split_path),
            "--ct-manifest",
            str(tmp_path / "missing_ct_manifest.json"),
            "--output-dir",
            str(out_dir),
            "--qa-overlays-limit",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "drr_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_info"]["source_mode"] == "hybrid_remote_ct_local_seg"
    assert manifest["counts"]["valid"] == 5
    validate_drr_manifest(
        manifest,
        split_manifest=split_manifest,
        dataset_root=out_dir,
        verify_file_checksums=True,
    )

    # Also verify inspect_ribseg.py --remote --seg-source uses local seg_zip without GDrive
    class _MockHF(LocalNiftiSource):
        def __init__(self, *args, **kwargs):
            super().__init__(ct_dir)

        def describe(self, case_id: str) -> dict[str, Any]:
            base = super().describe(case_id)
            base["hf_metadata"] = {
                "shape_zyx": list(reversed(ct.shape)),
                "spacing_xyz": [2.4, 2.4, 2.5],
                "orientation": "LPS",
                "image_dtype": "float32",
            }
            return base

    class _MockZenodo(LocalNiftiSource):
        def __init__(self, *args, **kwargs):
            super().__init__(ct_dir)

    monkeypatch.setattr(inspect_cli, "RemoteZipNiftiSource", _forbid_gdrive)
    monkeypatch.setattr(inspect_cli, "RemoteHuggingFaceCTSource", _MockHF)
    monkeypatch.setattr(inspect_cli, "CompositeNiftiSource", lambda _srcs: local_ct_src)
    monkeypatch.setattr(
        inspect_cli,
        "RIBFRAC_ZENODO_RECORDS",
        ({"url": "https://example.org/mock.zip", "record_id": 1, "subset": "test"},),
    )
    monkeypatch.setattr(inspect_cli, "_fetch_author_errata", lambda *_a, **_kw: {})

    # Patch RemoteZipNiftiSource inside inspect_cli only for CT Zenodo vs seg:
    # Since inspect_cli calls RemoteZipNiftiSource for zenodo_sources too, verify via _MockZenodo
    def _mock_remote_zip(url, **kwargs):
        if "ribseg" in str(kwargs.get("source_label", "")):
            raise AssertionError(
                "Should not stream seg_source from GDrive when --seg-source is passed"
            )
        return _MockZenodo()

    monkeypatch.setattr(inspect_cli, "RemoteZipNiftiSource", _mock_remote_zip)
    split_insp = tmp_path / "insp_split.json"
    man_insp = tmp_path / "insp_manifest.json"
    rc_insp = inspect_cli.main(
        [
            "--remote",
            "--seg-source",
            str(seg_zip),
            "--qa-samples",
            "1",
            "--sample-ids",
            "RibFrac1",
            "--split-out",
            str(split_insp),
            "--manifest-out",
            str(man_insp),
            "--qa-overlays-dir",
            str(tmp_path / "insp_qa"),
            "--vindr-split",
            str(tmp_path / "no_vindr.json"),
        ]
    )
    assert rc_insp == 0
    man_data = json.loads(man_insp.read_text(encoding="utf-8"))
    assert man_data["dataset_info"]["mode"] == "hybrid_remote_ct_local_seg"
    assert man_data["qa_status_counts"]["valid"] == 1
    assert man_data["qa_status_counts"]["pending_full_volume_qc"] == 4


def test_render_pa_drr_never_calls_torch_cumsum_for_cuda_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard against regressions calling torch.cumsum (which fails CUDA deterministic mode)."""
    vol = _make_volume_from_arrays(*_make_anatomical_ribcage_phantom())
    cfg = _fast_camera_config()

    def _forbid_torch_cumsum(*_args, **_kwargs):
        raise RuntimeError(
            "cumsum_cuda_kernel does not have a deterministic implementation"
        )

    monkeypatch.setattr(torch, "cumsum", _forbid_torch_cumsum)
    was_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        res = render_pa_drr(vol, cfg, device="cpu")
    finally:
        torch.use_deterministic_algorithms(was_det)
    assert res.qa_status == "valid"


def test_hybrid_remote_ct_lazy_zenodo_and_hf_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _HybridRemoteCTSource opens Zenodo lazily and falls back cleanly on HF read failures."""
    import urllib.error

    sys.path.insert(0, str(Path("scripts").resolve()))
    import render_drr_dataset as render_cli

    ct, _, affine = _make_anatomical_ribcage_phantom()
    gz_ct_1 = _nifti_gz_bytes(ct, affine)
    gz_ct_501 = _nifti_gz_bytes(ct + 1.0, affine)

    class _FlakyHF:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def list_case_ids(self) -> list[str]:
            return ["RibFrac1"]

        def has_case(self, case_id: str) -> bool:
            return case_id == "RibFrac1"

        def describe(self, case_id: str) -> dict[str, Any]:
            return {"storage": "remote_hf", "filename": f"{case_id}-image.nii.gz"}

        def read_bytes(self, case_id: str) -> bytes:
            raise urllib.error.URLError("simulated HF CDN drop")

    opened_zenodo_labels: list[str] = []

    class _LazyFakeZenodo:
        def __init__(self, url: str, *, source_label: str = "", **kwargs) -> None:
            opened_zenodo_labels.append(source_label)
            if "train_part1" in source_label:
                self._cases = {"RibFrac1": gz_ct_1}
            elif "test" in source_label:
                self._cases = {"RibFrac501": gz_ct_501}
            else:
                self._cases = {}

        def list_case_ids(self) -> list[str]:
            return sorted(self._cases)

        def has_case(self, case_id: str) -> bool:
            return case_id in self._cases

        def describe(self, case_id: str) -> dict[str, Any]:
            return {"storage": "remote_zip", "filename": f"{case_id}-image.nii.gz"}

        def read_bytes(self, case_id: str) -> bytes:
            return self._cases[case_id]

    monkeypatch.setattr(render_cli, "RemoteHuggingFaceCTSource", _FlakyHF)
    monkeypatch.setattr(render_cli, "RemoteZipNiftiSource", _LazyFakeZenodo)

    src = render_cli._HybridRemoteCTSource(
        needed_ids={"RibFrac1", "RibFrac501"}, cache_dir=tmp_path / "cache"
    )
    # No Zenodo archive should be opened at __init__ time!
    assert opened_zenodo_labels == []

    # RibFrac1 fails on HF -> lazily opens zenodo train_part1 and falls back cleanly
    assert src.read_bytes("RibFrac1") == gz_ct_1
    assert len(opened_zenodo_labels) == 1 and "train_part1" in opened_zenodo_labels[0]
    assert src.describe("RibFrac1")["storage"] == "remote_zip"

    # RibFrac501 opens zenodo test lazily only when requested
    assert src.read_bytes("RibFrac501") == gz_ct_501
    assert len(opened_zenodo_labels) == 2 and "test" in opened_zenodo_labels[1]
    assert sorted(src.list_case_ids()) == ["RibFrac1", "RibFrac501"]


def test_render_drr_dataset_interrupt_checkpoint_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mid-run errors flush an emergency atomic checkpoint so --resume loses zero rendered CTs."""
    sys.path.insert(0, str(Path("scripts").resolve()))
    import render_drr_dataset as render_cli

    ct, seg, affine = _make_anatomical_ribcage_phantom()
    ct_zip = tmp_path / "ct.zip"
    seg_zip = tmp_path / "seg.zip"
    ct_ids = [f"RibFrac{i}" for i in range(1, 5)]
    with zipfile.ZipFile(ct_zip, "w") as zc, zipfile.ZipFile(seg_zip, "w") as zs:
        for cid in ct_ids:
            zc.writestr(f"Part1/{cid}-image.nii.gz", _nifti_gz_bytes(ct, affine))
            zs.writestr(f"seg/{cid}-rib-seg.nii.gz", _nifti_gz_bytes(seg, affine))

    split_manifest = make_ct_split_manifest(
        _audit_records_for_split(ct_ids), val_fraction=0.25, seed=42
    )
    split_path = tmp_path / "ribseg_ct_v1.json"
    freeze_ct_split_manifest(split_path, split_manifest)
    cam_yaml = tmp_path / "cam.yaml"
    cam_yaml.write_text(
        yaml.safe_dump({"camera": _fast_camera_config().to_dict(), "qa": {}}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_drr"

    orig_render = render_cli.render_pa_drr
    call_count = {"n": 0}

    def _interrupt_on_third(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise RuntimeError("simulated mid-run preemption")
        return orig_render(*args, **kwargs)

    monkeypatch.setattr(render_cli, "render_pa_drr", _interrupt_on_third)
    cli_args = [
        "--ct-source",
        str(ct_zip),
        "--seg-source",
        str(seg_zip),
        "--camera-config",
        str(cam_yaml),
        "--split-manifest",
        str(split_path),
        "--ct-manifest",
        str(tmp_path / "nonexistent_ct_manifest.json"),
        "--output-dir",
        str(out_dir),
        "--qa-overlays-limit",
        "0",
        "--checkpoint-every",
        "10",
        "--device",
        "cpu",
        "--resume",
    ]
    with pytest.raises(RuntimeError, match="simulated mid-run preemption"):
        render_cli.main(cli_args)

    cp_manifest = json.loads(
        (out_dir / "drr_manifest.json").read_text(encoding="utf-8")
    )
    assert cp_manifest["dataset_info"]["status"] == "interrupted_checkpoint"
    assert cp_manifest["counts"]["total_rendered"] == 2

    # Restore renderer and resume -> renders remaining 2 and reuses first 2
    monkeypatch.setattr(render_cli, "render_pa_drr", orig_render)
    rc = render_cli.main(cli_args)
    assert rc == 0
    final_manifest = json.loads(
        (out_dir / "drr_manifest.json").read_text(encoding="utf-8")
    )
    assert final_manifest["counts"]["total_rendered"] == 4
    assert final_manifest["counts"]["valid"] == 4
    validate_drr_manifest(
        final_manifest,
        split_manifest=split_manifest,
        dataset_root=out_dir,
        verify_file_checksums=True,
    )


def test_canonical_core_partitions_sha256_invariance() -> None:
    """Canonical core split SHA-256 uses excluded_ids only (invariant to --qa-samples reasons & VinDr flag)."""

    def _core_sha(sp: dict[str, Any]) -> str:
        core = {
            "seed": sp["seed"],
            "val_fraction": sp["val_fraction"],
            "partitions": sp["partitions"],
            "excluded_ids": sorted(sp["excluded"].keys()),
        }
        return _canonical_digest(core)

    base = make_ct_split_manifest(
        _audit_records_for_split([f"RibFrac{i}" for i in range(1, 11)]),
        val_fraction=0.2,
        seed=42,
    )
    variant_a = copy.deepcopy(base)
    variant_a.pop("sha256")
    variant_a["excluded"] = {"RibFrac99": ["author_label_wrong"]}
    variant_a["vindr_cross_audit"] = {"checked": False, "overlapping_ids": []}

    variant_b = copy.deepcopy(variant_a)
    variant_b["excluded"] = {
        "RibFrac99": ["author_label_wrong", "insufficient_target_ribs"]
    }
    variant_b["vindr_cross_audit"] = {"checked": True, "overlapping_ids": []}

    assert _core_sha(variant_a) == _core_sha(variant_b)

    real_split = Path(__file__).parents[1] / "data/splits/ribseg_ct_v1.json"
    if real_split.is_file():
        sp_real = json.loads(real_split.read_text(encoding="utf-8"))
        assert (
            _core_sha(sp_real)
            == "a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b"
        )
