"""Offline unit and integration tests for RibSeg v2 CT preparation, mapping, LPS geometry, and splits."""

from __future__ import annotations

import copy
import gzip
import http.client
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from PIL import Image

from ribmapx.drr.ribseg_data import (
    LABELS,
    RIBSEG_V2_EXCLUDED_FLOATING_IDS,
    RIBSEG_V2_TO_TARGET_CHANNEL,
    CaseAuditRecord,
    CompositeNiftiSource,
    LocalNiftiSource,
    QAConfig,
    RemoteHuggingFaceCTSource,
    RibSegCTDataset,
    _extract_label_int_array,
    _http_fetch,
    assign_drr_views_to_split,
    audit_ct_and_label_bytes,
    build_remote_metadata_record,
    compute_affine_obliquity_deg,
    expand_label_map_to_20ch,
    extract_case_id,
    freeze_ct_split_manifest,
    load_ct_and_rib_masks,
    make_ct_split_manifest,
    map_ribseg_v2_labels,
    open_local_sources,
    parse_author_errata_csv,
    reorient_to_lps,
    save_ct_qa_overlay,
    validate_ct_manifest,
    validate_ct_split_manifest,
    verify_no_ct_split_leakage,
    write_ct_manifest,
)


def _nifti_gz_bytes(data: np.ndarray, affine: np.ndarray) -> bytes:
    img = nib.Nifti1Image(data, affine)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(img.to_bytes())
    return buf.getvalue()


def _make_synthetic_lps_pair(
    shape: tuple[int, int, int] = (40, 32, 100),
    spacing: tuple[float, float, float] = (1.0, 1.0, 2.5),
    *,
    include_floating: bool = True,
    missing_raw_ids: set[int] | None = None,
    flip_lr_labels: bool = False,
    invert_si_labels: bool = False,
    rib_hu: float = 350.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic anatomically consistent CT + RibSeg v2 label volume in canonical LPS.

    In canonical LPS:
    - axis 0 (i): Patient Right (i=0, LPS_x < 0, RAS_x > 0) -> Patient Left (i=Nx-1, LPS_x > 0, RAS_x < 0)
    - axis 1 (j): Anterior (j=0) -> Posterior (j=Ny-1)
    - axis 2 (k): Inferior (k=0) -> Superior (k=Nz-1)
    Author RibSeg v2 encoding:
    - 1..12  = Patient LEFT  (L1..L12, superior -> inferior) -> high i
    - 13..24 = Patient RIGHT (R1..R12, superior -> inferior) -> low i
    """
    nx, ny, nz = shape
    dx, dy, dz = spacing
    missing = missing_raw_ids or set()

    # Standard LPS NIfTI RAS+ affine: negative diagonal for X and Y, positive for Z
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
    # Soft-tissue body cylinder (-50..50 HU)
    ct[4 : nx - 4, 4 : ny - 4, 2 : nz - 2] = 20.0
    # Lung air regions (-750 HU)
    ct[7 : nx // 2 - 2, 7 : ny - 7, 15 : nz - 10] = -750.0
    ct[nx // 2 + 2 : nx - 7, 7 : ny - 7, 15 : nz - 10] = -750.0

    seg = np.zeros(shape, dtype=np.int16)
    max_rib = 12 if include_floating else 10

    # Place ribs superior-to-inferior along k (top at nz-8 down to 8)
    z_positions = np.linspace(nz - 8, 8, 12).round().astype(int)
    if invert_si_labels:
        z_positions = z_positions[::-1]

    left_x0, left_x1 = nx - 10, nx - 5  # Patient Left (high i -> LPS_x > 0)
    right_x0, right_x1 = 5, 10  # Patient Right (low i -> LPS_x < 0)
    if flip_lr_labels:
        left_x0, left_x1, right_x0, right_x1 = right_x0, right_x1, left_x0, left_x1

    for rib_num in range(1, max_rib + 1):
        z_c = int(z_positions[rib_num - 1])
        z0, z1 = max(0, z_c - 1), min(nz, z_c + 2)
        # Left rib: raw ID 1..12
        raw_left = rib_num
        if raw_left not in missing:
            seg[left_x0:left_x1, 10:22, z0:z1] = raw_left
            ct[left_x0:left_x1, 10:22, z0:z1] = rib_hu
        # Right rib: raw ID 13..24
        raw_right = 12 + rib_num
        if raw_right not in missing:
            seg[right_x0:right_x1, 10:22, z0:z1] = raw_right
            ct[right_x0:right_x1, 10:22, z0:z1] = rib_hu

    return ct, seg, affine


def _reorient_volume_to_axcodes(
    data: np.ndarray, affine_ras: np.ndarray, target_codes: tuple[str, str, str]
) -> tuple[np.ndarray, np.ndarray]:
    """Helper to generate a synthetic volume in an arbitrary native orientation (e.g., RAS, PIR)."""
    src_ornt = nib.io_orientation(affine_ras)
    dst_ornt = nib.orientations.axcodes2ornt(target_codes)
    transform = nib.orientations.ornt_transform(src_ornt, dst_ornt)
    out_data = np.ascontiguousarray(nib.orientations.apply_orientation(data, transform))
    out_aff = affine_ras @ nib.orientations.inv_ornt_aff(transform, data.shape)
    assert nib.aff2axcodes(out_aff) == target_codes
    return out_data, out_aff


# ---------------------------------------------------------------------------
# 1. Label Mapping Tests (24 Author RibSeg v2 Labels -> 20 Target Channels)
# ---------------------------------------------------------------------------


def test_ribseg_v2_author_mapping_24_to_20_exact():
    raw = np.zeros((25, 2, 2), dtype=np.int16)
    for raw_id in range(1, 25):
        raw[raw_id, :, :] = raw_id

    label_map, valid, summary = map_ribseg_v2_labels(raw, strict=True)
    assert label_map.dtype == np.uint8
    assert valid.shape == (20,) and valid.all()
    assert summary["valid_target_rib_count"] == 20
    assert set(summary["floating_ribs_ignored_present"]) == {"L11", "L12", "R11", "R12"}

    # Verify R1..R10 (channels 0..9, compact values 1..10) come strictly from raw 13..22
    for i in range(1, 11):
        ch = i - 1
        assert LABELS[ch] == f"R{i}"
        assert RIBSEG_V2_TO_TARGET_CHANNEL[12 + i] == ch
        assert np.all(label_map[12 + i] == (ch + 1))

    # Verify L1..L10 (channels 10..19, compact values 11..20) come strictly from raw 1..10
    for i in range(1, 11):
        ch = 10 + (i - 1)
        assert LABELS[ch] == f"L{i}"
        assert RIBSEG_V2_TO_TARGET_CHANNEL[i] == ch
        assert np.all(label_map[i] == (ch + 1))

    # Verify floating ribs 11, 12, 23, 24 are strictly excluded (mapped to 0)
    for flt_id in RIBSEG_V2_EXCLUDED_FLOATING_IDS:
        assert np.all(label_map[flt_id] == 0)

    # Verify 20-channel expansion preserves exact independent channels
    masks_20 = expand_label_map_to_20ch(label_map)
    assert masks_20.shape == (20, 25, 2, 2)
    assert set(np.unique(masks_20).tolist()) == {0, 1}
    assert np.all(masks_20[0, 13] == 1) and masks_20[0].sum() == 4  # R1 = raw 13
    assert np.all(masks_20[9, 22] == 1) and masks_20[9].sum() == 4  # R10 = raw 22
    assert np.all(masks_20[10, 1] == 1) and masks_20[10].sum() == 4  # L1 = raw 1
    assert np.all(masks_20[19, 10] == 1) and masks_20[19].sum() == 4  # L10 = raw 10


def test_mapping_rejects_unexpected_and_non_integer_labels():
    bad_id = np.zeros((4, 4, 4), dtype=np.int16)
    bad_id[0, 0, 0] = 25
    with pytest.raises(ValueError, match="Unexpected RibSeg v2 label IDs"):
        map_ribseg_v2_labels(bad_id, strict=True)

    _, valid, summary = map_ribseg_v2_labels(bad_id, strict=False)
    assert summary["unexpected_raw_ids"] == [25]
    assert not valid.any()

    frac = np.zeros((4, 4, 4), dtype=np.float32)
    frac[1, 1, 1] = 1.5
    with pytest.raises(ValueError, match="Non-integer"):
        map_ribseg_v2_labels(frac, strict=True)

    with pytest.raises(ValueError, match="3D"):
        map_ribseg_v2_labels(np.zeros((4, 4), dtype=np.int16))


# ---------------------------------------------------------------------------
# 2. Orientation Standardization to LPS & World-Coordinate Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "native_codes",
    [
        ("L", "P", "S"),
        ("R", "A", "S"),
        ("L", "A", "S"),
        ("R", "P", "I"),
        ("P", "I", "R"),
        ("S", "P", "L"),
    ],
)
def test_reorient_to_lps_preserves_world_coordinates_and_anatomy(native_codes):
    ct_lps_ref, seg_lps_ref, aff_lps_ref = _make_synthetic_lps_pair()
    ct_native, aff_native = _reorient_volume_to_axcodes(
        ct_lps_ref, aff_lps_ref, native_codes
    )
    seg_native, _ = _reorient_volume_to_axcodes(seg_lps_ref, aff_lps_ref, native_codes)

    ct_out, aff_ras_out, aff_lps_out, orig_codes = reorient_to_lps(
        ct_native, aff_native
    )
    assert orig_codes == native_codes
    assert nib.aff2axcodes(aff_ras_out) == ("L", "P", "S")
    assert ct_out.flags["C_CONTIGUOUS"]
    # Positive strides guarantee torch.from_numpy never fails!
    assert all(s > 0 for s in ct_out.strides)
    assert torch.from_numpy(ct_out).shape == ct_lps_ref.shape
    np.testing.assert_array_equal(ct_out, ct_lps_ref)
    np.testing.assert_allclose(aff_ras_out, aff_lps_ref, atol=1e-6)

    # Full audit pipeline must pass cleanly regardless of native orientation
    rec, vol = audit_ct_and_label_bytes(
        "synthetic_orient",
        _nifti_gz_bytes(ct_native, aff_native),
        _nifti_gz_bytes(seg_native, aff_native),
    )
    assert rec.qa_status == "valid", f"Unexpected QA failure: {rec.qa_reasons}"
    assert vol is not None
    assert vol.orientation == ("L", "P", "S")
    assert vol.valid_channels.all()
    assert rec.anatomical_checks["lr_separation_mm"] > 20.0
    # Verify physical world centroid of R1 (raw 13) matches before & after reorientation
    old_r1_ras = nib.affines.apply_affine(
        aff_native, np.argwhere(seg_native == 13).mean(axis=0)
    )
    new_r1_ras = nib.affines.apply_affine(
        vol.affine_ras, np.argwhere(vol.rib_mask("R1")).mean(axis=0)
    )
    np.testing.assert_allclose(new_r1_ras, old_r1_ras, atol=1e-5)
    # LPS_x = -RAS_x for R1 (< 0 = Patient Right)
    new_r1_lps = nib.affines.apply_affine(
        aff_lps_out, np.argwhere(vol.rib_mask("R1")).mean(axis=0)
    )
    assert new_r1_lps[0] < 0.0


def test_oblique_affine_detected_and_excluded():
    ct, seg, aff = _make_synthetic_lps_pair()
    theta = np.radians(15.0)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    oblique_aff = aff.copy()
    oblique_aff[:3, :3] = rot @ aff[:3, :3]
    assert compute_affine_obliquity_deg(aff) == pytest.approx(0.0, abs=1e-6)
    assert compute_affine_obliquity_deg(oblique_aff) == pytest.approx(15.0, abs=1e-3)

    rec, _ = audit_ct_and_label_bytes(
        "oblique_case",
        _nifti_gz_bytes(ct, oblique_aff),
        _nifti_gz_bytes(seg, oblique_aff),
    )
    assert rec.qa_status == "excluded"
    assert "oblique_affine_exceeds_tolerance" in rec.qa_reasons


# ---------------------------------------------------------------------------
# 3. Corrupted Data, Geometry Mismatch, Missing Thorax, L/R Flip & Errata Tests
# ---------------------------------------------------------------------------


def test_audit_catches_shape_and_affine_mismatches():
    ct, seg, aff = _make_synthetic_lps_pair()

    # Shape mismatch
    rec_sh, vol_sh = audit_ct_and_label_bytes(
        "shape_bad",
        _nifti_gz_bytes(ct, aff),
        _nifti_gz_bytes(seg[:, :, :-2], aff),
    )
    assert rec_sh.qa_status == "excluded"
    assert "ct_seg_shape_mismatch" in rec_sh.qa_reasons
    assert vol_sh is None

    # Affine translation mismatch
    shifted_aff = aff.copy()
    shifted_aff[0, 3] += 5.0
    rec_aff, vol_aff = audit_ct_and_label_bytes(
        "affine_bad",
        _nifti_gz_bytes(ct, aff),
        _nifti_gz_bytes(seg, shifted_aff),
    )
    assert rec_aff.qa_status == "excluded"
    assert "ct_seg_affine_mismatch" in rec_aff.qa_reasons
    assert vol_aff is None


def test_audit_catches_corrupted_nifti_and_non_finite_and_bad_hu():
    ct, seg, aff = _make_synthetic_lps_pair()

    # Corrupted gzip bytes
    rec_corrupt, vol_corrupt = audit_ct_and_label_bytes(
        "corrupt_ct", b"not-a-gzip-file", _nifti_gz_bytes(seg, aff)
    )
    assert rec_corrupt.qa_status == "excluded"
    assert "corrupted_ct_nifti" in rec_corrupt.qa_reasons
    assert vol_corrupt is None

    # Non-finite CT voxels
    ct_nan = ct.copy()
    ct_nan[5, 5, 5] = np.nan
    rec_nan, vol_nan = audit_ct_and_label_bytes(
        "nan_ct", _nifti_gz_bytes(ct_nan, aff), _nifti_gz_bytes(seg, aff)
    )
    assert rec_nan.qa_status == "excluded"
    assert "non_finite_ct_voxels" in rec_nan.qa_reasons
    assert vol_nan is None

    # Uncalibrated [0, 1] CT intensity instead of HU
    ct_unit = np.linspace(0.0, 1.0, ct.size, dtype=np.float32).reshape(ct.shape)
    rec_hu, _ = audit_ct_and_label_bytes(
        "unit_hu", _nifti_gz_bytes(ct_unit, aff), _nifti_gz_bytes(seg, aff)
    )
    assert rec_hu.qa_status == "excluded"
    assert "invalid_hu_intensity_range" in rec_hu.qa_reasons


def test_audit_catches_lr_flip_si_inversion_misaligned_mask_and_incomplete_thorax():
    # 1. Left/Right flipped labels
    ct_lr, seg_lr, aff = _make_synthetic_lps_pair(flip_lr_labels=True)
    rec_lr, _ = audit_ct_and_label_bytes(
        "lr_flipped", _nifti_gz_bytes(ct_lr, aff), _nifti_gz_bytes(seg_lr, aff)
    )
    assert rec_lr.qa_status == "excluded"
    assert "left_right_flip_or_collapsed_sides" in rec_lr.qa_reasons

    # 2. Upside-down Superior-Inferior rib numbering
    ct_si, seg_si, aff = _make_synthetic_lps_pair(invert_si_labels=True)
    rec_si, _ = audit_ct_and_label_bytes(
        "si_inverted", _nifti_gz_bytes(ct_si, aff), _nifti_gz_bytes(seg_si, aff)
    )
    assert rec_si.qa_status == "excluded"
    assert "superior_inferior_inverted_R" in rec_si.qa_reasons
    assert "superior_inferior_inverted_L" in rec_si.qa_reasons

    # 3. Rib mask misaligned into air (-900 HU)
    ct_air, seg_air, aff = _make_synthetic_lps_pair(rib_hu=-900.0)
    # Keep high max HU elsewhere so global HU range check passes while mask-CT check catches misalignment
    ct_air[0, 0, 0] = 600.0
    rec_air, _ = audit_ct_and_label_bytes(
        "mask_in_air", _nifti_gz_bytes(ct_air, aff), _nifti_gz_bytes(seg_air, aff)
    )
    assert rec_air.qa_status == "excluded"
    assert "mask_ct_hu_misalignment" in rec_air.qa_reasons

    # 4. Partial lung scan (short Z extent < 180 mm) & empty mask
    ct_short, seg_short, aff_short = _make_synthetic_lps_pair(
        shape=(40, 32, 40),
        spacing=(1.0, 1.0, 2.5),  # 100 mm Z-extent
    )
    rec_short, _ = audit_ct_and_label_bytes(
        "short_scan",
        _nifti_gz_bytes(ct_short, aff_short),
        _nifti_gz_bytes(np.zeros_like(seg_short), aff_short),
    )
    assert rec_short.qa_status == "excluded"
    assert "incomplete_thorax_z_extent" in rec_short.qa_reasons
    assert "empty_rib_mask" in rec_short.qa_reasons

    # 5. Missing floating ribs (11/12/23/24) ONLY -> MUST REMAIN VALID!
    ct_noflt, seg_noflt, aff_ok = _make_synthetic_lps_pair(include_floating=False)
    rec_noflt, vol_noflt = audit_ct_and_label_bytes(
        "no_floating_ok",
        _nifti_gz_bytes(ct_noflt, aff_ok),
        _nifti_gz_bytes(seg_noflt, aff_ok),
    )
    assert rec_noflt.qa_status == "valid"
    assert vol_noflt is not None and int(vol_noflt.valid_channels.sum()) == 20
    assert any(w.startswith("missing_floating_ribs:") for w in rec_noflt.qa_warnings)

    # 6. Author-flagged wrong label (RibFrac471) excluded even if voxels look plausible
    ct_ok, seg_ok, aff_ok = _make_synthetic_lps_pair()
    rec_errata, _ = audit_ct_and_label_bytes(
        "RibFrac471", _nifti_gz_bytes(ct_ok, aff_ok), _nifti_gz_bytes(seg_ok, aff_ok)
    )
    assert rec_errata.qa_status == "excluded"
    assert "author_label_wrong" in rec_errata.qa_reasons


def test_parse_author_errata_csv_and_case_id_normalization():
    assert extract_case_id("Part1/RibFrac001-image.nii.gz") == "RibFrac1"
    assert extract_case_id("ribseg_v2/seg/RibFrac_42-rib-seg.nii.gz") == "RibFrac42"
    assert extract_case_id("custom_case_a-image.nii.gz") == "custom_case_a"

    csv_sample = (
        "data_id,incomplete_label,missing_cl,missing_labeling,description,\n"
        "RibFrac452.npz,,1,1,partly scanned for lung diagnosis,\n"
        'RibFrac471.npz,1,,,"partly scanned, missing majority ribs, middle",label wrong\n'
        "RibFrac282.npz,1,,,missing floating ribs - 12th,\n"
        "RibFrac282.npz,1,,,missing floating ribs - 12th,\n"
    )
    errata = parse_author_errata_csv(csv_sample)
    assert set(errata) == {"RibFrac452", "RibFrac471", "RibFrac282"}
    assert "author_missing_labeling" in errata["RibFrac452"]["unqualified_reasons"]
    assert "author_label_wrong" in errata["RibFrac471"]["unqualified_reasons"]
    assert "author_missing_majority_ribs" in errata["RibFrac471"]["unqualified_reasons"]
    assert errata["RibFrac282"]["unqualified_reasons"] == []


# ---------------------------------------------------------------------------
# 4. Split Determinism, Freeze Integrity, Anti-Leakage & VinDr Cross-Audit
# ---------------------------------------------------------------------------


def _dummy_records(n_valid: int = 20, n_excluded: int = 2) -> list[CaseAuditRecord]:
    recs: list[CaseAuditRecord] = []
    for i in range(1, n_valid + 1):
        recs.append(
            CaseAuditRecord(
                ct_id=f"RibFrac{i}",
                internal_id=f"RIBSEG-{i:04d}",
                audit_level="full_volume",
                qa_status="valid",
            )
        )
    for j in range(1, n_excluded + 1):
        idx = n_valid + j
        recs.append(
            CaseAuditRecord(
                ct_id=f"RibFrac{idx}",
                internal_id=f"RIBSEG-{idx:04d}",
                audit_level="full_volume",
                qa_status="excluded",
                qa_reasons=["author_label_wrong"],
            )
        )
    return recs


def test_ct_split_80_20_freeze_tampering_and_group_leakage(tmp_path):
    recs = _dummy_records(20, 2)
    split = make_ct_split_manifest(recs, seed=42, val_fraction=0.20)
    assert split["counts"]["train"] == 16
    assert split["counts"]["val"] == 4
    assert split["counts"]["excluded"] == 2
    assert set(split["partitions"]["train"]).isdisjoint(split["partitions"]["val"])
    assert set(split["excluded"]) == {"RibFrac21", "RibFrac22"}
    assert split == make_ct_split_manifest(recs, seed=42, val_fraction=0.20)

    # Freeze idempotence and refusal to overwrite on change
    split_path = tmp_path / "ribseg_ct_v1.json"
    assert freeze_ct_split_manifest(split_path, split) == split
    assert freeze_ct_split_manifest(split_path, split) == split

    tampered = copy.deepcopy(split)
    tampered["partitions"]["train"].append(tampered["partitions"]["val"][0])
    with pytest.raises(ValueError, match="sha256 mismatch"):
        validate_ct_split_manifest(tampered)
    with pytest.raises(ValueError):
        freeze_ct_split_manifest(split_path, tampered)

    # Group-level split: pairs sharing a patient_id must never cross train/val
    groups = {f"RibFrac{i}": f"patient_{(i - 1) // 2}" for i in range(1, 21)}
    grouped_split = make_ct_split_manifest(
        recs, seed=42, val_fraction=0.20, groups=groups
    )
    train_g = {groups[cid] for cid in grouped_split["partitions"]["train"]}
    val_g = {groups[cid] for cid in grouped_split["partitions"]["val"]}
    assert train_g.isdisjoint(val_g)

    # Multi-view DRR split enforcement
    drr_views = []
    for cid in grouped_split["partitions"]["train"][:3]:
        sp = assign_drr_views_to_split(cid, grouped_split)
        for v in range(4):
            drr_views.append({"ct_id": cid, "view_id": f"{cid}_v{v}", "split": sp})
    for cid in grouped_split["partitions"]["val"][:2]:
        sp = assign_drr_views_to_split(cid, grouped_split)
        for v in range(4):
            drr_views.append({"ct_id": cid, "view_id": f"{cid}_v{v}", "split": sp})
    verify_no_ct_split_leakage(drr_views, grouped_split)

    # Introduce multi-view leakage (same CT placed in both train and val)
    leaked_views = [
        *drr_views,
        {"ct_id": drr_views[0]["ct_id"], "view_id": "bad", "split": "val"},
    ]
    with pytest.raises(ValueError, match="assigned to"):
        verify_no_ct_split_leakage(leaked_views, grouped_split)

    # Excluded CT cannot be assigned DRR views
    with pytest.raises(KeyError):
        assign_drr_views_to_split("RibFrac21", grouped_split)


def test_vindr_cross_dataset_overlap_detected(tmp_path):
    recs = _dummy_records(10, 0)
    clean_vindr = tmp_path / "vindr_clean.json"
    clean_vindr.write_text(
        json.dumps(
            {
                "partitions": {
                    "train": ["VinDr_001"],
                    "val": ["VinDr_002"],
                    "test": ["VinDr_003"],
                }
            }
        ),
        encoding="utf-8",
    )
    sp = make_ct_split_manifest(recs, seed=42, vindr_split_path=clean_vindr)
    assert sp["vindr_cross_audit"]["checked"] is True
    assert sp["vindr_cross_audit"]["overlapping_ids"] == []

    leaked_vindr = tmp_path / "vindr_leak.json"
    leaked_vindr.write_text(
        json.dumps(
            {"partitions": {"train": ["VinDr_001"], "val": [], "test": ["RibFrac1"]}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Cross-dataset ID leakage"):
        make_ct_split_manifest(recs, seed=42, vindr_split_path=leaked_vindr)


# ---------------------------------------------------------------------------
# 5. Sources (Dir, ZIP, Composite), Task-2 Dataset API, Overlay & CLI End-to-End
# ---------------------------------------------------------------------------


def test_sources_task2_dataset_overlay_and_cli_end_to_end(tmp_path):
    ct_zip1 = tmp_path / "ribfrac_part1.zip"
    ct_zip2 = tmp_path / "ribfrac_part2.zip"
    seg_zip = tmp_path / "ribseg_v2.zip"

    # Create 5 valid CTs (including 1 native RAS and 1 missing floating ribs) + 1 invalid CT
    ct_ok, seg_ok, aff_ok = _make_synthetic_lps_pair()
    ct_ras, aff_ras = _reorient_volume_to_axcodes(ct_ok, aff_ok, ("R", "A", "S"))
    seg_ras, _ = _reorient_volume_to_axcodes(seg_ok, aff_ok, ("R", "A", "S"))
    ct_noflt, seg_noflt, aff_noflt = _make_synthetic_lps_pair(include_floating=False)
    ct_bad, seg_bad, aff_bad = _make_synthetic_lps_pair(flip_lr_labels=True)

    with (
        zipfile.ZipFile(ct_zip1, "w") as zc1,
        zipfile.ZipFile(ct_zip2, "w") as zc2,
        zipfile.ZipFile(seg_zip, "w") as zs,
    ):
        for i in (1, 2, 3):
            zc1.writestr(
                f"Part1/RibFrac{i}-image.nii.gz", _nifti_gz_bytes(ct_ok, aff_ok)
            )
            zs.writestr(
                f"ribseg_v2/seg/RibFrac{i}-rib-seg.nii.gz",
                _nifti_gz_bytes(seg_ok, aff_ok),
            )
            zs.writestr(f"ribseg_v2/cl/RibFrac{i}.npz", b"ignored-non-nifti")
        # Case 4: native RAS
        zc2.writestr("Part2/RibFrac4-image.nii.gz", _nifti_gz_bytes(ct_ras, aff_ras))
        zs.writestr(
            "ribseg_v2/seg/RibFrac4-rib-seg.nii.gz", _nifti_gz_bytes(seg_ras, aff_ras)
        )
        # Case 5: missing floating ribs only (valid)
        zc2.writestr(
            "Part2/RibFrac5-image.nii.gz", _nifti_gz_bytes(ct_noflt, aff_noflt)
        )
        zs.writestr(
            "ribseg_v2/seg/RibFrac5-rib-seg.nii.gz",
            _nifti_gz_bytes(seg_noflt, aff_noflt),
        )
        # Case 6: L/R flipped (excluded)
        zc2.writestr("Part2/RibFrac6-image.nii.gz", _nifti_gz_bytes(ct_bad, aff_bad))
        zs.writestr(
            "ribseg_v2/seg/RibFrac6-rib-seg.nii.gz", _nifti_gz_bytes(seg_bad, aff_bad)
        )

    # Duplicate archive IDs must fail closed
    with pytest.raises(ValueError, match="Duplicate case_id"):
        CompositeNiftiSource([LocalNiftiSource(ct_zip1), LocalNiftiSource(ct_zip1)])

    # Unsafe ZIP member path must fail closed
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as ze:
        ze.writestr("../escape.nii.gz", b"bad")
    with pytest.raises(ValueError, match="Unsafe"):
        LocalNiftiSource(evil_zip)

    # Run scripts/inspect_ribseg.py CLI end-to-end
    split_out = tmp_path / "splits" / "ribseg_ct_v1.json"
    manifest_out = tmp_path / "processed" / "ribseg_ct_manifest.json"
    qa_dir = tmp_path / "qa"
    script = Path(__file__).parents[1] / "scripts" / "inspect_ribseg.py"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--ct-source",
            str(ct_zip1),
            str(ct_zip2),
            "--seg-source",
            str(seg_zip),
            "--split-out",
            str(split_out),
            "--manifest-out",
            str(manifest_out),
            "--qa-overlays-dir",
            str(qa_dir),
            "--qa-samples",
            "2",
            "--vindr-split",
            str(tmp_path / "nonexistent_vindr.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_report = json.loads(proc.stdout)
    assert cli_report["split_counts"]["train"] == 4
    assert cli_report["split_counts"]["val"] == 1
    assert cli_report["split_counts"]["excluded"] == 1
    assert len(cli_report["saved_qa_overlays"]) == 2
    for png_path in cli_report["saved_qa_overlays"]:
        with Image.open(png_path) as im:
            assert im.mode == "RGB" and im.width > 100 and im.height > 100

    # Verify CLI --verify-split mode
    verify_proc = subprocess.run(
        [sys.executable, str(script), "--verify-split", str(split_out)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(verify_proc.stdout)["status"] == "valid"

    # Task-2 unified API consumption
    ct_source = open_local_sources([ct_zip1, ct_zip2])
    seg_source = open_local_sources(seg_zip)
    split_manifest = json.loads(split_out.read_text(encoding="utf-8"))
    ct_manifest = json.loads(manifest_out.read_text(encoding="utf-8"))

    train_ds = RibSegCTDataset(
        ct_source, seg_source, split_manifest, "train", ct_manifest=ct_manifest
    )
    val_ds = RibSegCTDataset(
        ct_source, seg_source, split_manifest, "val", ct_manifest=ct_manifest
    )
    assert len(train_ds) == 4 and len(val_ds) == 1
    assert set(train_ds.case_ids).isdisjoint(val_ds.case_ids)

    # Load native RAS case through unified Task-2 API regardless of which partition it landed in
    ras_ds = train_ds if "RibFrac4" in train_ds.case_ids else val_ds
    vol = ras_ds.load_by_id("RibFrac4")
    assert vol.orientation == ("L", "P", "S")
    assert vol.ct_lps.dtype == np.float32
    assert vol.label_map_lps.dtype == np.uint8
    assert vol.valid_channels.shape == (20,) and vol.valid_channels.all()
    masks_20 = vol.rib_masks_20ch()
    assert masks_20.shape == (20, *vol.ct_lps.shape)
    assert len(list(vol.iter_rib_masks())) == 20
    assert vol.pa_projection_contract()["orientation"] == "LPS"

    # Direct loader rejects excluded L/R flipped case when require_valid_qa=True
    with pytest.raises(ValueError, match="failed QA"):
        load_ct_and_rib_masks(ct_source, seg_source, "RibFrac6", require_valid_qa=True)

    # Overlay helper works directly too
    png = save_ct_qa_overlay(vol, tmp_path / "direct_overlay.png", panel_height=256)
    assert png.is_file()

    # Cross-split access rejected
    with pytest.raises(KeyError):
        train_ds.load_by_id(val_ds.case_ids[0])
    with pytest.raises(ValueError, match="Unknown CT split"):
        RibSegCTDataset(ct_source, seg_source, split_manifest, "test")

    # Manifest write helper preserves split sha
    written = write_ct_manifest(
        tmp_path / "m2.json", ct_manifest["cases"], split_manifest
    )
    assert written["split_sha256"] == split_manifest["sha256"]
    assert QAConfig().min_target_ribs == 16

    # Verify CLI --verify-split with --verify-manifest
    verify_both = subprocess.run(
        [
            sys.executable,
            str(script),
            "--verify-split",
            str(split_out),
            "--verify-manifest",
            str(manifest_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    verify_both_json = json.loads(verify_both.stdout)
    assert verify_both_json["manifest_sha256"] == ct_manifest["sha256"]

    # CLI --reuse-existing-split keeps the frozen split intact while updating manifest
    reuse_manifest_out = tmp_path / "processed" / "reused_manifest.json"
    reuse_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--ct-source",
            str(ct_zip1),
            str(ct_zip2),
            "--seg-source",
            str(seg_zip),
            "--split-out",
            str(split_out),
            "--manifest-out",
            str(reuse_manifest_out),
            "--qa-overlays-dir",
            str(qa_dir),
            "--qa-samples",
            "0",
            "--reuse-existing-split",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    reuse_json = json.loads(reuse_proc.stdout)
    assert reuse_json["split_sha256"] == split_manifest["sha256"]
    assert reuse_manifest_out.is_file()


def test_missing_sqform_single_rib_swap_outlier_ct_and_truncated_nifti():
    ct, seg, aff = _make_synthetic_lps_pair()

    # 1. Missing sform_code and qform_code (both 0) must be excluded, never guessed
    img_ct_nf = nib.Nifti1Image(ct, aff)
    img_ct_nf.set_sform(None, code=0)
    img_ct_nf.set_qform(None, code=0)
    img_seg_nf = nib.Nifti1Image(seg, aff)
    img_seg_nf.set_sform(None, code=0)
    img_seg_nf.set_qform(None, code=0)
    buf_ct, buf_seg = io.BytesIO(), io.BytesIO()
    with gzip.GzipFile(fileobj=buf_ct, mode="wb") as gz:
        gz.write(img_ct_nf.to_bytes())
    with gzip.GzipFile(fileobj=buf_seg, mode="wb") as gz:
        gz.write(img_seg_nf.to_bytes())
    rec_nf, vol_nf = audit_ct_and_label_bytes(
        "missing_sqform", buf_ct.getvalue(), buf_seg.getvalue()
    )
    assert rec_nf.qa_status == "excluded"
    assert "missing_nifti_orientation_metadata" in rec_nf.qa_reasons
    assert vol_nf is None

    # 2. Single-rib L/R side swap (R3 <-> L3) must be caught despite valid global mean
    seg_swap = seg.copy()
    m_r3 = seg == 15
    m_l3 = seg == 3
    seg_swap[m_r3] = 3
    seg_swap[m_l3] = 15
    rec_swap, _ = audit_ct_and_label_bytes(
        "single_rib_swap", _nifti_gz_bytes(ct, aff), _nifti_gz_bytes(seg_swap, aff)
    )
    assert rec_swap.qa_status == "excluded"
    assert "per_rib_side_mismatch" in rec_swap.qa_reasons
    assert "R3" in rec_swap.anatomical_checks["side_swapped_ribs"]
    assert "L3" in rec_swap.anatomical_checks["side_swapped_ribs"]

    # 3. Mostly-constant CT with 2 extreme outlier voxels must be excluded
    ct_outlier = np.zeros_like(ct)
    ct_outlier[0, 0, 0] = -1000.0
    ct_outlier[0, 0, 1] = 1000.0
    rec_out, _ = audit_ct_and_label_bytes(
        "outlier_flat_ct",
        _nifti_gz_bytes(ct_outlier, aff),
        _nifti_gz_bytes(seg, aff),
    )
    assert rec_out.qa_status == "excluded"
    assert "invalid_hu_intensity_range" in rec_out.qa_reasons
    assert "mask_ct_hu_misalignment" in rec_out.qa_reasons

    # 4. Truncated gzip payload & uncompressed .nii & in-memory Nifti1Image extraction
    gz_ct = _nifti_gz_bytes(ct, aff)
    gz_seg = _nifti_gz_bytes(seg, aff)
    rec_trunc, vol_trunc = audit_ct_and_label_bytes("trunc", gz_ct[:400], gz_seg)
    assert rec_trunc.qa_status == "excluded"
    assert "voxel_decode_error" in rec_trunc.qa_reasons
    assert vol_trunc is None

    rec_raw, vol_raw = audit_ct_and_label_bytes(
        "uncompressed_nii",
        nib.Nifti1Image(ct, aff).to_bytes(),
        nib.Nifti1Image(seg, aff).to_bytes(),
        ct_filename="c.nii",
        seg_filename="s.nii",
    )
    assert rec_raw.qa_status == "valid" and vol_raw is not None
    assert np.array_equal(_extract_label_int_array(nib.Nifti1Image(seg, aff)), seg)


def test_author_errata_ribfrac474_remote_header_qa_and_manifest_integrity(tmp_path):
    # Author errata catches RibFrac474 severe truncation while keeping RibFrac404
    csv_text = (
        "data_id,incomplete_label,missing_cl,missing_labeling,description,\n"
        'RibFrac474.npz,1,,,"partly scanned for lung diagnosis, missing floating ribs - 5 (partly) ~ 12th",label right\n'
        'RibFrac404.npz,1,,,"partly scanned, missing floating ribs - 7 ~ 12th",\n'
    )
    errata = parse_author_errata_csv(csv_text)
    assert "author_missing_majority_ribs" in errata["RibFrac474"]["unqualified_reasons"]
    assert errata["RibFrac404"]["unqualified_reasons"] == []

    # Built-in AUTHOR_UNQUALIFIED_REASONS cannot be shadowed even if custom CSV omits reason
    rec_474 = build_remote_metadata_record(
        "RibFrac474",
        {"filename": "RibFrac474-image.nii.gz"},
        {"filename": "RibFrac474-rib-seg.nii.gz"},
        author_errata={
            "RibFrac474": {"unqualified_reasons": [], "description": "note"}
        },
    )
    assert rec_474.qa_status == "excluded"
    assert "author_missing_majority_ribs" in rec_474.qa_reasons

    # Remote header_meta catches short Z (e.g. RibFrac570 = 179.1mm), obliquity, bad spacing, missing sform/qform
    rec_570 = build_remote_metadata_record(
        "RibFrac570",
        {"filename": "RibFrac570-image.nii.gz"},
        {"filename": "RibFrac570-rib-seg.nii.gz"},
        header_meta={
            "shape": [512, 512, 199],
            "spacing_mm": [0.781, 0.781, 0.9],
            "orientation": "LPS",
            "obliquity_deg": 0.0,
            "sform_code": 2,
            "qform_code": 0,
        },
    )
    assert rec_570.qa_status == "excluded"
    assert "incomplete_thorax_z_extent" in rec_570.qa_reasons
    assert rec_570.z_extent_mm == pytest.approx(179.1, abs=0.05)

    rec_bad_hdr = build_remote_metadata_record(
        "RibFrac999",
        {"filename": "RibFrac999-image.nii.gz"},
        {"filename": "RibFrac999-rib-seg.nii.gz"},
        header_meta={
            "shape": [512, 512, 300],
            "spacing_mm": [4.0, 4.0, 1.0],
            "orientation": "RAS",
            "obliquity_deg": 12.0,
            "sform_code": 0,
            "qform_code": 0,
        },
    )
    assert rec_bad_hdr.qa_status == "excluded"
    assert "missing_nifti_orientation_metadata" in rec_bad_hdr.qa_reasons
    assert "oblique_affine_exceeds_tolerance" in rec_bad_hdr.qa_reasons
    assert "invalid_voxel_spacing" in rec_bad_hdr.qa_reasons

    # Split hash must stay stable as pending_full_volume_qc cases transition to valid
    recs_p1 = [
        CaseAuditRecord(
            ct_id=f"RibFrac{i}",
            internal_id=f"RIBSEG-{i:04d}",
            audit_level="full_volume" if i <= 2 else "remote_metadata",
            qa_status="valid" if i <= 2 else "pending_full_volume_qc",
        )
        for i in range(1, 21)
    ]
    recs_all = _dummy_records(20, 0)
    sp_p1 = make_ct_split_manifest(recs_p1, seed=42, include_pending=True)
    sp_all = make_ct_split_manifest(recs_all, seed=42, include_pending=False)
    assert sp_p1 == sp_all
    validate_ct_split_manifest(sp_p1, recs_p1)

    # Grouped split validates cleanly with records even when groups arg is omitted
    groups = {f"RibFrac{i}": f"patient_{(i - 1) // 2}" for i in range(1, 21)}
    sp_grp = make_ct_split_manifest(recs_all, seed=42, groups=groups)
    validate_ct_split_manifest(sp_grp, recs_all)

    # Bogus counts with recomputed sha256 must be rejected
    bad_counts = copy.deepcopy(sp_all)
    bad_counts.pop("sha256")
    bad_counts["counts"]["train"] = 999
    from ribmapx.drr.ribseg_data import _canonical_digest

    bad_counts["sha256"] = _canonical_digest(bad_counts)
    with pytest.raises(ValueError, match="counts inconsistent"):
        validate_ct_split_manifest(bad_counts)

    # Tampered ct_manifest must be rejected by validate_ct_manifest and RibSegCTDataset
    ct, seg, aff = _make_synthetic_lps_pair()
    ct_dir, seg_dir = tmp_path / "ct", tmp_path / "seg"
    ct_dir.mkdir()
    seg_dir.mkdir()
    gz_ct, gz_seg = _nifti_gz_bytes(ct, aff), _nifti_gz_bytes(seg, aff)
    for i in range(1, 11):
        (ct_dir / f"RibFrac{i}-image.nii.gz").write_bytes(gz_ct)
        (seg_dir / f"RibFrac{i}-rib-seg.nii.gz").write_bytes(gz_seg)
    recs10 = _dummy_records(10, 0)
    sp10 = make_ct_split_manifest(recs10, seed=42)
    m10 = write_ct_manifest(tmp_path / "m10.json", recs10, sp10)
    validate_ct_manifest(m10, split_manifest=sp10)

    tampered_m10 = copy.deepcopy(m10)
    tampered_m10["cases"][0]["qa_status"] = "excluded"
    with pytest.raises(ValueError, match="CT manifest sha256 mismatch"):
        validate_ct_manifest(tampered_m10, split_manifest=sp10)
    with pytest.raises(ValueError, match="CT manifest sha256 mismatch"):
        RibSegCTDataset(
            LocalNiftiSource(ct_dir),
            LocalNiftiSource(seg_dir),
            sp10,
            "train",
            ct_manifest=tampered_m10,
        )


def test_http_fetch_retry_local_header_probe_and_hf_cache_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    # 1. _http_fetch retries http.client.IncompleteRead and RemoteDisconnected cleanly
    calls = {"n": 0}

    class _FakeResp:
        def __init__(self, payload: bytes, url: str) -> None:
            self._payload = payload
            self._url = url
            self.headers: dict[str, str] = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return self._payload

        def geturl(self) -> str:
            return self._url

    def _flaky_urlopen(req, timeout=60.0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise http.client.IncompleteRead(b"part", 10)
        if calls["n"] == 2:
            raise http.client.RemoteDisconnected("closed")
        return _FakeResp(b"ok-bytes", req.full_url)

    monkeypatch.setattr(urllib.request, "urlopen", _flaky_urlopen)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    data, _, final_url = _http_fetch("https://example.org/item.nii.gz", retries=4)
    assert data == b"ok-bytes"
    assert final_url == "https://example.org/item.nii.gz"
    assert calls["n"] == 3

    # 2. LocalNiftiSource & CompositeNiftiSource read_nifti_header (dir + ZIP, .nii.gz + .nii)
    ct, seg, aff = _make_synthetic_lps_pair(shape=(24, 20, 80), spacing=(1.1, 1.2, 2.5))
    ct_ras, aff_ras = _reorient_volume_to_axcodes(ct, aff, ("R", "A", "S"))
    ct_dir = tmp_path / "hdr_dir"
    ct_dir.mkdir()
    (ct_dir / "RibFrac1-image.nii.gz").write_bytes(_nifti_gz_bytes(ct, aff))
    (ct_dir / "RibFrac2-image.nii").write_bytes(
        nib.Nifti1Image(ct_ras, aff_ras).to_bytes()
    )

    seg_zip = tmp_path / "hdr_seg.zip"
    with zipfile.ZipFile(seg_zip, "w") as zf:
        zf.writestr("seg/RibFrac1-rib-seg.nii.gz", _nifti_gz_bytes(seg, aff))
        zf.writestr("seg/RibFrac2-rib-seg.nii.gz", _nifti_gz_bytes(seg, aff_ras))

    dir_src = LocalNiftiSource(ct_dir)
    zip_src = LocalNiftiSource(seg_zip)
    comp_src = CompositeNiftiSource([dir_src])

    h1 = dir_src.read_nifti_header("RibFrac1")
    h1_comp = comp_src.read_nifti_header("RibFrac1")
    assert h1 == h1_comp
    assert h1["shape"] == [24, 20, 80]
    assert h1["spacing_mm"] == pytest.approx([1.1, 1.2, 2.5], abs=1e-4)
    assert h1["orientation"] == "LPS"
    assert h1["sform_code"] > 0 or h1["qform_code"] > 0

    h2 = dir_src.read_nifti_header("RibFrac2")
    assert h2["orientation"] == "RAS"

    hz = zip_src.read_nifti_header("RibFrac2")
    assert hz["orientation"] == "RAS"
    assert hz["shape"] == [24, 20, 80]

    # 3. RemoteHuggingFaceCTSource.read_bytes rejects corrupt non-gzip cache & re-fetches
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    bad_cached = cache_dir / "RibFrac1-image.nii.gz"
    bad_cached.write_bytes(b"<html>corrupt</html>")
    valid_gz = _nifti_gz_bytes(ct, aff)

    def _hf_urlopen(req, timeout=60.0):
        url = req.full_url
        if url.endswith("train.jsonl"):
            row = json.dumps(
                {"case_id": "RibFrac1", "image": "images/RibFrac1-image.nii.gz"}
            )
            return _FakeResp((row + "\n").encode("utf-8"), url)
        if url.endswith("val.jsonl"):
            return _FakeResp(b"", url)
        return _FakeResp(valid_gz, url)

    monkeypatch.setattr(urllib.request, "urlopen", _hf_urlopen)
    hf = RemoteHuggingFaceCTSource("MedOtter/RibFrac2020", cache_dir=cache_dir)
    fetched = hf.read_bytes("RibFrac1")
    assert fetched == valid_gz
    assert bad_cached.read_bytes() == valid_gz


def test_remote_http_range_url_refresh_and_remote_zip_read_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error
    import urllib.request

    from ribmapx.drr.ribseg_data import RemoteZipNiftiSource, _RemoteHttpRangeFile

    # Build a valid archive large enough that its beginning is outside tail cache
    pad_bytes = b"P" * (300 * 1024)
    _ct, seg, aff = _make_synthetic_lps_pair(shape=(12, 12, 16))
    payload = _nifti_gz_bytes(seg, aff)
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("ribseg_v2/seg/RibFrac1-rib-seg.nii.gz", payload)
        zf.writestr("ribseg_v2/cl/RibFrac1_pad.npz", pad_bytes)
    zip_bytes = zip_buf.getvalue()

    state = {"cdn_gen": 1, "expired_403_once": True}

    class _RangeResp:
        def __init__(self, body: bytes, final_url: str, start: int, total: int) -> None:
            self._body = body
            self._url = final_url
            end = start + len(body) - 1 if body else start
            self.headers = {"Content-Range": f"bytes {start}-{end}/{total}"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return self._body

        def geturl(self) -> str:
            return self._url

    def _mock_urlopen(req, timeout=60.0):
        url = req.full_url
        rng = req.get_header("Range") or "bytes=0-0"
        s_str, e_str = rng.replace("bytes=", "").split("-")
        start = int(s_str)
        end = int(e_str)
        if url == "https://zenodo.org/api/records/1/files/ribseg.zip/content":
            target = f"https://cdn.example.org/signed_v{state['cdn_gen']}"
            return _RangeResp(zip_bytes[start : end + 1], target, start, len(zip_bytes))
        if (
            url == "https://cdn.example.org/signed_v1"
            and start == 0
            and state["expired_403_once"]
        ):
            state["expired_403_once"] = False
            state["cdn_gen"] = 2
            raise urllib.error.HTTPError(url, 403, "Signed URL expired", {}, None)
        if url in {
            "https://cdn.example.org/signed_v1",
            "https://cdn.example.org/signed_v2",
        }:
            return _RangeResp(zip_bytes[start : end + 1], url, start, len(zip_bytes))
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _mock_urlopen)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    rf = _RemoteHttpRangeFile(
        "https://zenodo.org/api/records/1/files/ribseg.zip/content"
    )
    assert rf.url == "https://cdn.example.org/signed_v1"
    rf.seek(0)
    head = rf.read(64)
    assert head == zip_bytes[:64]
    assert rf.url == "https://cdn.example.org/signed_v2"

    # RemoteZipNiftiSource.read_bytes retries transient zipfile/network errors with URL refresh
    rzip = RemoteZipNiftiSource(
        "https://zenodo.org/api/records/1/files/ribseg.zip/content",
        suffix_filter=".nii.gz",
    )
    orig_zipfile = zipfile.ZipFile
    read_calls = {"n": 0}
    refresh_calls = {"n": 0}
    orig_refresh = rzip._remote_file.refresh_url

    def _tracked_refresh() -> str:
        refresh_calls["n"] += 1
        return orig_refresh()

    monkeypatch.setattr(rzip._remote_file, "refresh_url", _tracked_refresh)

    class _FlakyZipFile:
        def __init__(self, fobj):
            self._inner = orig_zipfile(fobj)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def read(self, name: str) -> bytes:
            read_calls["n"] += 1
            if read_calls["n"] == 1:
                raise zipfile.BadZipFile("transient corrupted range chunk")
            return self._inner.read(name)

    monkeypatch.setattr(zipfile, "ZipFile", _FlakyZipFile)
    fetched_member = rzip.read_bytes("RibFrac1")
    assert fetched_member == payload
    assert read_calls["n"] == 2
    assert refresh_calls["n"] == 1
    # Unknown case fails immediately with KeyError (not caught by retry loop)
    with pytest.raises(KeyError):
        rzip.read_bytes("RibFrac999")


@pytest.mark.parametrize(
    ("train_ids", "val_ids"),
    [
        ([], ["RibFrac1"]),
        (["RibFrac1"], []),
        ([], []),
    ],
)
def test_validate_ct_split_manifest_rejects_empty_partitions(train_ids, val_ids):
    from ribmapx.drr.ribseg_data import _canonical_digest

    recs = _dummy_records(10, 0)
    sp = make_ct_split_manifest(recs, seed=42)
    bad = copy.deepcopy(sp)
    bad.pop("sha256")
    eligible = [*train_ids, *val_ids]
    bad["partitions"] = {"train": list(train_ids), "val": list(val_ids)}
    bad["group_map"] = {cid: cid for cid in eligible}
    bad["group_map_sha256"] = _canonical_digest(bad["group_map"])
    bad["case_to_split"] = {
        **{cid: "train" for cid in train_ids},
        **{cid: "val" for cid in val_ids},
    }
    bad["counts"] = {
        "total_catalog": len(eligible),
        "eligible": len(eligible),
        "train": len(train_ids),
        "val": len(val_ids),
        "excluded": 0,
        "unique_groups": len(set(eligible)),
    }
    bad["sha256"] = _canonical_digest(bad)
    with pytest.raises(ValueError, match="non-empty"):
        validate_ct_split_manifest(bad)


def test_manifest_excluded_after_split_freeze_and_validation_guards(tmp_path):
    from ribmapx.drr.ribseg_data import _canonical_digest

    # Freeze a split while all 10 CTs are eligible (simulating remote metadata audit)
    recs_initial = _dummy_records(10, 0)
    sp = make_ct_split_manifest(recs_initial, seed=42)
    train_fail_id = sp["partitions"]["train"][0]
    val_fail_id = sp["partitions"]["val"][0]

    # Simulate full-volume QA excluding one train CT and one val CT after split freeze
    caller_warnings = ["existing_warning"]
    recs_after: list[CaseAuditRecord | dict] = []
    for rec in recs_initial:
        if rec.ct_id == train_fail_id:
            # Pass as plain dict to verify caller's qa_warnings list is not mutated
            d = rec.to_dict()
            d["qa_status"] = "excluded"
            d["qa_reasons"] = ["mask_ct_hu_misalignment"]
            d["qa_warnings"] = caller_warnings
            d["split"] = "train"
            recs_after.append(d)
        elif rec.ct_id == val_fail_id:
            rec_copy = copy.deepcopy(rec)
            rec_copy.qa_status = "excluded"
            rec_copy.qa_reasons = ["left_right_flip_or_collapsed_sides"]
            rec_copy.split = "val"
            recs_after.append(rec_copy)
        else:
            recs_after.append(rec)

    manifest = write_ct_manifest(tmp_path / "m_after.json", recs_after, sp)
    assert caller_warnings == ["existing_warning"]
    validate_ct_manifest(manifest, split_manifest=sp)

    by_id = {c["ct_id"]: c for c in manifest["cases"]}
    assert by_id[train_fail_id]["split"] is None
    assert "excluded_after_split_freeze:train" in by_id[train_fail_id]["qa_warnings"]
    assert by_id[val_fail_id]["split"] is None
    assert "excluded_after_split_freeze:val" in by_id[val_fail_id]["qa_warnings"]

    # Non-excluded cases preserve their exact frozen partition
    for cid in sp["partitions"]["train"]:
        if cid != train_fail_id:
            assert by_id[cid]["split"] == "train"
    for cid in sp["partitions"]["val"]:
        if cid != val_fail_id:
            assert by_id[cid]["split"] == "val"

    # Re-writing manifest from manifest["cases"] is idempotent (no duplicate warning)
    manifest_rewritten = write_ct_manifest(
        tmp_path / "m_after2.json", manifest["cases"], sp
    )
    rewritten_warnings = {
        c["ct_id"]: c["qa_warnings"] for c in manifest_rewritten["cases"]
    }
    assert (
        rewritten_warnings[train_fail_id].count("excluded_after_split_freeze:train")
        == 1
    )
    assert rewritten_warnings[val_fail_id].count("excluded_after_split_freeze:val") == 1

    # RibSegCTDataset skips newly excluded CTs when given the updated manifest
    ct, seg, aff = _make_synthetic_lps_pair()
    ct_dir, seg_dir = tmp_path / "ct_re", tmp_path / "seg_re"
    ct_dir.mkdir()
    seg_dir.mkdir()
    gz_ct, gz_seg = _nifti_gz_bytes(ct, aff), _nifti_gz_bytes(seg, aff)
    for i in range(1, 11):
        (ct_dir / f"RibFrac{i}-image.nii.gz").write_bytes(gz_ct)
        (seg_dir / f"RibFrac{i}-rib-seg.nii.gz").write_bytes(gz_seg)
    train_ds = RibSegCTDataset(
        LocalNiftiSource(ct_dir),
        LocalNiftiSource(seg_dir),
        sp,
        "train",
        ct_manifest=manifest,
    )
    val_ds = RibSegCTDataset(
        LocalNiftiSource(ct_dir),
        LocalNiftiSource(seg_dir),
        sp,
        "val",
        ct_manifest=manifest,
    )
    assert train_fail_id not in train_ds.case_ids
    assert val_fail_id not in val_ds.case_ids
    assert len(train_ds) == len(sp["partitions"]["train"]) - 1
    assert len(val_ds) == len(sp["partitions"]["val"]) - 1

    # Duplicate ct_id rejected by write_ct_manifest
    with pytest.raises(ValueError, match="Duplicate ct_id"):
        write_ct_manifest(tmp_path / "dup.json", [recs_initial[0], recs_initial[0]], sp)

    def _resign(m: dict) -> dict:
        out = copy.deepcopy(m)
        out.pop("sha256", None)
        out["sha256"] = _canonical_digest(out)
        return out

    # 1. Excluded case carrying non-null split must be rejected (with & without split_manifest)
    bad_excl = copy.deepcopy(manifest)
    for c in bad_excl["cases"]:
        if c["ct_id"] == train_fail_id:
            c["split"] = "train"
    bad_excl = _resign(bad_excl)
    with pytest.raises(ValueError, match="must have split=None"):
        validate_ct_manifest(bad_excl)
    with pytest.raises(ValueError, match="must have split=None"):
        validate_ct_manifest(bad_excl, split_manifest=sp)

    # 2. Tampered split_counts must be rejected when split_manifest is supplied
    bad_counts = copy.deepcopy(manifest)
    bad_counts["split_counts"]["train"] = 999
    bad_counts = _resign(bad_counts)
    with pytest.raises(ValueError, match="split_counts does not match"):
        validate_ct_manifest(bad_counts, split_manifest=sp)

    # 3. Non-excluded case with wrong partition must be rejected against split_manifest
    other_train_id = sp["partitions"]["train"][1]
    bad_part = copy.deepcopy(manifest)
    for c in bad_part["cases"]:
        if c["ct_id"] == other_train_id:
            c["split"] = "val"
    bad_part = _resign(bad_part)
    with pytest.raises(ValueError, match="expected 'train' from split_manifest"):
        validate_ct_manifest(bad_part, split_manifest=sp)

    # 4. Unknown split string (e.g. 'test') must be rejected
    bad_split_val = copy.deepcopy(manifest)
    for c in bad_split_val["cases"]:
        if c["ct_id"] == other_train_id:
            c["split"] = "test"
    bad_split_val = _resign(bad_split_val)
    with pytest.raises(ValueError, match="invalid split"):
        validate_ct_manifest(bad_split_val)


def test_cli_reuse_existing_split_excludes_failed_case_and_posix_summary_paths(
    tmp_path,
):
    ct_ok, seg_ok, aff_ok = _make_synthetic_lps_pair()
    ct_bad, seg_bad, aff_bad = _make_synthetic_lps_pair(flip_lr_labels=True)
    gz_ct_ok, gz_seg_ok = (
        _nifti_gz_bytes(ct_ok, aff_ok),
        _nifti_gz_bytes(seg_ok, aff_ok),
    )
    gz_ct_bad, gz_seg_bad = (
        _nifti_gz_bytes(ct_bad, aff_bad),
        _nifti_gz_bytes(seg_bad, aff_bad),
    )

    ct_zip_v1 = tmp_path / "ct_v1.zip"
    seg_zip_v1 = tmp_path / "seg_v1.zip"
    with zipfile.ZipFile(ct_zip_v1, "w") as zc, zipfile.ZipFile(seg_zip_v1, "w") as zs:
        for i in range(1, 7):
            zc.writestr(f"RibFrac{i}-image.nii.gz", gz_ct_ok)
            zs.writestr(f"RibFrac{i}-rib-seg.nii.gz", gz_seg_ok)

    split_out = tmp_path / "splits" / "ribseg_ct_v1.json"
    manifest_v1 = tmp_path / "processed" / "manifest_v1.json"
    qa_dir = tmp_path / "qa"
    script = Path(__file__).parents[1] / "scripts" / "inspect_ribseg.py"

    proc1 = subprocess.run(
        [
            sys.executable,
            str(script),
            "--ct-source",
            str(ct_zip_v1),
            "--seg-source",
            str(seg_zip_v1),
            "--split-out",
            str(split_out),
            "--manifest-out",
            str(manifest_v1),
            "--qa-overlays-dir",
            str(qa_dir),
            "--qa-samples",
            "0",
            "--vindr-split",
            str(tmp_path / "missing_vindr.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary1 = json.loads(proc1.stdout)
    assert "\\" not in summary1["split_path"]
    assert "\\" not in summary1["manifest_path"]
    assert summary1["split_path"] == split_out.as_posix()
    assert summary1["manifest_path"] == manifest_v1.as_posix()

    frozen_split = json.loads(split_out.read_text(encoding="utf-8"))
    failed_id = frozen_split["partitions"]["train"][0]

    # Build v2 archives where `failed_id` now fails full-volume QA (L/R flip)
    ct_zip_v2 = tmp_path / "ct_v2.zip"
    seg_zip_v2 = tmp_path / "seg_v2.zip"
    with zipfile.ZipFile(ct_zip_v2, "w") as zc, zipfile.ZipFile(seg_zip_v2, "w") as zs:
        for i in range(1, 7):
            cid = f"RibFrac{i}"
            if cid == failed_id:
                zc.writestr(f"{cid}-image.nii.gz", gz_ct_bad)
                zs.writestr(f"{cid}-rib-seg.nii.gz", gz_seg_bad)
            else:
                zc.writestr(f"{cid}-image.nii.gz", gz_ct_ok)
                zs.writestr(f"{cid}-rib-seg.nii.gz", gz_seg_ok)

    manifest_v2 = tmp_path / "processed" / "manifest_v2.json"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(script),
            "--ct-source",
            str(ct_zip_v2),
            "--seg-source",
            str(seg_zip_v2),
            "--split-out",
            str(split_out),
            "--manifest-out",
            str(manifest_v2),
            "--qa-overlays-dir",
            str(qa_dir),
            "--qa-samples",
            "0",
            "--reuse-existing-split",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary2 = json.loads(proc2.stdout)
    saved_summary = json.loads(
        (qa_dir / "audit_summary.json").read_text(encoding="utf-8")
    )
    assert summary2 == saved_summary
    assert summary2["split_sha256"] == frozen_split["sha256"]
    assert summary2["split_path"] == split_out.as_posix()
    assert summary2["manifest_path"] == manifest_v2.as_posix()
    assert "\\" not in summary2["split_path"]
    assert "\\" not in summary2["manifest_path"]

    # Both manifest and CLI summary must report split=None + freeze warning on failed_id
    m2 = json.loads(manifest_v2.read_text(encoding="utf-8"))
    validate_ct_manifest(m2, split_manifest=frozen_split)
    assert all("\\" not in p for p in m2["dataset_info"]["ct_sources"])
    assert all("\\" not in p for p in m2["dataset_info"]["seg_sources"])
    m2_case = next(c for c in m2["cases"] if c["ct_id"] == failed_id)
    assert m2_case["qa_status"] == "excluded"
    assert m2_case["split"] is None
    assert "excluded_after_split_freeze:train" in m2_case["qa_warnings"]

    sample_entry = next(
        s for s in summary2["full_volume_samples"] if s["ct_id"] == failed_id
    )
    assert sample_entry["qa_status"] == "excluded"
    assert sample_entry["split"] is None
    assert "excluded_after_split_freeze:train" in sample_entry["qa_warnings"]

    # CLI --verify-split + --verify-manifest must pass on the updated manifest
    verify_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--verify-split",
            str(split_out),
            "--verify-manifest",
            str(manifest_v2),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(verify_proc.stdout)["status"] == "valid"

    # Standalone --verify-manifest (without --verify-split) must also work cleanly
    verify_manifest_only = subprocess.run(
        [
            sys.executable,
            str(script),
            "--verify-manifest",
            str(manifest_v2),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    only_json = json.loads(verify_manifest_only.stdout)
    assert only_json["status"] == "valid"
    assert only_json["manifest_sha256"] == m2["sha256"]
    assert only_json["split_manifest_verified"] is False


def test_manifest_and_split_strict_validation_edge_cases(tmp_path):
    from ribmapx.drr.ribseg_data import _canonical_digest

    def _resign(d: dict) -> dict:
        out = copy.deepcopy(d)
        out.pop("sha256", None)
        out["sha256"] = _canonical_digest(out)
        return out

    recs = _dummy_records(10, 1)
    sp = make_ct_split_manifest(recs, seed=42)
    m_full = write_ct_manifest(tmp_path / "m_full.json", recs, sp)
    validate_ct_manifest(m_full, split_manifest=sp)

    # 1. write_ct_manifest rejects empty records, bogus qa_status, bogus audit_level, unknown CT
    with pytest.raises(ValueError, match="empty record list"):
        write_ct_manifest(tmp_path / "empty.json", [], sp)

    bad_status_recs = copy.deepcopy(recs)
    bad_status_recs[0].qa_status = "bogus_status"
    with pytest.raises(ValueError, match="Invalid qa_status"):
        write_ct_manifest(tmp_path / "bad_st.json", bad_status_recs, sp)

    bad_audit_recs = copy.deepcopy(recs)
    bad_audit_recs[0].audit_level = "bogus_level"
    with pytest.raises(ValueError, match="Invalid audit_level"):
        write_ct_manifest(tmp_path / "bad_al.json", bad_audit_recs, sp)

    extra_recs = [
        *recs,
        CaseAuditRecord(
            ct_id="UnknownCT999",
            internal_id="CT-UnknownCT999",
            audit_level="full_volume",
            qa_status="valid",
        ),
    ]
    with pytest.raises(ValueError, match="unknown case"):
        write_ct_manifest(tmp_path / "extra.json", extra_recs, sp)

    # 2. validate_ct_manifest rejects empty cases, missing ct_id, bogus status/audit_level
    empty_m = copy.deepcopy(m_full)
    empty_m["cases"] = []
    empty_m["qa_status_counts"] = {}
    empty_m["audit_level_counts"] = {}
    with pytest.raises(ValueError, match="must not be empty"):
        validate_ct_manifest(_resign(empty_m))

    missing_cid_m = copy.deepcopy(m_full)
    missing_cid_m["cases"][0].pop("ct_id")
    with pytest.raises(ValueError, match="missing valid string ct_id"):
        validate_ct_manifest(_resign(missing_cid_m))

    bogus_st_m = copy.deepcopy(m_full)
    bogus_st_m["cases"][0]["qa_status"] = "bogus"
    bogus_st_m["qa_status_counts"] = {"valid": 9, "excluded": 1, "bogus": 1}
    with pytest.raises(ValueError, match="invalid qa_status"):
        validate_ct_manifest(_resign(bogus_st_m))

    bogus_al_m = copy.deepcopy(m_full)
    bogus_al_m["cases"][0]["audit_level"] = "bogus"
    bogus_al_m["audit_level_counts"] = {"full_volume": 10, "bogus": 1}
    with pytest.raises(ValueError, match="invalid audit_level"):
        validate_ct_manifest(_resign(bogus_al_m))

    # 3. validate_ct_manifest rejects truncated manifest missing cases from split_manifest
    trunc_m = copy.deepcopy(m_full)
    trunc_m["cases"] = [c for c in trunc_m["cases"] if c["qa_status"] == "valid"][:1]
    trunc_m["qa_status_counts"] = {"valid": 1}
    trunc_m["audit_level_counts"] = {"full_volume": 1}
    with pytest.raises(ValueError, match="missing .* case\\(s\\) from split_manifest"):
        validate_ct_manifest(_resign(trunc_m), split_manifest=sp)

    # 4. validate_ct_split_manifest rejects non-mapping excluded, empty ct_id, empty group_id
    bad_excl_type = copy.deepcopy(sp)
    bad_excl_type["excluded"] = ["RibFrac11"]
    with pytest.raises(TypeError, match="'excluded' field must be a mapping"):
        validate_ct_split_manifest(_resign(bad_excl_type))

    empty_cid_sp = copy.deepcopy(sp)
    empty_cid_sp["partitions"] = {"train": [""], "val": ["RibFrac2"]}
    empty_cid_sp["group_map"] = {"": "g1", "RibFrac2": "g2"}
    empty_cid_sp["group_map_sha256"] = _canonical_digest(empty_cid_sp["group_map"])
    empty_cid_sp["case_to_split"] = {"": "train", "RibFrac2": "val"}
    empty_cid_sp["excluded"] = {}
    empty_cid_sp["counts"] = {
        "total_catalog": 2,
        "eligible": 2,
        "train": 1,
        "val": 1,
        "excluded": 0,
        "unique_groups": 2,
    }
    with pytest.raises(ValueError, match="non-empty strings"):
        validate_ct_split_manifest(_resign(empty_cid_sp))

    empty_grp_sp = copy.deepcopy(sp)
    first_cid = sp["partitions"]["train"][0]
    empty_grp_sp["group_map"][first_cid] = ""
    empty_grp_sp["group_map_sha256"] = _canonical_digest(empty_grp_sp["group_map"])
    with pytest.raises(ValueError, match="group_map values must be non-empty strings"):
        validate_ct_split_manifest(_resign(empty_grp_sp))

    cleared_gmap_sp = copy.deepcopy(sp)
    cleared_gmap_sp["group_map"] = {}
    cleared_gmap_sp["group_map_sha256"] = _canonical_digest({})
    with pytest.raises(ValueError, match="group_map missing split CT IDs"):
        validate_ct_split_manifest(_resign(cleared_gmap_sp))

    bad_lo_sp = copy.deepcopy(sp)
    bad_lo_sp["label_order"] = None
    with pytest.raises(ValueError, match="label_order"):
        validate_ct_split_manifest(_resign(bad_lo_sp))

    bad_vf_sp = copy.deepcopy(sp)
    bad_vf_sp["val_fraction"] = None
    with pytest.raises(TypeError, match="Invalid split val_fraction"):
        validate_ct_split_manifest(_resign(bad_vf_sp))

    bad_lo_m = copy.deepcopy(m_full)
    bad_lo_m["label_order"] = None
    with pytest.raises(ValueError, match="label_order"):
        validate_ct_manifest(_resign(bad_lo_m))

    # 5. parse_author_errata_csv rejects HTML error pages & non-CSV payloads, accepts BOM CSV
    with pytest.raises(ValueError, match="expected 'data_id' header column"):
        parse_author_errata_csv(
            "<!DOCTYPE html>\n<html><body>429 Too Many Requests</body></html>\n"
        )
    with pytest.raises(ValueError, match="expected 'data_id' header column"):
        parse_author_errata_csv('{"status": 429, "error": "invalid data_id"}\n')
    assert parse_author_errata_csv("") == {}
    bom_errata = parse_author_errata_csv(
        "\ufeffdata_id,incomplete_label,missing_cl,missing_labeling,description,\n"
        "RibFrac452.npz,,1,1,partly scanned for lung diagnosis,\n"
    )
    assert "author_missing_labeling" in bom_errata["RibFrac452"]["unqualified_reasons"]

    # 6. RibSegCTDataset rejects partition left empty after post-freeze QA exclusions
    all_val_excl = copy.deepcopy(recs)
    for r in all_val_excl:
        if r.ct_id in sp["partitions"]["val"]:
            r.qa_status = "excluded"
            r.qa_reasons = ["corrupted_ct_nifti"]
    m_all_val_excl = write_ct_manifest(tmp_path / "m_val_excl.json", all_val_excl, sp)
    ct, seg, aff = _make_synthetic_lps_pair()
    ct_dir, seg_dir = tmp_path / "ct_e", tmp_path / "seg_e"
    ct_dir.mkdir()
    seg_dir.mkdir()
    gz_ct, gz_seg = _nifti_gz_bytes(ct, aff), _nifti_gz_bytes(seg, aff)
    for i in range(1, 12):
        (ct_dir / f"RibFrac{i}-image.nii.gz").write_bytes(gz_ct)
        (seg_dir / f"RibFrac{i}-rib-seg.nii.gz").write_bytes(gz_seg)
    with pytest.raises(ValueError, match="No eligible CT cases remain in split 'val'"):
        RibSegCTDataset(
            LocalNiftiSource(ct_dir),
            LocalNiftiSource(seg_dir),
            sp,
            "val",
            ct_manifest=m_all_val_excl,
        )
