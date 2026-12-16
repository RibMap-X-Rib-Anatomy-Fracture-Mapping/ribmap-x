import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from ribmapx.preprocessing.fracture_data import audit_ct

_LPS_IN_RAS = np.diag([-1.0, -2.0, 3.0, 1.0])
_SHAPE = (4, 5, 6)
_CSV_HEADER = "public_id,label_id,label_code\n"


def _nii(
    path: Path,
    data: np.ndarray | None = None,
    affine: np.ndarray = _LPS_IN_RAS,
    *,
    form: str = "sform",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if data is None:
        data = np.zeros(_SHAPE, dtype=np.int16)
    image = nib.Nifti1Image(data, affine)
    if form in {"qform", "none"}:
        image.set_sform(None, code=0)
    if form == "qform":
        image.set_qform(affine, code=1)
    nib.save(image, path)


def _csv(root: Path, name: str, rows: str) -> None:
    (root / name).write_text(_CSV_HEADER + rows, encoding="utf-8")


def _by_id(report: dict) -> dict:
    return {case["case_id"]: case for case in report["cases"]}


def _write_manifest(path: Path, content: dict) -> str:
    canonical = json.dumps(
        content, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    path.write_text(json.dumps({**content, "sha256": digest}), encoding="utf-8")
    return digest


def test_inventory_preserves_instances_and_official_partitions(tmp_path):
    root = tmp_path
    for case in ("RibFrac501", "RibFrac422", "RibFrac421", "RibFrac1"):
        _nii(root / "images" / f"{case}-image.nii.gz")

    fractures = np.zeros(_SHAPE, dtype=np.int16)
    fractures[0, 0, 0], fractures[3, 4, 5] = 1, 7
    transform = np.array([[2, 1], [0, -1], [1, 1]], dtype=float)
    # Put the same physical grid in a different voxel order and use qform only.
    reordered = nib.orientations.apply_orientation(fractures, transform)
    affine = _LPS_IN_RAS @ nib.orientations.inv_ornt_aff(transform, _SHAPE)
    _nii(root / "labels" / "RibFrac1-label.nii.gz", reordered, affine, form="qform")
    _nii(root / "labels" / "RibFrac421-label.nii.gz")
    _nii(root / "ribseg_v2" / "seg" / "RibFrac1-rib-seg.nii.gz")
    _csv(
        root, "ribfrac-train-info-1.csv", "RibFrac1,0,0\nRibFrac1,7,-1\nRibFrac1,1,2\n"
    )
    _csv(root, "ribfrac-val-info.csv", "RibFrac421,0,0\n")

    report = audit_ct(root)
    cases = _by_id(report)
    assert report == json.loads(json.dumps(report, allow_nan=False))
    assert report == audit_ct(root)
    assert report["split"]["partitions"] == {
        "train": ["RibFrac1"],
        "val": ["RibFrac421"],
        "test": ["RibFrac501"],
    }
    assert cases["RibFrac1"]["instances"] == [
        {"label_id": 1, "label_code": 2},
        {"label_id": 7, "label_code": -1},
    ]
    assert cases["RibFrac1"]["geometry"]["label"]["shape_lps"] == list(_SHAPE)
    assert (
        cases["RibFrac1"]["geometry"]["label"]["affine_lps_mm"]
        == (cases["RibFrac1"]["geometry"]["image"]["affine_lps_mm"])
    )
    assert cases["RibFrac1"]["ribseg_qa_status"] == "valid"
    assert cases["RibFrac421"]["annotation_status"] == "negative"
    assert cases["RibFrac422"]["annotation_status"] == "unlabeled"
    assert cases["RibFrac501"]["annotation_status"] == "unlabeled"
    assert report["qa_exclusions"] == [
        {
            "case_id": "RibFrac422",
            "reasons": ["missing_csv_background", "missing_label"],
            "ribseg_reasons": [],
        }
    ]


def test_audits_mask_csv_disagreement_and_rejects_hidden_test_labels(tmp_path):
    mask = np.zeros(_SHAPE, dtype=np.int16)
    mask[0, 0, 0] = 2
    for case in ("RibFrac1", "RibFrac2", "RibFrac3", "RibFrac501"):
        _nii(tmp_path / f"{case}-image.nii.gz")
        _nii(tmp_path / f"{case}-label.nii.gz", mask)
    _csv(
        tmp_path,
        "ribfrac-train-info-1.csv",
        "RibFrac1,0,0\nRibFrac1,2,1\n"
        "RibFrac2,0,0\nRibFrac2,1,1\nRibFrac2,1,2\n"
        "RibFrac3,0,0\nRibFrac3,2,-1\n",
    )

    report = audit_ct(tmp_path)
    cases = _by_id(report)
    assert report["split"]["partitions"] == {
        "train": ["RibFrac1", "RibFrac3"],
        "val": [],
        "test": [],
    }
    assert cases["RibFrac2"]["qa_reasons"] == [
        "duplicate_csv_instance",
        "mask_csv_instance_mismatch",
    ]
    assert cases["RibFrac2"]["mask_only_label_ids"] == [2]
    assert cases["RibFrac2"]["csv_only_label_ids"] == [1]
    assert cases["RibFrac2"]["annotation_status"] == "invalid"
    assert cases["RibFrac501"]["qa_reasons"] == ["unexpected_test_annotation"]
    assert "label" not in cases["RibFrac501"]["geometry"]


@pytest.mark.parametrize(
    ("defect", "reason"),
    [
        ("shape", "label_grid_mismatch"),
        ("spacing", "label_grid_mismatch"),
        ("origin", "label_grid_mismatch"),
        ("form", "invalid_label_nifti"),
        ("fractional", "invalid_label_nifti"),
    ],
)
def test_invalid_geometry_or_label_values_are_excluded(tmp_path, defect, reason):
    _nii(tmp_path / "RibFrac1-image.nii.gz")
    data = np.zeros(_SHAPE if defect != "shape" else (4, 5, 7), dtype=np.float32)
    affine = _LPS_IN_RAS.copy()
    if defect == "spacing":
        affine[0, 0] *= 2
    if defect == "origin":
        affine[0, 3] = 1
    if defect == "fractional":
        data[0, 0, 0] = 1.5
    _nii(
        tmp_path / "RibFrac1-label.nii.gz",
        data,
        affine,
        form="none" if defect == "form" else "sform",
    )
    _csv(tmp_path, "ribfrac-train-info-1.csv", "RibFrac1,0,0\n")
    report = audit_ct(tmp_path)
    assert report["split"]["partitions"]["train"] == []
    assert report["cases"][0]["qa_reasons"] == [reason]


def test_label_anatomy_alignment_without_ct_never_qualifies_for_training(tmp_path):
    pos_mask = np.zeros(_SHAPE, dtype=np.int16)
    pos_mask[0, 0, 0] = 1
    _nii(tmp_path / "RibFrac1-label.nii.gz", pos_mask, form="qform")
    _nii(tmp_path / "RibFrac1-rib-seg.nii.gz")
    _nii(tmp_path / "RibFrac421-label.nii.gz", form="qform")
    _nii(tmp_path / "RibFrac421-rib-seg.nii.gz")
    _csv(tmp_path, "ribfrac-train-info-1.csv", "RibFrac1,0,0\nRibFrac1,1,2\n")
    _csv(tmp_path, "ribfrac-val-info.csv", "RibFrac421,0,0\n")
    report = audit_ct(tmp_path)
    cases = _by_id(report)
    assert cases["RibFrac1"]["label_rib_grid_match"] is True
    assert cases["RibFrac1"]["qa_reasons"] == ["missing_image"]
    assert cases["RibFrac1"]["annotation_status"] == "positive"
    assert cases["RibFrac421"]["label_rib_grid_match"] is True
    assert cases["RibFrac421"]["qa_reasons"] == ["missing_image"]
    assert cases["RibFrac421"]["annotation_status"] == "negative"
    assert report["split"]["partitions"]["train"] == []
    assert report["split"]["partitions"]["val"] == []


def test_optional_anatomy_grid_mismatch_does_not_invalidate_fracture_ct(tmp_path):
    _nii(tmp_path / "RibFrac421-image.nii.gz")
    _nii(tmp_path / "RibFrac421-label.nii.gz")
    _nii(tmp_path / "RibFrac421-rib-seg.nii.gz", affine=np.eye(4))
    _csv(tmp_path, "ribfrac-val-info.csv", "RibFrac421,0,0\n")

    report = audit_ct(tmp_path)
    case = report["cases"][0]
    assert case["ribseg_qa_status"] == "excluded"
    assert case["ribseg_qa_reasons"] == ["rib-seg_grid_mismatch"]
    assert report["split"]["partitions"]["val"] == ["RibFrac421"]


def test_frozen_s1_dictionary_exclusions_and_drr_split_stay_separate(
    tmp_path, monkeypatch
):
    root = tmp_path
    _nii(root / "RibFrac421-image.nii.gz")
    _nii(root / "RibFrac421-label.nii.gz")
    _nii(root / "RibFrac421-rib-seg.nii.gz")
    _nii(root / "RibFrac446-image.nii.gz")
    _nii(root / "RibFrac446-label.nii.gz")
    _nii(root / "RibFrac446-rib-seg.nii.gz")
    _csv(root, "ribfrac-val-info.csv", "RibFrac421,0,0\nRibFrac446,0,0\n")
    s1_sha = _write_manifest(
        root / "ribseg_ct_v1.json",
        {
            "case_to_split": {"RibFrac421": "train"},
            "partitions": {"train": ["RibFrac421"], "val": []},
            "excluded": {"RibFrac446": ["author_missing_majority_ribs"]},
        },
    )
    with pytest.raises(ValueError, match="Unrecognized frozen"):
        audit_ct(root)
    monkeypatch.setattr(
        "ribmapx.drr.dataset._LOCKED_V1_EQUIVALENT_SPLIT_SHAS", {s1_sha}
    )
    view = {
        "ct_id": "RibFrac421",
        "internal_id": "RIBSEG-0421",
        "sample_id": "RIBSEG-0421_pa_00",
        "view_id": "pa_00",
        "split": "train",
        "qa_status": "excluded",
    }
    drr = root / "drr_manifest.json"
    body = {"ct_split_sha256": s1_sha, "samples": [view]}
    _write_manifest(drr, body)
    report = audit_ct(root)
    cases = _by_id(report)
    assert report["split"]["partitions"]["val"] == ["RibFrac421", "RibFrac446"]
    assert cases["RibFrac421"]["s1_split"] == "train"
    assert cases["RibFrac421"]["ribseg_qa_status"] == "valid"
    assert cases["RibFrac446"]["s1_split"] == "excluded"
    assert cases["RibFrac446"]["ribseg_qa_status"] == "excluded"
    assert cases["RibFrac446"]["ribseg_qa_reasons"] == ["s1_ribseg_excluded"]
    assert cases["RibFrac421"]["drr_views"][0]["qa_status"] == "excluded"

    _write_manifest(drr, {**body, "samples": [{**view, "split": "val"}]})
    with pytest.raises(ValueError, match="Inconsistent or duplicate DRR record"):
        audit_ct(root)

    _write_manifest(drr, {**body, "samples": [view, view]})
    with pytest.raises(ValueError, match="Inconsistent or duplicate DRR record"):
        audit_ct(root)

    _write_manifest(drr, {**body, "ct_split_sha256": "wrong"})
    with pytest.raises(ValueError, match="requires its matching frozen S1 split"):
        audit_ct(root)

    drr.write_text(json.dumps({**body, "sha256": "wrong"}), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical SHA-256 mismatch"):
        audit_ct(root)


def test_compressed_mask_proxy_is_loaded_once(tmp_path, monkeypatch):
    data = np.zeros((4, 5, 40), dtype=np.int16)
    data[0, 0, 1] = 1
    data[0, 0, 39] = 2
    _nii(tmp_path / "RibFrac1-image.nii.gz", data)
    _nii(tmp_path / "RibFrac1-label.nii.gz", data)
    _csv(
        tmp_path,
        "ribfrac-train-info-1.csv",
        "RibFrac1,0,0\nRibFrac1,1,-1\nRibFrac1,2,1\n",
    )

    loads = []
    original = nib.arrayproxy.ArrayProxy.__array__

    def counted_load(proxy, *args, **kwargs):
        loads.append(proxy.file_like)
        return original(proxy, *args, **kwargs)

    monkeypatch.setattr(nib.arrayproxy.ArrayProxy, "__array__", counted_load)
    report = audit_ct(tmp_path)
    assert report["cases"][0]["instances"] == [
        {"label_id": 1, "label_code": -1},
        {"label_id": 2, "label_code": 1},
    ]
    assert len(loads) == 1
