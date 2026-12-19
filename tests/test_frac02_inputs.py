"""Interface regressions for the FRAC-01 v1 CT inventory (no clinical data)."""

import gzip
import hashlib
import json
import runpy
import zipfile
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from ribmapx.drr.fracture_inputs import load_case
from ribmapx.drr.ribseg_data import reorient_to_lps

prepare = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/prepare_frac02_inputs.py")
)["prepare"]


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "header_only",
        "bad_pa",
        "no_rib_match",
        "test",
        "wrong_manifest",
        "missing_case",
        "negative_with_instances",
        "empty_positive",
        "duplicate_id",
        "background_type",
        "wrong_ct_hash",
    ],
)
def test_selected_audit_case(tmp_path, fault):
    drr = tmp_path / "s1.json"
    pa = {
        "ct_id": "RibFrac421",
        "split": "train",
        "view_id": "pa_00",
        "qa_status": "valid",
        "ct_sha256": hashlib.sha256(b"image").hexdigest(),
        "seg_sha256": hashlib.sha256(b"rib-seg").hexdigest(),
    }
    if fault == "wrong_ct_hash":
        pa["ct_sha256"] = "0" * 64
    drr.write_text(json.dumps({"sha256": "drraudit", "samples": [pa]}))
    root = tmp_path / "raw"
    root.mkdir()
    paths = {role: f"{role}.nii" for role in ("image", "label", "rib-seg")}
    for role, name in paths.items():
        (root / name).write_bytes(role.encode())
    case = {
        "case_id": "RibFrac421",
        "official_split": "val",
        "s1_split": "train",
        "qa_status": "valid",
        "qa_reasons": [],
        "ribseg_qa_reasons": [],
        "ribseg_qa_status": "valid",
        "label_rib_grid_match": True,
        "annotation_status": "positive",
        "mask_only_label_ids": [],
        "csv_only_label_ids": [],
        "paths": paths,
        "instances": [{"label_id": 7, "label_code": -1}],
        "drr_views": [{"qa_status": "valid", "view_id": "pa_00"}],
    }
    audit = {
        "version": 1,
        "source_sha256": {"drr_manifest_sha256": "drraudit"},
        "split": {"policy": "ribfrac_official", "partitions": {"val": ["RibFrac421"]}},
        "cases": [case],
    }
    if fault == "header_only":
        case.update(qa_status="excluded", qa_reasons=["missing_image"])
    elif fault == "bad_pa":
        case["drr_views"][0]["qa_status"] = "excluded"
    elif fault == "no_rib_match":
        case["label_rib_grid_match"] = False
    elif fault == "test":
        case["official_split"] = "test"
    elif fault == "wrong_manifest":
        audit["source_sha256"]["drr_manifest_sha256"] = "other"
    elif fault == "missing_case":
        audit["cases"] = []
    elif fault == "negative_with_instances":
        case["annotation_status"] = "negative"
    elif fault == "empty_positive":
        case["instances"] = []
    elif fault == "duplicate_id":
        case["instances"] *= 2
    elif fault == "background_type":
        case["instances"][0]["label_code"] = 0
    p = tmp_path / "ct_manifest.json"
    p.write_text(json.dumps(audit))
    args = (p, root, drr, ["RibFrac421"], "technical QA")
    if fault:
        with pytest.raises(ValueError):
            prepare(*args)
    else:
        result = prepare(*args)
        (row,) = result["cases"]
        assert row["split"] == "train" and row["official_split"] == "val"
        assert row["instance_ids"] == [7]
        assert row["instance_label_codes"] == {"7": -1}
        assert row["annotation_status"] == "positive"
        assert row["fracture_sha256"] == hashlib.sha256(b"label").hexdigest()
        assert result["verification_ref"] == (
            f"{p.name}#sha256={hashlib.sha256(p.read_bytes()).hexdigest()}"
        )
        assert result["verified_by"] == "technical QA"


def _archived_case(tmp_path, *, tilt=2.0, defect=None, negative=False):
    cid = "RibFrac421"
    radians = np.radians(tilt)
    cos, sin = np.cos(radians), np.sin(radians)
    affine = np.array(
        [[cos, -sin, 0, 10], [sin, cos, 0, -20], [0, 0, 1, 31], [0, 0, 0, 1]]
    ) @ np.diag([0.7, 1.3, 2.0, 1])
    if defect == "shear":
        affine[0, 1] += 0.01
    shape = (4, 9, 7)
    ribs = np.zeros(shape, dtype=np.uint8)
    ribs[0:2, 2:5, 1:5] = 19
    ids = np.zeros_like(ribs)
    if not negative:
        ids[0, 2, 2:4] = 87
    arrays = {"image": ribs.astype(np.int16) * 60, "rib-seg": ribs, "label": ids}
    members = {}
    hashes = {}
    archive = tmp_path / "ribfrac.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for role, arr in arrays.items():
            a = affine.copy()
            if defect == "far_edge" and role == "label":
                # Small enough to pass an element-wise 1e-3 check, not at the far edge.
                a[:3, 1] *= 1.0005
            img = nib.Nifti1Image(arr, a)
            if role == "label":
                # A non-trivial storage permutation still describes the same world grid.
                img = img.as_reoriented(np.array([[1, -1], [2, 1], [0, 1]]))
                if defect == "forms":
                    qform = img.affine.copy()
                    qform[2, 3] += 1
                    img.set_qform(qform, code=1)
            name = f"{cid}-{role}.nii"
            data = img.to_bytes()
            if role != "rib-seg":
                name += ".gz"
                data = gzip.compress(data, mtime=1)
            members[role] = "audited/" + name
            hashes[role] = hashlib.sha256(data).hexdigest()
            stored = members[role]
            if defect == "noncanonical":
                stored = "./" + stored.replace("/", "\\")
            elif defect == "alias" and role == "label":
                z.writestr("./" + stored, data)
            elif defect == "unsafe_member" and role == "label":
                stored = "../" + stored
            z.writestr(stored, data)
            z.writestr("other/" + name, b"wrong same-basename member")

    path = tmp_path / "pa.png"
    Image.fromarray(np.zeros((6, 8), dtype=np.uint16)).save(path)
    record = {
        "ct_id": cid,
        "split": "train",
        "qa_status": "valid",
        "view_id": "pa_00",
        "ct_sha256": hashes["image"],
        "seg_sha256": hashes["rib-seg"],
        "image_relpath": path.name,
        "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "shape_hw": [6, 8],
    }
    case = {
        "case_id": cid,
        "official_split": "val",
        "s1_split": "train",
        "qa_status": "valid",
        "ribseg_qa_status": "valid",
        "qa_reasons": [],
        "ribseg_qa_reasons": [],
        "label_rib_grid_match": True,
        "mask_only_label_ids": [],
        "csv_only_label_ids": [],
        "annotation_status": "negative" if negative else "positive",
        "instances": [] if negative else [{"label_id": 87, "label_code": 3}],
        "paths": members,
        "drr_views": [record],
    }
    inventory = {
        "version": 1,
        "source_sha256": {"drr_manifest_sha256": "fixture"},
        "split": {
            "policy": "ribfrac_official",
            "partitions": {"train": ["RibFrac1"], "val": [cid], "test": ["RibFrac501"]},
        },
        # None of the other rows' payloads are staged; never open them.
        "cases": [
            dict(case, case_id="RibFrac501", official_split="test"),
            dict(case, case_id="RibFrac1", official_split="train"),
            dict(case, case_id="RibFrac422", qa_status="excluded"),
            case,
        ],
    }
    audit = tmp_path / "inventory.json"
    audit.write_text(json.dumps(inventory))
    s1 = tmp_path / "s1.json"
    s1.write_text(json.dumps({"sha256": "fixture", "samples": [record]}))
    return archive, audit, s1, record, arrays, affine


def _load(row, record, tmp_path):
    camera = SimpleNamespace(output_height=6, output_width=8)
    return load_case(row, record, camera, tmp_path, tmp_path)


def test_zip_canonical_names_survive_projection_load(tmp_path):
    archive, audit, s1, rec, arrays, affine = _archived_case(
        tmp_path, defect="noncanonical"
    )
    (row,) = prepare(audit, archive, s1, ["RibFrac421"], "QA")["cases"]
    assert row["fracture_member"] == "audited/RibFrac421-label.nii.gz"
    ids, _, _, _ = _load(row, rec, tmp_path)
    expected, _, _, _ = reorient_to_lps(arrays["label"], affine)
    np.testing.assert_array_equal(ids, expected)


@pytest.mark.parametrize(
    ("defect", "error"), [("alias", "ambiguous"), ("unsafe_member", "Unsafe")]
)
def test_zip_rejects_ambiguous_or_unsafe_member_names(tmp_path, defect, error):
    archive, audit, s1, _, _, _ = _archived_case(tmp_path, defect=defect)
    with pytest.raises(ValueError, match=error):
        prepare(audit, archive, s1, ["RibFrac421"], "QA")


@pytest.mark.parametrize("negative", [False, True])
def test_zipped_batch_preserves_s1_voxel_geometry(tmp_path, negative):
    archive, audit, s1, rec, arrays, affine = _archived_case(
        tmp_path, negative=negative
    )
    root, additional = (tmp_path, [archive]) if negative else (archive, [])
    result = prepare(
        audit,
        root,
        s1,
        None,
        "technical QA",
        all_eligible=True,
        official_split="val",
        source_zips=additional,
    )
    (row,) = result["cases"]
    assert row["ct_id"] == "RibFrac421"
    assert row["annotation_status"] == ("negative" if negative else "positive")
    assert row["instance_label_codes"] == ({} if negative else {"87": 3})
    assert row["fracture_member"] == "audited/RibFrac421-label.nii.gz"
    out_ids, out_ribs, spacing, png = _load(row, rec, tmp_path)
    s1_ids, s1_affine, _, _ = reorient_to_lps(arrays["label"], affine)
    s1_ribs, _, _, _ = reorient_to_lps(arrays["rib-seg"], affine)
    np.testing.assert_array_equal(out_ids, s1_ids)
    np.testing.assert_array_equal(out_ribs, s1_ribs)
    np.testing.assert_allclose(spacing, np.linalg.norm(s1_affine[:3, :3], axis=0))
    assert png == tmp_path / "pa.png"


@pytest.mark.parametrize(
    ("ids", "all_eligible", "split"),
    [
        (["RibFrac421"], True, "val"),
        (None, False, "all"),
        (["RibFrac421", "RibFrac421"], False, "val"),
        (["RibFrac421"], False, "train"),
        (["RibFrac501"], False, "all"),
        (["RibFrac422"], False, "val"),
    ],
)
def test_explicit_selection_never_silently_drops_requests(
    tmp_path, ids, all_eligible, split
):
    archive, audit, s1, _, _, _ = _archived_case(tmp_path)
    with pytest.raises(ValueError, match="distinct cases|not eligible"):
        prepare(
            audit,
            archive,
            s1,
            ids,
            "technical QA",
            all_eligible=all_eligible,
            official_split=split,
        )


@pytest.mark.parametrize(
    ("fault", "match"),
    [
        ("forms", "Conflicting qform and sform"),
        ("shear", "Sheared"),
        ("oblique", "obliquity"),
        ("far_edge", "differs from the S1 CT grid"),
        ("hash", "SHA-256 mismatch"),
        ("status", "annotation_status"),
        ("label_code", "instance_label_codes"),
        ("replaced_member", "SHA-256 mismatch"),
    ],
)
def test_load_refuses_invalid_geometry_or_source(tmp_path, fault, match):
    archive, audit, s1, rec, _, _ = _archived_case(
        tmp_path, tilt=6 if fault == "oblique" else 2, defect=fault
    )
    (row,) = prepare(audit, archive, s1, ["RibFrac421"], "technical QA")["cases"]
    if fault == "hash":
        row["fracture_sha256"] = "0" * 64
    elif fault == "status":
        row["annotation_status"] = "negative"
    elif fault == "label_code":
        row["instance_label_codes"] = {"3": 3}
    elif fault == "replaced_member":
        row["fracture_member"] = row["fracture_member"].replace("audited", "other")
    with pytest.raises(ValueError, match=match):
        _load(row, rec, tmp_path)


@pytest.mark.parametrize("fault", ["ambiguous", "unsafe", "absent", "too_large"])
def test_zip_paths_must_be_exact_unique_safe_and_bounded(tmp_path, monkeypatch, fault):
    archive, audit, s1, _, _, _ = _archived_case(tmp_path)
    doc = json.loads(audit.read_text())
    paths = doc["cases"][-1]["paths"]
    if fault == "ambiguous":
        extracted = tmp_path / paths["label"]
        extracted.parent.mkdir()
        extracted.write_bytes(b"another staged version")
    elif fault == "unsafe":
        paths["label"] = "../escape.nii.gz"
    elif fault == "absent":
        paths["label"] = "different/" + Path(paths["label"]).name
    else:
        monkeypatch.setattr(
            "ribmapx.drr.fracture_inputs.MAX_COMPRESSED_NIFTI_BYTES", 12
        )
    audit.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="ambiguous|Unsafe|Missing|byte limit"):
        prepare(
            audit, tmp_path, s1, ["RibFrac421"], "technical QA", source_zips=[archive]
        )
