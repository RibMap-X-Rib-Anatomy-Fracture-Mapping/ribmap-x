"""Interface regressions for the FRAC-01 v1 CT inventory (no clinical data)."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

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
    ],
)
def test_selected_audit_case(tmp_path, fault):
    drr = tmp_path / "s1.json"
    drr.write_text(json.dumps({"sha256": "drraudit"}))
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
        assert row["fracture_sha256"] == hashlib.sha256(b"label").hexdigest()
        assert result["verification_ref"].endswith(
            hashlib.sha256(p.read_bytes()).hexdigest()
        )
