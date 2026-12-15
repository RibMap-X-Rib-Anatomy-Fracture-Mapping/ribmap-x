"""Offline checks for the post-audit split."""

import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.frac01.reconcile import find_duplicates, invalid_boxes, reconcile


def test_partial_coverage_cannot_generate_split():
    with pytest.raises(ValueError, match="Pilot"):
        reconcile({}, {"coverage": {"full_csv_coverage": False}}, None, None)


def test_duplicates_in_train_and_across_splits(tmp_path):
    path = tmp_path / "sample.zip"
    with ZipFile(path, "w") as z:
        for key, data in {
            "a": b"first",
            "b": b"first",
            "c": b"other",
            "d": b"other",
            "e": b"clean",
        }.items():
            z.writestr(f"nested/{key}.png", data)
    groups = find_duplicates(path, set("abce"), {"d"})
    assert sorted(groups.values()) == [["a", "b"], ["c", "d"]]
    with pytest.raises(ValueError, match="Incomplete"):
        find_duplicates(path, set("abcef"), {"d"})


def test_resized_boxes_reject_collapsed_and_outside(tmp_path):
    path = tmp_path / "train.csv"
    path.write_text(
        "image_id,class_name,x_min,y_min,x_max,y_max\n"
        "a,Other lesion,383,30,383,31\n"
        "b,Rib fracture,200,30,220,31\n"
        "c,No finding,,,,\n"
        "d,Other lesion,145,20,400,30\n",
        encoding="utf-8",
    )
    assert invalid_boxes(path) == {"a", "d"}


def test_resized_coverage_rejects_truncated_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("image_id,class_name,x_min,y_min,x_max,y_max\n", encoding="utf-8")
    with pytest.raises(ValueError, match="coverage"):
        invalid_boxes(path, {"a"}, 1)


def test_ct_range_header_matches_grid_without_claiming_voxel_qa():
    import nibabel as nib
    import numpy as np

    from scripts.frac01.verify_ct_headers import check_header

    img = nib.Nifti1Image(
        np.zeros((4, 5, 6), dtype=np.int16), np.diag([-1.0, -1.0, 1.0, 1.0])
    )
    raw = img.to_bytes()[:352]
    ref = {"shape_lps": [4, 5, 6], "affine_lps_mm": np.eye(4).tolist()}
    both = {"label": ref, "rib-seg": ref}
    assert check_header(raw, both)["max_affine_delta_mm"]["label"] == 0
    ref["affine_lps_mm"][0][3] = 4
    with pytest.raises(ValueError, match="affine"):
        check_header(raw, both)
    with pytest.raises(ValueError, match="352"):
        check_header(raw[:348], both)
