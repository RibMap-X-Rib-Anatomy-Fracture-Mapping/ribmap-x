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


def test_fetch_ct_headers_extracts_352_byte_header_offline(tmp_path: Path):
    import gzip
    import io
    import zipfile

    import nibabel as nib
    import numpy as np

    from scripts.frac01 import fetch_ct_headers as fh

    img = nib.Nifti1Image(
        np.zeros((4, 5, 6), dtype=np.int16), np.diag([-1.0, -1.0, 1.0, 1.0])
    )
    expected_header = img.to_bytes()[:352]
    gz_bytes = gzip.compress(img.to_bytes())

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ribfrac-val/RibFrac421-image.nii.gz", gz_bytes)
        zf.writestr("ribfrac-val/readme.txt", b"ignore")
    archive_bytes = buf.getvalue()

    def fake_fetcher(_url: str, byte_range: str) -> tuple[bytes, int]:
        if byte_range.startswith("-"):
            length = int(byte_range[1:])
            start = max(0, len(archive_bytes) - length)
            return archive_bytes[start:], start
        start_s, end_s = byte_range.split("-", 1)
        start, end = int(start_s), min(int(end_s), len(archive_bytes) - 1)
        return archive_bytes[start : end + 1], start

    members = fh.list_remote_image_members(
        "https://example.invalid/val.zip", fetcher=fake_fetcher, tail_bytes=4096
    )
    assert [m.filename for m in members] == ["ribfrac-val/RibFrac421-image.nii.gz"]
    out = fh.fetch_member_header(
        "https://example.invalid/val.zip",
        members[0],
        tmp_path / "headers",
        fetcher=fake_fetcher,
    )
    assert out.name == "RibFrac421-image.nii.gz.header"
    assert out.read_bytes() == expected_header
    assert fh.parse_content_range("bytes 0-351/1000") == (0, 351, 1000)
    with pytest.raises(ValueError, match="Invalid Content-Range"):
        fh.parse_content_range("invalid")


def test_reconcile_flags_runner_up_for_ambiguous_possible_overlap(tmp_path: Path):
    archive = tmp_path / "k384.zip"
    train_ids = [f"tr{i:05d}" for i in range(15_000)]
    test_ids = [f"te{i:05d}" for i in range(3_000)]
    with ZipFile(archive, "w") as zf:
        for idx, img_id in enumerate(train_ids + test_ids):
            zf.writestr(f"{img_id}.png", f"unique_{idx}".encode())
    resized = tmp_path / "train_384.csv"
    resized.write_text(
        "image_id,class_name,x_min,y_min,x_max,y_max\n"
        + "\n".join(f"{img_id},No finding,,,," for img_id in train_ids)
        + "\n",
        encoding="utf-8",
    )
    csv_audit = {
        "train_audit": {
            "negative_stratification": {
                "ids": {
                    "positive_rib_fracture": train_ids[:10],
                    "consensus_no_finding": train_ids[10:],
                    "hard_negative_other_findings": [],
                    "ambiguous_reader_disagreement": [],
                    "unverified_or_empty_labels": [],
                    "unannotated_images": [],
                }
            }
        },
        "test_audit": {
            "negative_stratification": {"ids": {"consensus_no_finding": test_ids}}
        },
        "invalid_box_quarantine": {"train": {"quarantined_image_ids": []}},
        "provenance": {"inputs": {"annotations_train": {"row_count": 15_000}}},
        "s0_overlap_audit": {"all_overlap_cxr_ids": []},
    }
    ranked = [
        {
            "s0_image_id": "s0_ambig",
            "review_priority": "possible_overlap_review",
            "best_minus_runner_up": 0.005,
            "ranked_matches": [
                {"kaggle_image_id": "tr00020", "score": 0.83},
                {"kaggle_image_id": "tr00021", "score": 0.825},
            ],
        }
    ] + [
        {
            "s0_image_id": f"s0_weak_{i}",
            "review_priority": "weak_ranked_candidate",
            "best_minus_runner_up": 0.05,
            "ranked_matches": [{"kaggle_image_id": "tr00050", "score": 0.70}],
        }
        for i in range(244)
    ]
    overlap = {
        "coverage": {"full_csv_coverage": True, "dimensions": {"384x384": 18000}},
        "calibration": {"runner_up_margin": 0.02},
        "s0_ranked_candidates": ranked,
    }
    res = reconcile(csv_audit, overlap, archive, resized)
    assert res["s0_review_train"] == ["tr00020", "tr00021"]


def test_reader_review_cli_creates_parent_and_writes_lf(tmp_path: Path):
    import json

    from scripts.frac01 import reader_review as rr

    ann_dir = tmp_path / "ann"
    ann_dir.mkdir()
    (ann_dir / "annotations_train.csv").write_text(
        "image_id,rad_id,class_name,x_min,y_min,x_max,y_max\n"
        "img1,R1,Rib fracture,10,10,50,50\n"
        "img1,R2,Rib fracture,12,12,52,52\n",
        encoding="utf-8",
    )
    (ann_dir / "image_labels_train.csv").write_text(
        "image_id,rad_id,Rib fracture,No finding\nimg1,R1,1,0\nimg1,R2,1,0\n",
        encoding="utf-8",
    )
    out = tmp_path / "nested" / "dir" / "reader_review.json"
    assert rr.main(["--annotations-dir", str(ann_dir), "--output", str(out)]) == 0
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    parsed = json.loads(raw.decode("utf-8"))
    assert len(parsed) == 1
    assert parsed[0]["image_id"] == "img1"
    assert parsed[0]["positive_readers"] == 2
    assert parsed[0]["0.5"][0]["readers"] == 2


def test_validate_bundle_happy_path_and_rejections(monkeypatch):
    import copy
    import hashlib
    import json

    from scripts.frac01 import validate_bundle as vb

    parts = {
        "train": ["tr_pos_clean", "tr_pos_rev", "tr_neg"],
        "val": ["va_pos_sr", "va_neg"],
        "test": ["te_neg"],
    }
    digest = hashlib.sha256(
        json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setattr(vb, "V1", digest)

    official_ids = [f"off_{i:04d}" for i in range(3000)]

    def _make_neg(image_id: str, source_split: str = "train") -> dict:
        return {
            "image_id": image_id,
            "source_split": source_split,
            "malformed_rows": [],
            "label_group": "consensus_no_finding",
            "fracture_boxes_384": [],
            "iou_components": [],
            "test_consensus_boxes_384": [],
            "reader_votes": {"rib_fracture_readers": 0},
            "review_flags": {
                "transitive_component": False,
                "repeated_reader_in_component": False,
                "no_finding_disagreement": False,
                "malformed_excluded": False,
            },
        }

    images = {oid: _make_neg(oid, "test") for oid in official_ids}
    # Put 17 consensus boxes on the first official test image
    images[official_ids[0]]["test_consensus_boxes_384"] = [
        {
            "row_index": i,
            "rad_id": None,
            "x_min": 1,
            "y_min": 1,
            "x_max": 10,
            "y_max": 10,
        }
        for i in range(17)
    ]
    images[official_ids[0]]["label_group"] = "test_positive_consensus"
    # Pad total images to 18000 with extra excluded train records
    for idx in range(18000 - 3000 - 6):
        iid = f"excl_{idx:05d}"
        images[iid] = _make_neg(iid, "train")
    for neg_id in ("tr_neg", "va_neg", "te_neg"):
        images[neg_id] = _make_neg(neg_id, "train")

    images["tr_pos_clean"] = {
        **_make_neg("tr_pos_clean", "train"),
        "label_group": "positive_consensus",
        "fracture_boxes_384": [{"row_index": 1}, {"row_index": 2}],
        "iou_components": [
            {
                "component_id": "tr_pos_clean__comp_001",
                "support_type": "consensus",
                "is_protocol_supported": True,
                "distinct_reader_count": 2,
                "is_transitive": False,
                "has_repeated_reader": False,
            }
        ],
        "reader_votes": {"rib_fracture_readers": 2},
    }
    images["tr_pos_rev"] = {
        **_make_neg("tr_pos_rev", "train"),
        "label_group": "positive_needs_review",
        "fracture_boxes_384": [{"row_index": 3}, {"row_index": 4}],
        "iou_components": [
            {
                "component_id": "tr_pos_rev__comp_001",
                "support_type": "needs_review",
                "is_protocol_supported": False,
                "distinct_reader_count": 2,
                "is_transitive": True,
                "has_repeated_reader": False,
            }
        ],
        "reader_votes": {"rib_fracture_readers": 2},
        "review_flags": {
            "transitive_component": True,
            "repeated_reader_in_component": False,
            "no_finding_disagreement": False,
            "malformed_excluded": False,
        },
    }
    images["va_pos_sr"] = {
        **_make_neg("va_pos_sr", "train"),
        "label_group": "positive_single_reader_only",
        "fracture_boxes_384": [{"row_index": 5}],
        "iou_components": [
            {
                "component_id": "va_pos_sr__comp_001",
                "support_type": "single_reader",
                "is_protocol_supported": False,
                "distinct_reader_count": 1,
                "is_transitive": False,
                "has_repeated_reader": False,
            }
        ],
        "reader_votes": {"rib_fracture_readers": 1},
    }

    split = {
        "training_status": "BLOCKED",
        "partitions": parts,
        "partitions_sha256": digest,
        "positive_counts": {"train": 2, "val": 1, "test": 0},
        "positive_reader_counts": {
            "train": {"2": 2},
            "val": {"1": 1},
            "test": {},
        },
        "official_test": {"image_ids": official_ids},
    }
    labels = {
        "provenance": {"policy": {"iou_threshold": 0.5}},
        "images": images,
    }
    ct_cases = {}
    for i in range(1, 501):
        s1_split = "excluded" if i > 490 else ("train" if i <= 395 else "val")
        valid_pa = i <= 489
        ct_cases[f"RibFrac{i}"] = {
            "instances": 4422 if i == 1 else 0,
            "valid_pa": valid_pa,
            "s1_split": s1_split,
        }
    ct = {"training_status": "BLOCKED", "cases": ct_cases}

    out = vb.validate(split, labels, ct)
    assert out["training_status"] == "BLOCKED"
    assert out["partitions_sha256"] == digest
    assert out["partitions"]["train"]["supported_components"] == 1
    assert out["partitions"]["train"]["images_with_supported_component"] == 1
    assert len(out["review_queue"]) == 2

    # Reject: wrong partitions_sha256
    bad = copy.deepcopy(split)
    bad["partitions_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Unexpected partition digest"):
        vb.validate(bad, labels, ct)

    # Reject: training_status != BLOCKED
    bad = copy.deepcopy(split)
    bad["training_status"] = "READY"
    with pytest.raises(ValueError, match="Training not authorized"):
        vb.validate(bad, labels, ct)

    # Reject: internal / official test leakage
    bad = copy.deepcopy(split)
    bad["partitions"]["test"] = [official_ids[0]]
    leak_digest = hashlib.sha256(
        json.dumps(bad["partitions"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setattr(vb, "V1", leak_digest)
    bad["partitions_sha256"] = leak_digest
    with pytest.raises(ValueError, match="Partition leakage"):
        vb.validate(bad, labels, ct)
    monkeypatch.setattr(vb, "V1", digest)

    # Reject: reader strata mismatch
    bad = copy.deepcopy(split)
    bad["positive_reader_counts"]["val"] = {"1": 2}
    with pytest.raises(ValueError, match="Reader support mismatch"):
        vb.validate(bad, labels, ct)

    # Reject: inconsistent consensus policy in labels.json
    bad_lbl = copy.deepcopy(labels)
    bad_lbl["images"]["tr_pos_rev"]["iou_components"][0]["support_type"] = "consensus"
    with pytest.raises(ValueError, match="Component support policy mismatch"):
        vb.validate(split, bad_lbl, ct)

    # Reject: wrong CT totals
    bad_ct = copy.deepcopy(ct)
    bad_ct["cases"]["RibFrac1"]["instances"] = 4421
    with pytest.raises(ValueError, match="CT summary mismatch"):
        vb.validate(split, labels, bad_ct)

    # Reject: S1-excluded CT marked valid_pa=True
    bad_ct2 = copy.deepcopy(ct)
    bad_ct2["cases"]["RibFrac489"]["valid_pa"] = False
    bad_ct2["cases"]["RibFrac500"]["valid_pa"] = True
    with pytest.raises(ValueError, match="CT S1 split metadata mismatch"):
        vb.validate(split, labels, bad_ct2)
