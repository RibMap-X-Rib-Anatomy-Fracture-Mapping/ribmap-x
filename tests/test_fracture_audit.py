"""Offline synthetic tests for FRAC-01 CXR audit and feasibility CLI."""

from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ribmapx.detection.audit import (
    cluster_rib_fracture_boxes,
    compute_iou,
    load_annotations_csv,
    run_cxr_audit,
    write_feasibility_reports,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.inspect_fracture import main as cli_main


def _write_csv(path: Path, fieldnames: list[str], rows: list[list[object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fieldnames)
        writer.writerows(rows)
    return path


def _make_chest_like_array(
    height: int = 128, width: int = 100, *, seed: int = 7, invert: bool = False
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    yn = yy / max(1.0, float(height))
    xn = xx / max(1.0, float(width))
    # Distinct smooth spatial structure per seed so unrelated images are structurally distinct
    img = np.zeros((height, width), dtype=np.float64)
    for _ in range(6):
        fx = rng.uniform(0.5, 4.0)
        fy = rng.uniform(0.5, 4.0)
        px = rng.uniform(0.0, 2.0 * np.pi)
        py = rng.uniform(0.0, 2.0 * np.pi)
        amp = rng.uniform(-1.0, 1.0)
        img += (
            amp
            * np.sin(2.0 * np.pi * fx * xn + px)
            * np.cos(2.0 * np.pi * fy * yn + py)
        )
    for _ in range(4):
        cx = rng.uniform(0.15, 0.85)
        cy = rng.uniform(0.15, 0.85)
        sx = rng.uniform(0.06, 0.25)
        sy = rng.uniform(0.06, 0.25)
        amp = rng.uniform(-1.5, 1.5)
        img += amp * np.exp(-(((xn - cx) / sx) ** 2 + ((yn - cy) / sy) ** 2))
    img += rng.normal(0.0, 0.02, size=(height, width))
    img = np.clip((img - img.min()) / (img.max() - img.min() + 1e-6), 0.0, 1.0)
    u8 = (img * 255.0).astype(np.uint8)
    return (255 - u8) if invert else u8


def _png_bytes(arr: np.ndarray) -> bytes:
    bio = io.BytesIO()
    Image.fromarray(arr, mode="L").save(bio, format="PNG")
    return bio.getvalue()


def _write_s0_split(
    path: Path, train_ids: list[str], val_ids: list[str], test_ids: list[str]
) -> Path:
    records = {
        img_id: {"key": str(idx), "path": f"data/img/{img_id}.png"}
        for idx, img_id in enumerate(train_ids + val_ids + test_ids)
    }
    payload = {
        "version": 1,
        "seed": 42,
        "records": records,
        "partitions": {"train": train_ids, "val": val_ids, "test": test_ids},
        "sha256": "synthetic_s0_sha256",
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_schema_and_bounds_validation(tmp_path: Path) -> None:
    train_csv = _write_csv(
        tmp_path / "annotations_train.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["img_1", "R1", "Rib fracture", 10, 20, 40, 50],
            ["img_2", "R2", "No finding", "", "", "", ""],
        ],
    )
    boxes, meta = load_annotations_csv(train_csv, require_rad_id=True)
    assert len(boxes) == 2
    assert meta["valid_box_count"] == 1
    assert meta["no_finding_row_count"] == 1
    assert len(meta["sha256"]) == 64

    test_csv = _write_csv(
        tmp_path / "annotations_test.csv",
        ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["test_1", "Rib fracture", 5, 5, 25, 25]],
    )
    test_boxes, test_meta = load_annotations_csv(test_csv, require_rad_id=False)
    assert len(test_boxes) == 1
    assert test_boxes[0].rad_id is None
    assert not test_meta["has_rad_id_column"]

    bad_inverted = _write_csv(
        tmp_path / "bad_inv.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["img_1", "R1", "Rib fracture", 40, 20, 40, 50]],
    )
    with pytest.raises(ValueError, match="inverted/degenerate"):
        load_annotations_csv(bad_inverted)

    bad_nan = _write_csv(
        tmp_path / "bad_nan.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["img_1", "R1", "Rib fracture", "nan", 10, 20, 30]],
    )
    with pytest.raises(ValueError, match="finite"):
        load_annotations_csv(bad_nan)

    bad_neg = _write_csv(
        tmp_path / "bad_neg.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["img_1", "R1", "Rib fracture", -1, 10, 20, 30]],
    )
    with pytest.raises(ValueError, match=">= 0"):
        load_annotations_csv(bad_neg)

    missing_col = _write_csv(
        tmp_path / "missing_col.csv",
        ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["img_1", "Rib fracture", 1, 2, 3, 4]],
    )
    with pytest.raises(ValueError, match="Missing required columns"):
        load_annotations_csv(missing_col, require_rad_id=True)


def test_fracture_specificity_and_clustering(tmp_path: Path) -> None:
    # Exact boundary: [0,0,10,10] and [0,0,20,10] -> inter=100, union=200 => IoU=0.5 exactly
    assert compute_iou((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 20.0, 10.0)) == pytest.approx(
        0.5
    )

    ann_csv = _write_csv(
        tmp_path / "annotations_train.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            # 3-reader overlapping cluster on img_a
            ["img_a", "R1", "Rib fracture", 10, 10, 30, 30],
            ["img_a", "R2", "Rib fracture", 12, 12, 32, 32],
            ["img_a", "R3", "Rib fracture", 11, 11, 31, 31],
            # Separate lesion on img_a (single-reader outlier)
            ["img_a", "R1", "Rib fracture", 100, 100, 120, 120],
            # Co-occurring Clavicle fracture on img_a
            ["img_a", "R2", "Clavicle fracture", 50, 10, 80, 25],
            # Exact IoU=0.5 boundary pair on img_b
            ["img_b", "R1", "Rib fracture", 0, 0, 10, 10],
            ["img_b", "R2", "Rib fracture", 0, 0, 20, 10],
            # Clavicle fracture ONLY image (must NOT count as Rib fracture)
            ["img_c", "R1", "Clavicle fracture", 20, 20, 60, 40],
        ],
    )
    boxes, _ = load_annotations_csv(ann_csv)
    clustering = cluster_rib_fracture_boxes(boxes, iou_thresholds=(0.3, 0.5, 0.6))
    assert clustering["raw_box_count"] == 6
    assert clustering["positive_image_count"] == 2

    at_05 = clustering["by_iou_threshold"]["0.5"]
    assert at_05["clustered_instance_count"] == 3
    assert at_05["reader_agreement_distribution"] == {
        "1_reader": 1,
        "2_readers": 1,
        "3_plus_readers": 1,
        "unknown_no_rad_id": 0,
    }
    at_06 = clustering["by_iou_threshold"]["0.6"]
    # Exact IoU=0.5 pair splits at threshold 0.6
    assert at_06["clustered_instance_count"] == 4

    report = run_cxr_audit(annotations_train_path=ann_csv)
    tax = report["train_audit"]["taxonomy"]
    assert tax["rib_fracture_box_count"] == 6
    assert tax["rib_fracture_image_count"] == 2
    assert tax["clavicle_fracture_box_count"] == 2
    assert tax["clavicle_fracture_image_count"] == 2
    assert tax["co_occurring_with_rib_fracture"]["other_image_counts"] == {
        "Clavicle fracture": 1
    }
    assert report["rib_ids_present"] is False
    assert report["rib_ids_status"]["rib_ids_present"] is False


def test_negative_stratification_and_anti_fabrication(tmp_path: Path) -> None:
    ann_csv = _write_csv(
        tmp_path / "annotations_train.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["pos_1", "R1", "Rib fracture", 10, 10, 30, 30],
            ["neg_clean", "R1", "No finding", "", "", "", ""],
            ["neg_clean", "R2", "No finding", "", "", "", ""],
            ["hard_clav", "R1", "Clavicle fracture", 15, 15, 45, 30],
            ["hard_other", "R1", "Other lesion", 40, 40, 70, 70],
            ["ambig_1", "R1", "No finding", "", "", "", ""],
            ["ambig_1", "R2", "Other lesion", 20, 20, 50, 50],
        ],
    )
    lbl_csv = _write_csv(
        tmp_path / "image_labels_train.csv",
        ["image_id", "rad_id", "No finding", "Clavicle fracture", "Other lesion"],
        [
            ["pos_1", "R1", 0, 0, 0],
            ["neg_clean", "R1", 1, 0, 0],
            ["hard_clav", "R1", 0, 1, 0],
            ["hard_other", "R1", 0, 0, 1],
            ["ambig_1", "R1", 1, 0, 0],
            ["ambig_1", "R2", 0, 0, 1],
        ],
    )
    images_dir = tmp_path / "cxr_imgs"
    images_dir.mkdir()
    for idx, img_id in enumerate(["pos_1", "neg_clean", "unlisted_extra"]):
        Image.fromarray(_make_chest_like_array(64, 64, seed=idx + 1)).save(
            images_dir / f"{img_id}.png"
        )

    report = run_cxr_audit(
        annotations_train_path=ann_csv,
        image_labels_train_path=lbl_csv,
        images_dir=images_dir,
    )
    strat = report["train_audit"]["negative_stratification"]
    assert strat["counts"]["positive_rib_fracture"] == 1
    assert strat["counts"]["consensus_no_finding"] == 1
    assert strat["counts"]["hard_negative_other_findings"] == 2
    assert strat["counts"]["hard_negative_clavicle_fracture"] == 1
    assert strat["counts"]["ambiguous_reader_disagreement"] == 1
    assert strat["counts"]["unannotated_excluded"] == 1
    assert strat["ids"]["unannotated_excluded"] == ["unlisted_extra"]
    assert "unlisted_extra" not in strat["ids"]["consensus_no_finding"]


def test_s0_overlap_detection_id_and_content_and_split_determinism(
    tmp_path: Path,
) -> None:
    s0_split = _write_s0_split(
        tmp_path / "s0_split.json",
        train_ids=["VinDr_RibCXR_train_000"],
        val_ids=["VinDr_RibCXR_train_001"],
        test_ids=["VinDr_RibCXR_val_000"],
    )
    arr_holdout = _make_chest_like_array(128, 100, seed=11, invert=False)
    arr_holdout_inv = 255 - arr_holdout  # Simulate MONOCHROME1 polarity inversion
    arr_train = _make_chest_like_array(128, 100, seed=22)
    arr_val = _make_chest_like_array(128, 100, seed=33)

    s0_zip = tmp_path / "Data.zip"
    with zipfile.ZipFile(s0_zip, "w") as zf:
        zf.writestr("Data/img/VinDr_RibCXR_train_000.png", _png_bytes(arr_train))
        zf.writestr("Data/img/VinDr_RibCXR_train_001.png", _png_bytes(arr_val))
        zf.writestr("Data/img/VinDr_RibCXR_val_000.png", _png_bytes(arr_holdout))

    cxr_dir = tmp_path / "cxr_images"
    cxr_dir.mkdir()
    # cxr_leak matches VinDr_RibCXR_val_000 with inverted polarity
    Image.fromarray(arr_holdout_inv).save(cxr_dir / "cxr_leak.png")
    # Distinct disjoint CXR images
    for idx in range(6):
        Image.fromarray(_make_chest_like_array(128, 100, seed=100 + idx)).save(
            cxr_dir / f"cxr_ok_{idx}.png"
        )

    rows = [["cxr_leak", "R1", "Rib fracture", 10, 10, 30, 30]]
    for idx in range(4):
        rows.append([f"cxr_ok_{idx}", "R1", "Rib fracture", 10, 10, 30, 30])
    rows.append(["cxr_ok_4", "R1", "No finding", "", "", "", ""])
    rows.append(["cxr_ok_5", "R1", "Clavicle fracture", 10, 10, 30, 30])
    ann_csv = _write_csv(
        tmp_path / "annotations_train.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        rows,
    )
    lbl_rows: list[list[object]] = [
        ["cxr_leak", "R1", 0, 0],
        *[[f"cxr_ok_{idx}", "R1", 0, 0] for idx in range(4)],
        ["cxr_ok_4", "R1", 1, 0],
        ["cxr_ok_5", "R1", 0, 1],
    ]
    lbl_csv = _write_csv(
        tmp_path / "image_labels_train.csv",
        ["image_id", "rad_id", "No finding", "Clavicle fracture"],
        lbl_rows,
    )

    id_map_path = tmp_path / "id_map.json"
    id_map_path.write_text(
        json.dumps({"cxr_leak": "VinDr_RibCXR_val_000"}), encoding="utf-8"
    )

    report_1 = run_cxr_audit(
        annotations_train_path=ann_csv,
        image_labels_train_path=lbl_csv,
        images_dir=cxr_dir,
        vindr_ribcxr_images=s0_zip,
        vindr_ribcxr_split_path=s0_split,
        id_mapping_json_path=id_map_path,
        min_positive_images=4,
        seed=42,
    )
    report_2 = run_cxr_audit(
        annotations_train_path=ann_csv,
        image_labels_train_path=lbl_csv,
        images_dir=cxr_dir,
        vindr_ribcxr_images=s0_zip,
        vindr_ribcxr_split_path=s0_split,
        id_mapping_json_path=id_map_path,
        min_positive_images=4,
        seed=42,
    )

    s0_audit = report_1["s0_overlap_audit"]
    assert s0_audit["verification_status"] == "overlap_detected"
    assert s0_audit["coverage_complete"] is True
    assert s0_audit["holdout_overlap_ids"] == ["cxr_leak"]
    assert any(
        m["method"] == "content_dhash_ncc" and m["inverted_polarity"] is True
        for m in s0_audit["matches"]
    )
    assert any(m["method"] == "id_mapping_json" for m in s0_audit["matches"])

    splits_1 = report_1["candidate_splits"]
    all_split_ids = (
        splits_1["partitions"]["train"]
        + splits_1["partitions"]["val"]
        + splits_1["partitions"]["test"]
    )
    assert "cxr_leak" not in all_split_ids
    assert len(all_split_ids) == 6
    assert splits_1["partitions"] == report_2["candidate_splits"]["partitions"]
    assert splits_1["sha256"] == report_2["candidate_splits"]["sha256"]
    assert report_1["eligible_positive_rib_fracture_images"] == 4
    assert report_1["feasibility_verdict"] == "READY"


def test_blocking_without_invented_threshold_and_verified_no_overlap(
    tmp_path: Path,
) -> None:
    s0_split = _write_s0_split(
        tmp_path / "s0_split.json",
        train_ids=["s0_tr"],
        val_ids=["s0_va"],
        test_ids=["s0_te"],
    )
    s0_dir = tmp_path / "s0_imgs"
    s0_dir.mkdir()
    for idx, s0_id in enumerate(["s0_tr", "s0_va", "s0_te"]):
        Image.fromarray(_make_chest_like_array(80, 80, seed=50 + idx)).save(
            s0_dir / f"{s0_id}.png"
        )

    cxr_dir = tmp_path / "cxr_imgs"
    cxr_dir.mkdir()
    Image.fromarray(_make_chest_like_array(80, 80, seed=99)).save(cxr_dir / "cxr_1.png")

    ann_csv = _write_csv(
        tmp_path / "annotations_train.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["cxr_1", "R1", "Rib fracture", 10, 10, 20, 20]],
    )

    # Without --min-positive-images, MUST remain BLOCKED (no invented threshold)
    blocked_default = run_cxr_audit(
        annotations_train_path=ann_csv,
        images_dir=cxr_dir,
        vindr_ribcxr_images=s0_dir,
        vindr_ribcxr_split_path=s0_split,
        min_positive_images=None,
    )
    assert (
        blocked_default["s0_overlap_audit"]["verification_status"]
        == "verified_no_overlap"
    )
    assert blocked_default["feasibility_verdict"] == "BLOCKED"
    assert any("min-positive-images" in r for r in blocked_default["blocking_reasons"])

    # With explicit threshold=1 but missing S0 images -> STILL BLOCKED
    blocked_unverified = run_cxr_audit(
        annotations_train_path=ann_csv,
        min_positive_images=1,
    )
    assert (
        blocked_unverified["s0_overlap_audit"]["verification_status"]
        == "unverified_missing_inputs"
    )
    assert blocked_unverified["feasibility_verdict"] == "BLOCKED"

    # With explicit threshold=5 > eligible=1 -> BLOCKED
    blocked_too_few = run_cxr_audit(
        annotations_train_path=ann_csv,
        images_dir=cxr_dir,
        vindr_ribcxr_images=s0_dir,
        vindr_ribcxr_split_path=s0_split,
        min_positive_images=5,
    )
    assert blocked_too_few["feasibility_verdict"] == "BLOCKED"
    assert any(
        "< --min-positive-images" in r for r in blocked_too_few["blocking_reasons"]
    )


def test_cli_end_to_end_and_missing_handling(tmp_path: Path) -> None:
    missing_csv = tmp_path / "does_not_exist.csv"
    out_missing = tmp_path / "out_missing"
    assert (
        cli_main(
            [
                "--annotations-train",
                str(missing_csv),
                "--output-dir",
                str(out_missing),
            ]
        )
        == 2
    )
    assert not out_missing.exists()

    assert (
        cli_main(
            [
                "--annotations-train",
                str(missing_csv),
                "--output-dir",
                str(out_missing),
                "--allow-missing",
            ]
        )
        == 0
    )
    missing_report = json.loads(
        (out_missing / "feasibility_report.json").read_text(encoding="utf-8")
    )
    assert missing_report["feasibility_verdict"] == "BLOCKED"
    assert (out_missing / "feasibility_summary.md").is_file()

    # Full CLI run with train + test (no rad_id) + sample QA
    cxr_dir = tmp_path / "cxr_imgs"
    cxr_dir.mkdir()
    Image.fromarray(_make_chest_like_array(96, 80, seed=12)).save(
        cxr_dir / "img_p1.png"
    )

    train_csv = _write_csv(
        tmp_path / "annotations_train.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["img_p1", "R1", "Rib fracture", 5, 5, 25, 25],
            ["img_n1", "R1", "No finding", "", "", "", ""],
        ],
    )
    test_csv = _write_csv(
        tmp_path / "annotations_test.csv",
        ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["test_p1", "Rib fracture", 10, 10, 30, 30]],
    )
    out_dir = tmp_path / "audit_out"
    rc = cli_main(
        [
            "--annotations-train",
            str(train_csv),
            "--annotations-test",
            str(test_csv),
            "--images-dir",
            str(cxr_dir),
            "--iou-thresholds",
            "0.3",
            "0.5",
            "--samples",
            "1",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    report_bytes = (out_dir / "feasibility_report.json").read_bytes()
    md_bytes = (out_dir / "feasibility_summary.md").read_bytes()
    assert b"\r" not in report_bytes
    assert b"\r" not in md_bytes
    report = json.loads(report_bytes.decode("utf-8"))
    assert report["feasibility_verdict"] == "BLOCKED"
    assert report["test_audit"]["provided"] is True
    assert (
        report["test_audit"]["clustering"]["by_iou_threshold"]["0.5"][
            "reader_agreement_distribution"
        ]["unknown_no_rad_id"]
        == 1
    )
    assert report["sample_qa"]["inspected"] == 1
    assert report["sample_qa"]["items"][0]["image_id"] == "img_p1"


def _build_valid_audit_fixture(
    tmp_path: Path,
) -> dict[str, Path]:
    """Create a complete, clean synthetic VinDr-CXR + S0 fixture."""
    s0_split = _write_s0_split(
        tmp_path / "s0_split.json",
        train_ids=["s0_tr_0"],
        val_ids=["s0_va_0"],
        test_ids=["s0_te_0"],
    )
    s0_dir = tmp_path / "s0_imgs"
    s0_dir.mkdir()
    for idx, s0_id in enumerate(["s0_tr_0", "s0_va_0", "s0_te_0"]):
        Image.fromarray(_make_chest_like_array(80, 80, seed=10 + idx)).save(
            s0_dir / f"{s0_id}.png"
        )

    cxr_dir = tmp_path / "cxr_imgs"
    cxr_dir.mkdir()
    cxr_ids = ["cxr_pos_1", "cxr_pos_2", "cxr_neg_1", "cxr_hard_1"]
    for idx, cxr_id in enumerate(cxr_ids):
        Image.fromarray(_make_chest_like_array(80, 80, seed=200 + idx)).save(
            cxr_dir / f"{cxr_id}.png"
        )

    ann_train = _write_csv(
        tmp_path / "annotations_train.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["cxr_pos_1", "R1", "Rib fracture", 10, 10, 30, 30],
            ["cxr_pos_2", "R1", "Rib fracture", 12, 12, 32, 32],
            ["cxr_neg_1", "R1", "No finding", "", "", "", ""],
            ["cxr_hard_1", "R1", "Clavicle fracture", 15, 15, 40, 35],
        ],
    )
    lbl_train = _write_csv(
        tmp_path / "image_labels_train.csv",
        ["image_id", "rad_id", "No finding", "Clavicle fracture"],
        [
            ["cxr_pos_1", "R1", 0, 0],
            ["cxr_pos_2", "R1", 0, 0],
            ["cxr_neg_1", "R1", 1, 0],
            ["cxr_hard_1", "R1", 0, 1],
        ],
    )
    ann_test = _write_csv(
        tmp_path / "annotations_test.csv",
        ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["cxr_test_1", "Rib fracture", 10, 10, 28, 28]],
    )
    lbl_test = _write_csv(
        tmp_path / "image_labels_test.csv",
        ["image_id", "No finding", "Clavicle fracture"],
        [["cxr_test_1", 0, 0], ["cxr_test_neg", 1, 0]],
    )
    return {
        "s0_split": s0_split,
        "s0_dir": s0_dir,
        "cxr_dir": cxr_dir,
        "ann_train": ann_train,
        "lbl_train": lbl_train,
        "ann_test": ann_test,
        "lbl_test": lbl_test,
    }


def test_incomplete_s0_overlap_coverage_with_matches_stays_blocked(
    tmp_path: Path,
) -> None:
    fx = _build_valid_audit_fixture(tmp_path)

    # Case 1: Partial ID mapping finds a match, but image sources are missing -> BLOCKED
    partial_map = tmp_path / "partial_id_map.json"
    partial_map.write_text(json.dumps({"cxr_pos_1": "s0_te_0"}), encoding="utf-8")

    partial_report = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=fx["lbl_train"],
        vindr_ribcxr_split_path=fx["s0_split"],
        id_mapping_json_path=partial_map,
        min_positive_images=1,
    )
    s0_partial = partial_report["s0_overlap_audit"]
    assert s0_partial["matches"]
    assert s0_partial["holdout_overlap_ids"] == ["cxr_pos_1"]
    assert s0_partial["coverage_complete"] is False
    assert s0_partial["verification_status"] == "overlap_detected_incomplete"
    assert partial_report["feasibility_verdict"] == "BLOCKED"
    assert any(
        "Incomplete S0 overlap coverage" in reason
        for reason in partial_report["blocking_reasons"]
    )

    # Case 2: Content comparison finds a match, but an S0 holdout image is missing -> BLOCKED
    (fx["s0_dir"] / "s0_te_0.png").unlink()
    Image.fromarray(_make_chest_like_array(80, 80, seed=10)).save(
        fx["cxr_dir"] / "cxr_pos_1.png"
    )
    missing_s0_report = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=fx["lbl_train"],
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=1,
    )
    s0_missing = missing_s0_report["s0_overlap_audit"]
    assert s0_missing["matches"]
    assert s0_missing["coverage_complete"] is False
    assert s0_missing["coverage"]["content_missing_s0_holdout_count"] == 1
    assert s0_missing["verification_status"] == "overlap_detected_incomplete"
    assert missing_s0_report["feasibility_verdict"] == "BLOCKED"
    assert any(
        "Incomplete S0 overlap coverage" in reason
        for reason in missing_s0_report["blocking_reasons"]
    )


def test_missing_or_empty_image_labels_train_blocks(tmp_path: Path) -> None:
    fx = _build_valid_audit_fixture(tmp_path)

    # Missing (None)
    rep_none = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=None,
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=1,
    )
    assert rep_none["feasibility_verdict"] == "BLOCKED"
    assert any("image_labels_train" in r for r in rep_none["blocking_reasons"])

    # Missing file on disk
    rep_missing = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=tmp_path / "does_not_exist_labels.csv",
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=1,
    )
    assert rep_missing["feasibility_verdict"] == "BLOCKED"
    assert any("image_labels_train" in r for r in rep_missing["blocking_reasons"])

    # Empty CSV (header only, 0 rows)
    empty_lbl = _write_csv(
        tmp_path / "empty_labels.csv",
        ["image_id", "rad_id", "No finding"],
        [],
    )
    rep_empty = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=empty_lbl,
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=1,
    )
    assert rep_empty["feasibility_verdict"] == "BLOCKED"
    assert any("image_labels_train" in r for r in rep_empty["blocking_reasons"])


def test_train_test_image_id_intersection_blocks(tmp_path: Path) -> None:
    fx = _build_valid_audit_fixture(tmp_path)

    bad_ann_test = _write_csv(
        tmp_path / "bad_annotations_test.csv",
        ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["cxr_pos_1", "Rib fracture", 10, 10, 30, 30]],
    )
    bad_lbl_test = _write_csv(
        tmp_path / "bad_labels_test.csv",
        ["image_id", "No finding"],
        [["cxr_neg_1", 1]],
    )

    rep_intersection = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=fx["lbl_train"],
        annotations_test_path=bad_ann_test,
        image_labels_test_path=bad_lbl_test,
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=1,
    )
    assert rep_intersection["test_audit"]["train_test_overlap_count"] == 2
    assert rep_intersection["test_audit"]["train_test_overlap_ids"] == [
        "cxr_neg_1",
        "cxr_pos_1",
    ]
    assert rep_intersection["feasibility_verdict"] == "BLOCKED"
    assert any(
        "Train/test image_id intersection" in r
        for r in rep_intersection["blocking_reasons"]
    )

    # Also catches intersection when only image_labels_test_path is provided
    rep_lbl_only = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=fx["lbl_train"],
        image_labels_test_path=bad_lbl_test,
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=1,
    )
    assert rep_lbl_only["test_audit"]["provided"] is True
    assert rep_lbl_only["test_audit"]["train_test_overlap_ids"] == ["cxr_neg_1"]
    assert rep_lbl_only["feasibility_verdict"] == "BLOCKED"


def test_zero_credible_negatives_blocks(tmp_path: Path) -> None:
    fx = _build_valid_audit_fixture(tmp_path)

    # Only positive + ambiguous reader disagreement (no consensus_no_finding / hard_negative)
    ann_no_neg = _write_csv(
        tmp_path / "ann_no_neg.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["cxr_pos_1", "R1", "Rib fracture", 10, 10, 30, 30],
            ["cxr_neg_1", "R1", "No finding", "", "", "", ""],
            ["cxr_neg_1", "R2", "Clavicle fracture", 15, 15, 35, 35],
        ],
    )
    lbl_no_neg = _write_csv(
        tmp_path / "lbl_no_neg.csv",
        ["image_id", "rad_id", "No finding", "Clavicle fracture"],
        [
            ["cxr_pos_1", "R1", 0, 0],
            ["cxr_neg_1", "R1", 1, 0],
            ["cxr_neg_1", "R2", 0, 1],
        ],
    )
    rep = run_cxr_audit(
        annotations_train_path=ann_no_neg,
        image_labels_train_path=lbl_no_neg,
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=1,
    )
    assert rep["eligible_credible_negative_images"] == 0
    assert rep["feasibility_verdict"] == "BLOCKED"
    assert any("credible negative" in r for r in rep["blocking_reasons"])


def test_complete_valid_evidence_reaches_ready(tmp_path: Path) -> None:
    fx = _build_valid_audit_fixture(tmp_path)

    rep = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=fx["lbl_train"],
        annotations_test_path=fx["ann_test"],
        image_labels_test_path=fx["lbl_test"],
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=2,
        seed=42,
    )
    assert rep["feasibility_verdict"] == "READY"
    assert rep["training_status"] == "BLOCKED"
    assert rep["blocking_reasons"] == []
    assert rep["s0_overlap_audit"]["verification_status"] == "verified_no_overlap"
    assert rep["s0_overlap_audit"]["coverage_complete"] is True
    assert rep["test_audit"]["train_test_overlap_count"] == 0
    assert rep["eligible_positive_rib_fracture_images"] == 2
    assert rep["eligible_credible_negative_images"] == 2


def test_partial_reader_labels_block_readiness(tmp_path: Path) -> None:
    fx = _build_valid_audit_fixture(tmp_path)
    partial = _write_csv(
        tmp_path / "partial_labels.csv",
        ["image_id", "rad_id", "No finding", "Clavicle fracture"],
        [["cxr_neg_1", "R1", 1, 0], ["cxr_neg_1", "R2", 0, 0]],
    )
    report = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=partial,
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=1,
    )
    assert report["feasibility_verdict"] == "BLOCKED"
    assert any("image/reader pairs" in r for r in report["blocking_reasons"])
    counts = report["train_audit"]["negative_stratification"]["counts"]
    assert counts["consensus_no_finding"] == 0


def test_strict_boxes_quarantine_and_rib_fracture_flagging(tmp_path: Path) -> None:
    # Include >20 invalid rows across multiple images, including negative coordinates
    # on a positive 'Rib fracture' image and an invalid box in annotations_test.csv.
    ann_train_rows: list[list[object]] = [
        ["cxr_pos_1", "R1", "Rib fracture", 10, 10, 30, 30],
        ["cxr_pos_2", "R1", "Rib fracture", 12, 12, 32, 32],
        # Quarantined positive image: valid box + invalid negative-y_min Rib fracture box
        ["cxr_pos_bad", "R1", "Rib fracture", 14, 14, 34, 34],
        ["cxr_pos_bad", "R2", "Rib fracture", 15, -0.66, 35, 35],
        ["cxr_neg_1", "R1", "No finding", "", "", "", ""],
        # Quarantined hard-negative image: valid + invalid Other lesion boxes
        ["cxr_hard_1", "R1", "Clavicle fracture", 15, 15, 40, 35],
        ["cxr_hard_bad", "R1", "Other lesion", -5.25, 10, 40, 40],
    ]
    # Add 20 more invalid rows on cxr_hard_bad_2 to ensure no [:20] truncation
    for idx in range(20):
        ann_train_rows.append(
            ["cxr_hard_bad_2", "R1", "Other lesion", -1.0 - idx, 10, 30, 30]
        )

    ann_train = _write_csv(
        tmp_path / "ann_train_invalid.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        ann_train_rows,
    )
    lbl_train = _write_csv(
        tmp_path / "lbl_train_invalid.csv",
        ["image_id", "rad_id", "No finding", "Clavicle fracture", "Other lesion"],
        [
            ["cxr_pos_1", "R1", 0, 0, 0],
            ["cxr_pos_2", "R1", 0, 0, 0],
            ["cxr_pos_bad", "R1", 0, 0, 0],
            ["cxr_pos_bad", "R2", 0, 0, 0],
            ["cxr_neg_1", "R1", 1, 0, 0],
            ["cxr_hard_1", "R1", 0, 1, 0],
            ["cxr_hard_bad", "R1", 0, 0, 1],
            ["cxr_hard_bad_2", "R1", 0, 0, 1],
        ],
    )
    ann_test = _write_csv(
        tmp_path / "ann_test_invalid.csv",
        ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["cxr_test_1", "Rib fracture", 10, 10, 28, 28],
            ["cxr_test_bad", "Rib fracture", 50, 10, 20, 30],  # inverted x_min > x_max
        ],
    )
    lbl_test = _write_csv(
        tmp_path / "lbl_test_invalid.csv",
        ["image_id", "No finding", "Clavicle fracture"],
        [["cxr_test_1", 0, 0], ["cxr_test_bad", 0, 0], ["cxr_test_neg", 1, 0]],
    )

    # Default strict_boxes=True MUST still raise on negative/invalid coordinates
    with pytest.raises(ValueError, match=">= 0"):
        load_annotations_csv(ann_train)
    with pytest.raises(ValueError, match=">= 0"):
        run_cxr_audit(
            annotations_train_path=ann_train,
            image_labels_train_path=lbl_train,
        )

    # Quarantine mode (strict_boxes=False) excludes affected image_ids cleanly
    report = run_cxr_audit(
        annotations_train_path=ann_train,
        image_labels_train_path=lbl_train,
        annotations_test_path=ann_test,
        image_labels_test_path=lbl_test,
        strict_boxes=False,
        seed=42,
    )

    quarantine = report["invalid_box_quarantine"]
    assert quarantine["strict_boxes"] is False
    assert quarantine["total_invalid_row_count"] == 23
    assert quarantine["total_quarantined_image_count"] == 4
    assert quarantine["total_invalid_rib_fracture_row_count"] == 2

    train_q = quarantine["train"]
    assert train_q["invalid_row_count"] == 22
    assert len(train_q["invalid_rows"]) == 22  # No [:20] truncation
    assert train_q["quarantined_image_ids"] == [
        "cxr_hard_bad",
        "cxr_hard_bad_2",
        "cxr_pos_bad",
    ]
    assert train_q["invalid_rib_fracture_row_count"] == 1
    assert train_q["invalid_rib_fracture_image_ids"] == ["cxr_pos_bad"]
    assert train_q["invalid_rib_fracture_rows"][0]["rad_id"] == "R2"
    assert train_q["invalid_rib_fracture_rows"][0]["row_index"] == 5

    test_q = quarantine["test"]
    assert test_q["invalid_row_count"] == 1
    assert test_q["quarantined_image_ids"] == ["cxr_test_bad"]
    assert test_q["invalid_rib_fracture_row_count"] == 1
    assert test_q["invalid_rib_fracture_image_ids"] == ["cxr_test_bad"]
    assert test_q["invalid_rib_fracture_rows"][0]["rad_id"] is None

    # Quarantined images MUST be excluded from candidate_splits & eligible counts
    splits = report["candidate_splits"]
    assert splits["excluded_quarantined_count"] == 3
    all_split_ids = (
        splits["partitions"]["train"]
        + splits["partitions"]["val"]
        + splits["partitions"]["test"]
    )
    assert set(all_split_ids) == {"cxr_pos_1", "cxr_pos_2", "cxr_neg_1", "cxr_hard_1"}
    for bad_id in ("cxr_pos_bad", "cxr_hard_bad", "cxr_hard_bad_2"):
        assert bad_id not in all_split_ids
    assert report["eligible_positive_rib_fracture_images"] == 2
    assert report["eligible_credible_negative_images"] == 2

    # Markdown report includes quarantine section and flagged Rib fracture lines with LF endings
    out_dir = tmp_path / "quarantine_out"
    json_path, md_path = write_feasibility_reports(report, out_dir)
    md_bytes = md_path.read_bytes()
    assert b"\r" not in md_bytes
    md_text = md_bytes.decode("utf-8")
    assert "## Invalid Box Quarantine" in md_text
    assert "cxr_pos_bad" in md_text
    assert "cxr_test_bad" in md_text
    assert "Flagged `train` invalid `'Rib fracture'` rows" in md_text
    assert json.loads(json_path.read_text(encoding="utf-8"))["invalid_box_quarantine"]

    # CLI flag --quarantine-invalid-boxes works end-to-end
    cli_out = tmp_path / "cli_quarantine_out"
    rc = cli_main(
        [
            "--annotations-train",
            str(ann_train),
            "--image-labels-train",
            str(lbl_train),
            "--annotations-test",
            str(ann_test),
            "--image-labels-test",
            str(lbl_test),
            "--quarantine-invalid-boxes",
            "--output-dir",
            str(cli_out),
        ]
    )
    assert rc == 0
    cli_report = json.loads(
        (cli_out / "feasibility_report.json").read_text(encoding="utf-8")
    )
    assert cli_report["invalid_box_quarantine"]["total_invalid_row_count"] == 23


def test_missing_box_and_unresolved_crosswalk_cannot_imply_negatives(tmp_path):
    from ribmapx.detection.audit import audit_s0_overlap, stratify_images

    result = stratify_images([], {"a": [("R1", {"Rib fracture", "Other lesion"})]})
    assert result["ids"]["ambiguous_reader_disagreement"] == ["a"]
    fx = _build_valid_audit_fixture(tmp_path)
    mapping = tmp_path / "crosswalk.json"
    for value in ("unknown_target", None, "", [None], []):
        mapping.write_text(json.dumps({"a": value}), encoding="utf-8")
        overlap = audit_s0_overlap(
            ["a"], vindr_ribcxr_split_path=fx["s0_split"], id_mapping_json_path=mapping
        )
        assert overlap["coverage_complete"] == (value == [])


def test_consensus_boxes_without_readers_remain_separate(tmp_path):
    path = _write_csv(
        tmp_path / "consensus.csv",
        ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [["a", "Rib fracture", x, 1, 20, 20] for x in (1, 2)],
    )
    boxes, _ = load_annotations_csv(path, require_rad_id=False)
    result = cluster_rib_fracture_boxes(boxes)
    for item in result["by_iou_threshold"].values():
        assert item["clustered_instance_count"] == 2


def test_run_cxr_audit_checks_s0_overlap_on_official_test(tmp_path: Path) -> None:
    fx = _build_valid_audit_fixture(tmp_path)
    # Place an S0 image copy under official test ID 'cxr_test_1' inside cxr_dir.
    s0_match_arr = np.asarray(Image.open(fx["s0_dir"] / "s0_te_0.png"))
    Image.fromarray(s0_match_arr).save(fx["cxr_dir"] / "cxr_test_1.png")
    Image.fromarray(_make_chest_like_array(80, 80, seed=999)).save(
        fx["cxr_dir"] / "cxr_test_neg.png"
    )

    rep = run_cxr_audit(
        annotations_train_path=fx["ann_train"],
        image_labels_train_path=fx["lbl_train"],
        annotations_test_path=fx["ann_test"],
        image_labels_test_path=fx["lbl_test"],
        images_dir=fx["cxr_dir"],
        vindr_ribcxr_images=fx["s0_dir"],
        vindr_ribcxr_split_path=fx["s0_split"],
        min_positive_images=2,
        seed=42,
    )
    assert rep["s0_overlap_audit"]["all_overlap_cxr_ids"] == []
    test_s0 = rep["test_audit"]["s0_overlap_audit"]
    assert test_s0["coverage_complete"] is True
    assert test_s0["all_overlap_cxr_ids"] == ["cxr_test_1"]
    assert test_s0["holdout_overlap_ids"] == ["cxr_test_1"]
    # Official test IDs stay strictly excluded from candidate train/val/test partitions.
    all_candidate = set().union(*rep["candidate_splits"]["partitions"].values())
    assert "cxr_test_1" not in all_candidate
    assert "cxr_test_neg" not in all_candidate
