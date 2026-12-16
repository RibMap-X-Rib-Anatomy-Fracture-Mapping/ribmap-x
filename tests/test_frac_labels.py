"""Offline tests for FRAC-01 label policy and manifest generation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.frac01.prepare_labels import build_manifest, compute_iou, main

IMAGE_LABEL_COLUMNS = [
    "image_id",
    "rad_id",
    "Rib fracture",
    "Clavicle fracture",
    "Other lesion",
    "No finding",
]


def _write_ann_csv(
    path: Path, rows: list[dict[str, object]], *, with_rad_id: bool
) -> None:
    fieldnames = ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"]
    if with_rad_id:
        fieldnames.insert(1, "rad_id")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _write_lbl_csv(
    path: Path,
    rows: list[tuple[str, str | None, set[str]]],
    *,
    with_rad_id: bool,
) -> None:
    cols = (
        IMAGE_LABEL_COLUMNS
        if with_rad_id
        else [c for c in IMAGE_LABEL_COLUMNS if c != "rad_id"]
    )
    classes = [c for c in cols if c not in {"image_id", "rad_id"}]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for image_id, rad_id, active in rows:
            out: dict[str, object] = {"image_id": image_id}
            if with_rad_id:
                out["rad_id"] = rad_id or ""
            for cls in classes:
                out[cls] = 1 if cls in active else 0
            writer.writerow(out)


def _setup_inputs(
    tmp_path: Path,
    train_ann: list[dict[str, object]],
    train_lbl: list[tuple[str, str | None, set[str]]],
    test_ann: list[dict[str, object]],
    test_lbl: list[tuple[str, str | None, set[str]]],
) -> tuple[Path, Path, Path, Path]:
    tr_384 = tmp_path / "train_384.csv"
    te_384 = tmp_path / "test_384.csv"
    tr_lbl = tmp_path / "image_labels_train.csv"
    te_lbl = tmp_path / "image_labels_test.csv"
    _write_ann_csv(tr_384, train_ann, with_rad_id=True)
    _write_ann_csv(te_384, test_ann, with_rad_id=False)
    _write_lbl_csv(tr_lbl, train_lbl, with_rad_id=True)
    _write_lbl_csv(te_lbl, test_lbl, with_rad_id=False)
    return tr_384, te_384, tr_lbl, te_lbl


def test_consensus_vs_single_reader_components(tmp_path: Path) -> None:
    train_ann = [
        # Consensus component (R1 & R2 overlap at IoU >= 0.5)
        {
            "image_id": "img_pos_mixed",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 20,
            "y_min": 20,
            "x_max": 60,
            "y_max": 60,
        },
        {
            "image_id": "img_pos_mixed",
            "rad_id": "R2",
            "class_name": "Rib fracture",
            "x_min": 22,
            "y_min": 22,
            "x_max": 62,
            "y_max": 62,
        },
        # Separated single-reader component on same image
        {
            "image_id": "img_pos_mixed",
            "rad_id": "R3",
            "class_name": "Rib fracture",
            "x_min": 200,
            "y_min": 200,
            "x_max": 240,
            "y_max": 240,
        },
        # Single-reader-only image
        {
            "image_id": "img_pos_sr",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 100,
            "y_min": 100,
            "x_max": 140,
            "y_max": 140,
        },
    ]
    train_lbl = [
        ("img_pos_mixed", "R1", {"Rib fracture"}),
        ("img_pos_mixed", "R2", {"Rib fracture"}),
        ("img_pos_mixed", "R3", {"Rib fracture"}),
        ("img_pos_sr", "R1", {"Rib fracture"}),
    ]
    paths = _setup_inputs(tmp_path, train_ann, train_lbl, [], [])
    manifest = build_manifest(
        train_384_path=paths[0],
        test_384_path=paths[1],
        image_labels_train_path=paths[2],
        image_labels_test_path=paths[3],
    )

    mixed = manifest["images"]["img_pos_mixed"]
    assert mixed["label_group"] == "positive_consensus"
    assert mixed["consensus_component_count"] == 1
    assert mixed["needs_review_component_count"] == 0
    assert mixed["single_reader_component_count"] == 1
    assert len(mixed["iou_components"]) == 2
    comp_cons, comp_sr = mixed["iou_components"]
    assert comp_cons["support_type"] == "consensus"
    assert comp_cons["is_protocol_supported"] is True
    assert comp_cons["distinct_reader_count"] == 2
    assert comp_cons["representative_box"] == {
        "x_min": 21.0,
        "y_min": 21.0,
        "x_max": 61.0,
        "y_max": 61.0,
    }
    assert comp_sr["support_type"] == "single_reader"
    assert comp_sr["is_protocol_supported"] is False
    assert comp_sr["distinct_reader_count"] == 1

    sr_img = manifest["images"]["img_pos_sr"]
    assert sr_img["label_group"] == "positive_single_reader_only"
    assert manifest["summary"]["train"]["consensus_components"] == 1
    assert manifest["summary"]["train"]["single_reader_components"] == 2


def test_transitive_chain_detection(tmp_path: Path) -> None:
    # A=(0,0,20,20), B=(5,0,25,20), C=(10,0,30,20)
    # IoU(A, B) = 15/25 = 0.6 >= 0.5; IoU(B, C) = 0.6 >= 0.5; IoU(A, C) = 10/30 = 0.333 < 0.5
    box_a = (0.0, 0.0, 20.0, 20.0)
    box_b = (5.0, 0.0, 25.0, 20.0)
    box_c = (10.0, 0.0, 30.0, 20.0)
    assert compute_iou(box_a, box_b) >= 0.5
    assert compute_iou(box_b, box_c) >= 0.5
    assert compute_iou(box_a, box_c) < 0.5

    train_ann = [
        {
            "image_id": "img_trans",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": box_a[0],
            "y_min": box_a[1],
            "x_max": box_a[2],
            "y_max": box_a[3],
        },
        {
            "image_id": "img_trans",
            "rad_id": "R2",
            "class_name": "Rib fracture",
            "x_min": box_b[0],
            "y_min": box_b[1],
            "x_max": box_b[2],
            "y_max": box_b[3],
        },
        {
            "image_id": "img_trans",
            "rad_id": "R3",
            "class_name": "Rib fracture",
            "x_min": box_c[0],
            "y_min": box_c[1],
            "x_max": box_c[2],
            "y_max": box_c[3],
        },
    ]
    train_lbl = [
        ("img_trans", "R1", {"Rib fracture"}),
        ("img_trans", "R2", {"Rib fracture"}),
        ("img_trans", "R3", {"Rib fracture"}),
    ]
    paths = _setup_inputs(tmp_path, train_ann, train_lbl, [], [])
    manifest = build_manifest(
        train_384_path=paths[0],
        test_384_path=paths[1],
        image_labels_train_path=paths[2],
        image_labels_test_path=paths[3],
    )

    img = manifest["images"]["img_trans"]
    assert img["review_flags"]["transitive_component"] is True
    assert len(img["iou_components"]) == 1
    assert img["iou_components"][0]["is_transitive"] is True
    assert img["iou_components"][0]["is_protocol_supported"] is False
    assert img["iou_components"][0]["support_type"] == "needs_review"
    assert img["label_group"] == "positive_needs_review"
    assert img["consensus_component_count"] == 0
    assert img["needs_review_component_count"] == 1
    assert manifest["review_queue"]["transitive_component_image_ids"] == ["img_trans"]
    assert manifest["summary"]["train"]["review_flags"]["transitive_component"] == 1


def test_same_reader_boxes_do_not_merge_without_bridge_and_bridge_flags_repeat(
    tmp_path: Path,
) -> None:
    train_ann = [
        # Two overlapping boxes from the SAME reader only -> must stay 2 separate
        # single-reader components (distinct-reader edge policy).
        {
            "image_id": "img_same_reader_only",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 50,
            "y_min": 50,
            "x_max": 90,
            "y_max": 90,
        },
        {
            "image_id": "img_same_reader_only",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 52,
            "y_min": 52,
            "x_max": 92,
            "y_max": 92,
        },
        # Two boxes from R1 bridged by a second reader R2 -> single component with
        # has_repeated_reader=True, demoted from consensus to needs_review.
        {
            "image_id": "img_repeat_bridged",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 50,
            "y_min": 50,
            "x_max": 90,
            "y_max": 90,
        },
        {
            "image_id": "img_repeat_bridged",
            "rad_id": "R2",
            "class_name": "Rib fracture",
            "x_min": 51,
            "y_min": 51,
            "x_max": 91,
            "y_max": 91,
        },
        {
            "image_id": "img_repeat_bridged",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 52,
            "y_min": 52,
            "x_max": 92,
            "y_max": 92,
        },
    ]
    train_lbl = [
        ("img_same_reader_only", "R1", {"Rib fracture"}),
        ("img_repeat_bridged", "R1", {"Rib fracture"}),
        ("img_repeat_bridged", "R2", {"Rib fracture"}),
    ]
    paths = _setup_inputs(tmp_path, train_ann, train_lbl, [], [])
    manifest = build_manifest(
        train_384_path=paths[0],
        test_384_path=paths[1],
        image_labels_train_path=paths[2],
        image_labels_test_path=paths[3],
    )

    same_only = manifest["images"]["img_same_reader_only"]
    assert same_only["review_flags"]["repeated_reader_in_component"] is False
    assert len(same_only["iou_components"]) == 2
    assert all(
        c["support_type"] == "single_reader" for c in same_only["iou_components"]
    )
    assert same_only["label_group"] == "positive_single_reader_only"

    bridged = manifest["images"]["img_repeat_bridged"]
    assert bridged["review_flags"]["repeated_reader_in_component"] is True
    assert len(bridged["iou_components"]) == 1
    comp = bridged["iou_components"][0]
    assert comp["has_repeated_reader"] is True
    assert comp["box_count"] == 3
    assert comp["distinct_reader_count"] == 2
    assert comp["is_protocol_supported"] is False
    assert comp["support_type"] == "needs_review"
    assert bridged["label_group"] == "positive_needs_review"
    assert manifest["review_queue"]["repeated_reader_in_component_image_ids"] == [
        "img_repeat_bridged"
    ]
    assert (
        manifest["summary"]["train"]["review_flags"]["repeated_reader_in_component"]
        == 1
    )


def test_no_finding_disagreement_flagging(tmp_path: Path) -> None:
    train_ann = [
        {
            "image_id": "img_disagree_rf",
            "rad_id": "R1",
            "class_name": "No finding",
        },
        {
            "image_id": "img_disagree_rf",
            "rad_id": "R2",
            "class_name": "Rib fracture",
            "x_min": 30,
            "y_min": 30,
            "x_max": 70,
            "y_max": 70,
        },
        {
            "image_id": "img_disagree_other",
            "rad_id": "R1",
            "class_name": "No finding",
        },
        {
            "image_id": "img_disagree_other",
            "rad_id": "R2",
            "class_name": "Other lesion",
            "x_min": 30,
            "y_min": 30,
            "x_max": 70,
            "y_max": 70,
        },
        {
            "image_id": "img_clean_nf",
            "rad_id": "R1",
            "class_name": "No finding",
        },
        {
            "image_id": "img_clean_nf",
            "rad_id": "R2",
            "class_name": "No finding",
        },
    ]
    train_lbl = [
        ("img_disagree_rf", "R1", {"No finding"}),
        ("img_disagree_rf", "R2", {"Rib fracture"}),
        ("img_disagree_other", "R1", {"No finding"}),
        ("img_disagree_other", "R2", {"Other lesion"}),
        ("img_clean_nf", "R1", {"No finding"}),
        ("img_clean_nf", "R2", {"No finding"}),
    ]
    paths = _setup_inputs(tmp_path, train_ann, train_lbl, [], [])
    manifest = build_manifest(
        train_384_path=paths[0],
        test_384_path=paths[1],
        image_labels_train_path=paths[2],
        image_labels_test_path=paths[3],
    )

    rf_img = manifest["images"]["img_disagree_rf"]
    assert rf_img["review_flags"]["no_finding_disagreement"] is True
    assert rf_img["label_group"] == "positive_needs_review"

    other_img = manifest["images"]["img_disagree_other"]
    assert other_img["review_flags"]["no_finding_disagreement"] is True
    assert other_img["label_group"] == "ambiguous_reader_disagreement"

    clean_img = manifest["images"]["img_clean_nf"]
    assert clean_img["review_flags"]["no_finding_disagreement"] is False
    assert clean_img["label_group"] == "consensus_no_finding"

    assert manifest["review_queue"]["no_finding_disagreement"] == [
        "img_disagree_other",
        "img_disagree_rf",
    ]
    assert manifest["summary"]["train"]["consensus_no_finding"] == 1
    assert manifest["summary"]["train"]["ambiguous_reader_disagreement"] == 1


def test_no_finding_disagreement_demotes_two_reader_cluster_from_consensus(
    tmp_path: Path,
) -> None:
    train_ann = [
        {"image_id": "img_nf_2r", "rad_id": "R1", "class_name": "No finding"},
        {
            "image_id": "img_nf_2r",
            "rad_id": "R2",
            "class_name": "Rib fracture",
            "x_min": 20,
            "y_min": 20,
            "x_max": 60,
            "y_max": 60,
        },
        {
            "image_id": "img_nf_2r",
            "rad_id": "R3",
            "class_name": "Rib fracture",
            "x_min": 21,
            "y_min": 21,
            "x_max": 61,
            "y_max": 61,
        },
    ]
    train_lbl = [
        ("img_nf_2r", "R1", {"No finding"}),
        ("img_nf_2r", "R2", {"Rib fracture"}),
        ("img_nf_2r", "R3", {"Rib fracture"}),
    ]
    paths = _setup_inputs(tmp_path, train_ann, train_lbl, [], [])
    manifest = build_manifest(
        train_384_path=paths[0],
        test_384_path=paths[1],
        image_labels_train_path=paths[2],
        image_labels_test_path=paths[3],
    )
    rec = manifest["images"]["img_nf_2r"]
    assert rec["review_flags"]["no_finding_disagreement"] is True
    assert rec["iou_components"][0]["is_protocol_supported"] is False
    assert rec["iou_components"][0]["support_type"] == "needs_review"
    assert rec["label_group"] == "positive_needs_review"
    assert rec["consensus_component_count"] == 0
    assert rec["needs_review_component_count"] == 1


def test_malformed_row_takes_precedence_over_valid_rib_fracture(tmp_path: Path) -> None:
    train_ann = [
        {
            "image_id": "img_pos_and_mal",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 20,
            "y_min": 20,
            "x_max": 60,
            "y_max": 60,
        },
        {
            "image_id": "img_pos_and_mal",
            "rad_id": "R2",
            "class_name": "Other lesion",
            "x_min": -5,
            "y_min": 10,
            "x_max": 40,
            "y_max": 40,
        },
    ]
    train_lbl = [
        ("img_pos_and_mal", "R1", {"Rib fracture"}),
        ("img_pos_and_mal", "R2", {"Other lesion"}),
    ]
    paths = _setup_inputs(tmp_path, train_ann, train_lbl, [], [])
    manifest = build_manifest(
        train_384_path=paths[0],
        test_384_path=paths[1],
        image_labels_train_path=paths[2],
        image_labels_test_path=paths[3],
    )
    rec = manifest["images"]["img_pos_and_mal"]
    assert rec["review_flags"]["malformed_excluded"] is True
    assert rec["label_group"] == "malformed_excluded"
    assert len(rec["fracture_boxes_384"]) == 1
    assert len(rec["malformed_rows"]) == 1


def test_malformed_label_exclusion(tmp_path: Path) -> None:
    train_ann = [
        # Zero-width box at boundary (like row 55834)
        {
            "image_id": "img_zero_w",
            "rad_id": "R9",
            "class_name": "Other lesion",
            "x_min": 383.0,
            "y_min": 355.0,
            "x_max": 383.0,
            "y_max": 357.0,
        },
        # Negative coordinate on Rib fracture
        {
            "image_id": "img_neg",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": -1.0,
            "y_min": 10.0,
            "x_max": 30.0,
            "y_max": 30.0,
        },
        # Out-of-bounds > 384
        {
            "image_id": "img_oob",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 10.0,
            "y_min": 10.0,
            "x_max": 385.0,
            "y_max": 40.0,
        },
        # Inverted box
        {
            "image_id": "img_inv",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 50.0,
            "y_min": 20.0,
            "x_max": 40.0,
            "y_max": 60.0,
        },
        # Missing rad_id on train
        {
            "image_id": "img_norad",
            "rad_id": "",
            "class_name": "Rib fracture",
            "x_min": 10.0,
            "y_min": 10.0,
            "x_max": 40.0,
            "y_max": 40.0,
        },
    ]
    paths = _setup_inputs(tmp_path, train_ann, [], [], [])
    manifest = build_manifest(
        train_384_path=paths[0],
        test_384_path=paths[1],
        image_labels_train_path=paths[2],
        image_labels_test_path=paths[3],
    )

    assert len(manifest["excluded_malformed"]) == 5
    assert manifest["summary"]["train"]["malformed_excluded_rows"] == 5
    assert manifest["summary"]["train"]["malformed_excluded_images"] == 5
    assert manifest["summary"]["train"]["rib_fracture_images"] == 0
    assert manifest["summary"]["train"]["consensus_no_finding"] == 0

    for img_id in ("img_zero_w", "img_neg", "img_oob", "img_inv", "img_norad"):
        rec = manifest["images"][img_id]
        assert rec["review_flags"]["malformed_excluded"] is True
        assert rec["label_group"] == "malformed_excluded"
        assert rec["fracture_boxes_384"] == []
        assert len(rec["malformed_rows"]) == 1


def test_separate_test_consensus_and_no_fabricated_labels(tmp_path: Path) -> None:
    test_ann = [
        {
            "image_id": "img_test_rf",
            "class_name": "Rib fracture",
            "x_min": 100.0,
            "y_min": 120.0,
            "x_max": 140.0,
            "y_max": 150.0,
        },
        {
            "image_id": "img_test_nf",
            "class_name": "No finding",
        },
    ]
    test_lbl = [
        ("img_test_rf", None, {"Rib fracture"}),
        ("img_test_nf", None, {"No finding"}),
    ]
    paths = _setup_inputs(tmp_path, [], [], test_ann, test_lbl)
    manifest = build_manifest(
        train_384_path=paths[0],
        test_384_path=paths[1],
        image_labels_train_path=paths[2],
        image_labels_test_path=paths[3],
    )

    assert manifest["provenance"]["policy"]["anatomical_rib_ids_present"] is False
    assert manifest["provenance"]["policy"]["no_fabricated_negatives"] is True
    assert set(manifest["images"]) == {"img_test_rf", "img_test_nf"}
    assert "img_missing" not in manifest["images"]

    te_rf = manifest["images"]["img_test_rf"]
    assert te_rf["source_split"] == "test"
    assert te_rf["is_test_consensus"] is True
    assert te_rf["anatomical_rib_ids_present"] is False
    assert te_rf["fracture_boxes_384"] == []
    assert te_rf["iou_components"] == []
    assert len(te_rf["test_consensus_boxes_384"]) == 1
    assert te_rf["test_consensus_boxes_384"][0]["rad_id"] is None
    assert te_rf["label_group"] == "test_positive_consensus"

    assert manifest["summary"]["test"]["rib_fracture_images"] == 1
    assert manifest["summary"]["test"]["rib_fracture_boxes"] == 1
    assert manifest["summary"]["test"]["consensus_no_finding"] == 1


def test_cli_end_to_end_writes_lf_manifest(tmp_path: Path) -> None:
    train_ann = [
        {
            "image_id": "tr_1",
            "rad_id": "R1",
            "class_name": "Rib fracture",
            "x_min": 10.0,
            "y_min": 10.0,
            "x_max": 50.0,
            "y_max": 50.0,
        },
    ]
    train_lbl = [("tr_1", "R1", {"Rib fracture"})]
    test_ann = [{"image_id": "te_1", "class_name": "No finding"}]
    test_lbl = [("te_1", None, {"No finding"})]
    paths = _setup_inputs(tmp_path, train_ann, train_lbl, test_ann, test_lbl)
    out_path = tmp_path / "out" / "labels.json"

    rc = main(
        [
            "--train-384",
            str(paths[0]),
            "--test-384",
            str(paths[1]),
            "--image-labels-train",
            str(paths[2]),
            "--image-labels-test",
            str(paths[3]),
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    raw = out_path.read_bytes()
    assert b"\r\n" not in raw
    data = json.loads(raw.decode("utf-8"))
    assert list(data["images"]) == ["te_1", "tr_1"]
    assert data["images"]["tr_1"]["source_split"] == "train"
    assert data["images"]["te_1"]["source_split"] == "test"
