"""Offline synthetic tests for scripts/frac01/qa_k384.py."""

from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/frac01"))
import qa_k384


def _write_csv(path: Path, fieldnames: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fieldnames)
        writer.writerows(rows)


def _make_gradient_png(
    path: Path, size: tuple[int, int] = (384, 384), seed: int = 0
) -> None:
    w, h = size
    rng = np.random.default_rng(seed)
    grad = np.linspace(20, 220, w, dtype=np.uint8)[None, :]
    arr = np.repeat(grad, h, axis=0)
    noise = rng.integers(0, 20, size=(h, w), dtype=np.uint8)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def _make_blank_png(
    path: Path, size: tuple[int, int] = (384, 384), value: int = 128
) -> None:
    w, h = size
    arr = np.full((h, w), value, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def _setup_synthetic_dataset(tmp_path: Path) -> dict[str, Path]:
    img_dir = tmp_path / "images"
    ann_dir = tmp_path / "annotations"
    factors_dir = tmp_path / "factors"

    # Train images: pos1 (Rib fracture), neg1 (No finding)
    _make_gradient_png(img_dir / "train" / "img_pos_1.png", (384, 384), seed=1)
    _make_gradient_png(img_dir / "train" / "img_neg_1.png", (384, 384), seed=2)
    # Test image: test_pos_1 (Rib fracture)
    _make_gradient_png(img_dir / "test" / "test_pos_1.png", (384, 384), seed=3)

    train_384 = tmp_path / "train_384.csv"
    test_384 = tmp_path / "test_384.csv"

    _write_csv(
        train_384,
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["img_pos_1", "R8", "Rib fracture", 48.0, 96.0, 144.0, 192.0],
            ["img_pos_1", "R9", "Rib fracture", 52.0, 100.0, 140.0, 188.0],
            ["img_neg_1", "R2", "No finding", "", "", "", ""],
        ],
    )
    _write_csv(
        test_384,
        ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["test_pos_1", "Rib fracture", 192.0, 96.0, 288.0, 192.0],
        ],
    )

    # Original annotations: original size 768x768 (scale = 0.5)
    _write_csv(
        ann_dir / "annotations_train.csv",
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["img_pos_1", "R8", "Rib fracture", 96.0, 192.0, 288.0, 384.0],
            ["img_pos_1", "R9", "Rib fracture", 104.0, 200.0, 280.0, 376.0],
            ["img_neg_1", "R2", "No finding", "", "", "", ""],
        ],
    )
    _write_csv(
        ann_dir / "annotations_test.csv",
        ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["test_pos_1", "Rib fracture", 384.0, 192.0, 576.0, 384.0],
        ],
    )
    _write_csv(
        ann_dir / "image_labels_train.csv",
        ["image_id", "rad_id", "Rib fracture", "No finding"],
        [
            ["img_pos_1", "R8", 1, 0],
            ["img_pos_1", "R9", 1, 0],
            ["img_neg_1", "R2", 0, 1],
        ],
    )
    _write_csv(
        ann_dir / "image_labels_test.csv",
        ["image_id", "Rib fracture", "No finding"],
        [
            ["test_pos_1", 1, 0],
        ],
    )
    _write_csv(
        factors_dir / "train_factors.csv",
        ["image_id", "original_height", "original_width"],
        [["img_pos_1", 768, 768], ["img_neg_1", 768, 768]],
    )
    _write_csv(
        factors_dir / "test_factors.csv",
        ["image_id", "original_height", "original_width"],
        [["test_pos_1", 768, 768]],
    )

    return {
        "img_dir": img_dir,
        "ann_dir": ann_dir,
        "factors_dir": factors_dir,
        "train_384": train_384,
        "test_384": test_384,
    }


def test_pilot_directory_mode_and_overlays(tmp_path: Path) -> None:
    paths = _setup_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "qa_dir"

    rc = qa_k384.main(
        [
            "--images-dir",
            str(paths["img_dir"]),
            "--train-384",
            str(paths["train_384"]),
            "--test-384",
            str(paths["test_384"]),
            "--orig-annotations-dir",
            str(paths["ann_dir"]),
            "--factors-dir",
            str(paths["factors_dir"]),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    report = json.loads((out_dir / "k384_qa_report.json").read_text(encoding="utf-8"))
    assert (out_dir / "k384_qa_summary.md").exists()

    train_split = report["splits"]["train"]
    assert train_split["image_qa"]["checked_count"] == 2
    assert train_split["image_qa"]["decoded_ok_count"] == 2
    assert train_split["image_qa"]["corrupt_count"] == 0
    assert train_split["image_qa"]["dimension_mismatch_count"] == 0
    assert train_split["box_qa"]["valid_boxes"] == 2
    assert (
        train_split["box_qa"]["rescaling_consistency"]["max_abs_diff_unclipped"] == 0.0
    )
    assert len(train_split["overlay_files"]) == 1
    overlay_path = Path(train_split["overlay_files"][0])
    assert overlay_path.exists()
    with Image.open(overlay_path) as ov:
        assert ov.width > 384 and ov.height > 384

    test_split = report["splits"]["test"]
    assert test_split["image_qa"]["decoded_ok_count"] == 1
    assert len(test_split["overlay_files"]) == 1
    assert Path(test_split["overlay_files"][0]).exists()


def test_zip_mode_with_nested_paths_matches_dir_mode(tmp_path: Path) -> None:
    paths = _setup_synthetic_dataset(tmp_path)
    zip_path = tmp_path / "k384_nested.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(
            paths["img_dir"] / "train" / "img_pos_1.png",
            arcname="train_png_384/train_png_384/img_pos_1.png",
        )
        zf.write(
            paths["img_dir"] / "train" / "img_neg_1.png",
            arcname="train_png_384/train_png_384/img_neg_1.png",
        )
        zf.write(
            paths["img_dir"] / "test" / "test_pos_1.png",
            arcname="test_png_384/test_png_384/test_pos_1.png",
        )

    out_dir = tmp_path / "qa_zip"
    out_zip = tmp_path / "qa_zip_only"
    qa_k384.main(
        [
            "--images-dir",
            str(paths["img_dir"]),
            "--train-384",
            str(paths["train_384"]),
            "--test-384",
            str(paths["test_384"]),
            "--orig-annotations-dir",
            str(paths["ann_dir"]),
            "--factors-dir",
            str(paths["factors_dir"]),
            "--output-dir",
            str(out_dir),
        ]
    )
    rc = qa_k384.main(
        [
            "--images-zip",
            str(zip_path),
            "--train-384",
            str(paths["train_384"]),
            "--test-384",
            str(paths["test_384"]),
            "--orig-annotations-dir",
            str(paths["ann_dir"]),
            "--factors-dir",
            str(paths["factors_dir"]),
            "--output-dir",
            str(out_zip),
        ]
    )
    assert rc == 0

    rep_dir = json.loads((out_dir / "k384_qa_report.json").read_text(encoding="utf-8"))
    rep_zip = json.loads((out_zip / "k384_qa_report.json").read_text(encoding="utf-8"))
    for split in ("train", "test"):
        assert rep_zip["splits"][split]["image_qa"] == {
            **rep_dir["splits"][split]["image_qa"],
            "corrupt_images": rep_zip["splits"][split]["image_qa"]["corrupt_images"],
        }
        assert (
            rep_zip["splits"][split]["image_qa"]["intensity_summary"]
            == rep_dir["splits"][split]["image_qa"]["intensity_summary"]
        )
        assert rep_zip["splits"][split]["box_qa"] == rep_dir["splits"][split]["box_qa"]
        assert len(rep_zip["splits"][split]["overlay_files"]) == 1
        assert Path(rep_zip["splits"][split]["overlay_files"][0]).exists()


def test_anomaly_detection_corrupt_wrong_dim_blank_and_bad_boxes(
    tmp_path: Path,
) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    (img_dir / "img_corrupt.png").write_bytes(b"not-a-valid-png-header")
    _make_gradient_png(img_dir / "img_256.png", size=(256, 256), seed=10)
    _make_blank_png(img_dir / "img_blank.png", size=(384, 384), value=120)

    train_384 = tmp_path / "train_384.csv"
    test_384 = tmp_path / "test_384.csv"
    _write_csv(
        train_384,
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["img_corrupt", "R1", "Rib fracture", 10.0, 10.0, 50.0, 50.0],
            ["img_256", "R1", "Other lesion", 10.0, 10.0, 300.0, 100.0],
            ["img_blank", "R2", "Other lesion", 100.0, 50.0, 100.0, 90.0],
            ["img_blank", "R3", "Other lesion", -5.0, 10.0, 20.0, 30.0],
        ],
    )
    _write_csv(
        test_384, ["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"], []
    )

    out_dir = tmp_path / "qa_anom"
    rc = qa_k384.main(
        [
            "--images-dir",
            str(img_dir),
            "--train-384",
            str(train_384),
            "--test-384",
            str(test_384),
            "--orig-annotations-dir",
            str(tmp_path / "no_orig"),
            "--factors-dir",
            str(tmp_path / "no_factors"),
            "--output-dir",
            str(out_dir),
            "--split-scope",
            "train",
        ]
    )
    assert rc == 0

    report = json.loads((out_dir / "k384_qa_report.json").read_text(encoding="utf-8"))
    img_qa = report["splits"]["train"]["image_qa"]
    assert img_qa["checked_count"] == 3
    assert img_qa["decoded_ok_count"] == 2
    assert img_qa["corrupt_count"] == 1
    assert img_qa["corrupt_images"][0]["image_id"] == "img_corrupt"
    assert img_qa["dimension_mismatch_count"] == 1
    assert img_qa["dimension_mismatches"][0]["image_id"] == "img_256"
    assert img_qa["blank_or_constant_count"] == 1
    assert img_qa["blank_or_constant_images"][0]["image_id"] == "img_blank"

    anom = report["splits"]["train"]["box_qa"]["anomaly_counts"]
    assert anom["exceeds_bounds"] == 1
    assert anom["inverted_or_zero_area"] == 1
    assert anom["negative_coord"] == 1


def test_exclusion_and_original_csv_reconciliation(tmp_path: Path) -> None:
    paths = _setup_synthetic_dataset(tmp_path)
    # Add an excluded image and a negative-coord image in original annotations
    orig_train = paths["ann_dir"] / "annotations_train.csv"
    _write_csv(
        orig_train,
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["img_pos_1", "R8", "Rib fracture", 96.0, 192.0, 288.0, 384.0],
            ["img_pos_1", "R9", "Rib fracture", 104.0, 200.0, 280.0, 376.0],
            ["img_neg_1", "R2", "No finding", "", "", "", ""],
            ["img_quarantined", "R4", "Other lesion", -10.0, 20.0, 100.0, 100.0],
            ["img_missing_local", "R5", "Rib fracture", 40.0, 40.0, 120.0, 120.0],
        ],
    )
    _write_csv(
        paths["train_384"],
        ["image_id", "rad_id", "class_name", "x_min", "y_min", "x_max", "y_max"],
        [
            ["img_pos_1", "R8", "Rib fracture", 48.0, 96.0, 144.0, 192.0],
            ["img_pos_1", "R9", "Rib fracture", 52.0, 100.0, 140.0, 188.0],
            ["img_neg_1", "R2", "No finding", "", "", "", ""],
            ["img_missing_local", "R5", "Rib fracture", 20.0, 20.0, 60.0, 60.0],
        ],
    )

    out_dir = tmp_path / "qa_excl"
    rc = qa_k384.main(
        [
            "--images-dir",
            str(paths["img_dir"]),
            "--train-384",
            str(paths["train_384"]),
            "--test-384",
            str(paths["test_384"]),
            "--orig-annotations-dir",
            str(paths["ann_dir"]),
            "--factors-dir",
            str(paths["factors_dir"]),
            "--output-dir",
            str(out_dir),
            "--split-scope",
            "train",
        ]
    )
    assert rc == 0

    report = json.loads((out_dir / "k384_qa_report.json").read_text(encoding="utf-8"))
    excl = report["splits"]["train"]["exclusions"]
    assert excl["found_in_source_count"] == 2
    assert excl["missing_from_source_count"] == 1
    assert excl["missing_from_source_sample"] == ["img_missing_local"]
    assert excl["rib_fracture_found_in_source_count"] == 1
    assert excl["rib_fracture_missing_from_source_count"] == 1
    assert excl["excluded_image_count_vs_orig"] == 1
    assert excl["excluded_images_sample"] == ["img_quarantined"]
    assert excl["orig_negative_coord_rows"] == 1
    assert excl["orig_negative_coord_images"] == ["img_quarantined"]
    assert excl["orig_negative_coord_images_retained_in_384"] == []


def test_missing_zip_handling_with_and_without_dir(tmp_path: Path, capsys) -> None:
    paths = _setup_synthetic_dataset(tmp_path)
    missing_zip = tmp_path / "does_not_exist.zip"

    # Case 1: --images-dir exists while --images-zip does not exist yet -> exits 0 cleanly
    out_both = tmp_path / "qa_both"
    rc_both = qa_k384.main(
        [
            "--images-dir",
            str(paths["img_dir"]),
            "--images-zip",
            str(missing_zip),
            "--train-384",
            str(paths["train_384"]),
            "--test-384",
            str(paths["test_384"]),
            "--orig-annotations-dir",
            str(paths["ann_dir"]),
            "--output-dir",
            str(out_both),
        ]
    )
    assert rc_both == 0
    rep_both = json.loads(
        (out_both / "k384_qa_report.json").read_text(encoding="utf-8")
    )
    assert rep_both["sources"]["images_dir"]["status"] == "ok"
    assert rep_both["sources"]["images_zip"]["status"] == "missing"

    # Case 2: Only missing --images-zip provided -> exits 2 cleanly with stderr error & JSON report
    out_only_missing = tmp_path / "qa_missing_zip"
    rc_missing = qa_k384.main(
        [
            "--images-zip",
            str(missing_zip),
            "--train-384",
            str(paths["train_384"]),
            "--test-384",
            str(paths["test_384"]),
            "--orig-annotations-dir",
            str(paths["ann_dir"]),
            "--output-dir",
            str(out_only_missing),
        ]
    )
    assert rc_missing == 2
    captured = capsys.readouterr()
    assert "images_zip" in captured.err
    rep_missing = json.loads(
        (out_only_missing / "k384_qa_report.json").read_text(encoding="utf-8")
    )
    assert rep_missing["sources"]["images_zip"]["status"] == "missing"
