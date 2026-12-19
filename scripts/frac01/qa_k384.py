"""Standalone quality-assurance CLI for VinDr-CXR 384x384 PNG datasets.

Supports validating images from a directory (--images-dir) and/or a ZIP archive
(--images-zip), checking image integrity, dimensions/modes, intensity statistics,
bounding-box bounds & rescaling consistency against original VinDr-CXR CSVs,
rendering contact-sheet overlays for 'Rib fracture' positives, and producing
JSON + Markdown QA reports.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

READER_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 69, 58),
    (0, 229, 255),
    (255, 214, 10),
    (50, 215, 75),
    (255, 159, 10),
    (191, 90, 242),
)


@dataclass(frozen=True)
class ImageEntry:
    """Reference to an image discovered in a local directory or ZIP archive."""

    image_id: str
    source_kind: str
    source_path: str
    member_name: str | None = None


@dataclass(frozen=True)
class CsvAnnotationDataset:
    """Loaded annotation CSV rows and derived summaries for one split."""

    split: str
    path: str
    fieldnames: list[str]
    rows: list[dict[str, str]]
    unique_image_ids: set[str]
    image_to_rows: dict[str, list[tuple[int, dict[str, str]]]]
    rib_fracture_image_ids: set[str]
    rib_fracture_box_count: int


def _load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def load_annotation_csv(path: Path, split: str) -> CsvAnnotationDataset:
    """Load an annotation CSV (train_384, test_384, or original annotations)."""
    fieldnames, rows = _load_csv(path)
    image_to_rows: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    unique_ids: set[str] = set()
    rib_ids: set[str] = set()
    rib_boxes = 0
    for row_num, row in enumerate(rows, start=2):
        img_id = row["image_id"].strip()
        unique_ids.add(img_id)
        image_to_rows[img_id].append((row_num, row))
        if row.get("class_name") == "Rib fracture":
            rib_ids.add(img_id)
            if _has_any_coord(row):
                rib_boxes += 1
    return CsvAnnotationDataset(
        split=split,
        path=str(path),
        fieldnames=fieldnames,
        rows=rows,
        unique_image_ids=unique_ids,
        image_to_rows=dict(image_to_rows),
        rib_fracture_image_ids=rib_ids,
        rib_fracture_box_count=rib_boxes,
    )


def load_factors_csv(path: Path | None) -> dict[str, tuple[float, float]]:
    """Load original_width/original_height mapping from a factors CSV if present."""
    if path is None or not path.exists():
        return {}
    fieldnames, rows = _load_csv(path)
    if "original_width" not in fieldnames or "original_height" not in fieldnames:
        return {}
    dims: dict[str, tuple[float, float]] = {}
    for row in rows:
        img_id = row.get("image_id", "").strip()
        if not img_id:
            continue
        try:
            ow = float(row["original_width"])
            oh = float(row["original_height"])
        except (TypeError, ValueError):
            continue
        if math.isfinite(ow) and math.isfinite(oh) and ow > 0 and oh > 0:
            dims[img_id] = (ow, oh)
    return dims


def _has_any_coord(row: dict[str, str]) -> bool:
    return any(
        (row.get(col) or "").strip() != ""
        for col in ("x_min", "y_min", "x_max", "y_max")
    )


def _has_all_coords(row: dict[str, str]) -> bool:
    return all(
        (row.get(col) or "").strip() != ""
        for col in ("x_min", "y_min", "x_max", "y_max")
    )


def _parse_box(row: dict[str, str]) -> tuple[float, float, float, float] | None:
    if not _has_all_coords(row):
        return None
    try:
        coords = (
            float(row["x_min"]),
            float(row["y_min"]),
            float(row["x_max"]),
            float(row["y_max"]),
        )
    except ValueError:
        return None
    return coords


def _select_preferred_entry(
    entries: list[ImageEntry], split_hint: str | None
) -> ImageEntry:
    if len(entries) == 1 or not split_hint:
        return entries[0]
    hint = split_hint.lower()
    for entry in entries:
        target = (entry.member_name or entry.source_path).lower()
        if hint in target:
            return entry
    return entries[0]


def discover_images(
    images_dir: Path | None,
    images_zip: Path | None,
) -> tuple[
    dict[str, list[ImageEntry]],
    zipfile.ZipFile | None,
    dict[str, Any],
]:
    """Index PNG images from --images-dir and/or --images-zip without failing on partial/missing sources."""
    index: dict[str, list[ImageEntry]] = defaultdict(list)
    zf_handle: zipfile.ZipFile | None = None
    source_status: dict[str, Any] = {
        "images_dir": None,
        "images_zip": None,
        "usable_sources": 0,
        "duplicate_image_ids": [],
    }

    if images_dir is not None:
        if not images_dir.exists():
            source_status["images_dir"] = {
                "path": str(images_dir),
                "status": "missing",
                "png_count": 0,
                "error": f"Directory does not exist: {images_dir}",
            }
        elif not images_dir.is_dir():
            source_status["images_dir"] = {
                "path": str(images_dir),
                "status": "invalid",
                "png_count": 0,
                "error": f"Path is not a directory: {images_dir}",
            }
        else:
            png_files = sorted(
                p
                for p in images_dir.rglob("*")
                if p.is_file() and p.suffix.lower() == ".png"
            )
            for p in png_files:
                index[p.stem].append(
                    ImageEntry(
                        image_id=p.stem,
                        source_kind="dir",
                        source_path=str(p),
                    )
                )
            source_status["images_dir"] = {
                "path": str(images_dir),
                "status": "ok",
                "png_count": len(png_files),
                "error": None,
            }
            source_status["usable_sources"] += 1

    if images_zip is not None:
        if not images_zip.exists():
            source_status["images_zip"] = {
                "path": str(images_zip),
                "status": "missing",
                "png_count": 0,
                "error": f"ZIP archive does not exist: {images_zip}",
            }
        elif not images_zip.is_file():
            source_status["images_zip"] = {
                "path": str(images_zip),
                "status": "invalid",
                "png_count": 0,
                "error": f"ZIP path is not a file: {images_zip}",
            }
        else:
            try:
                zf_handle = zipfile.ZipFile(images_zip, "r")
                members = sorted(
                    info.filename
                    for info in zf_handle.infolist()
                    if not info.is_dir() and info.filename.lower().endswith(".png")
                )
                for member in members:
                    stem = Path(member).stem
                    index[stem].append(
                        ImageEntry(
                            image_id=stem,
                            source_kind="zip",
                            source_path=f"{images_zip}!{member}",
                            member_name=member,
                        )
                    )
                source_status["images_zip"] = {
                    "path": str(images_zip),
                    "status": "ok",
                    "png_count": len(members),
                    "error": None,
                }
                source_status["usable_sources"] += 1
            except (zipfile.BadZipFile, OSError, EOFError) as exc:
                if zf_handle is not None:
                    zf_handle.close()
                    zf_handle = None
                source_status["images_zip"] = {
                    "path": str(images_zip),
                    "status": "corrupt_or_partial_zip",
                    "png_count": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                }

    dups = [
        {
            "image_id": img_id,
            "count": len(entries),
            "paths": [e.source_path for e in entries],
        }
        for img_id, entries in sorted(index.items())
        if len(entries) > 1
    ]
    source_status["duplicate_image_ids"] = dups
    return dict(index), zf_handle, source_status


def _read_entry_bytes(entry: ImageEntry, zf_handle: zipfile.ZipFile | None) -> bytes:
    if entry.source_kind == "dir":
        return Path(entry.source_path).read_bytes()
    if zf_handle is None or entry.member_name is None:
        raise RuntimeError(f"ZIP handle missing for {entry.source_path}")
    return zf_handle.read(entry.member_name)


def _decode_and_inspect_image(
    entry: ImageEntry,
    zf_handle: zipfile.ZipFile | None,
    expected_size: int,
) -> dict[str, Any]:
    """Verify PNG structure, perform full pixel decode, and extract geometry & intensity stats."""
    try:
        raw = _read_entry_bytes(entry, zf_handle)
        with Image.open(io.BytesIO(raw)) as verify_img:
            verify_img.verify()
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            width, height = img.size
            mode = img.mode
            arr = np.asarray(img)
    except Exception as exc:  # noqa: BLE001
        return {
            "image_id": entry.image_id,
            "source_path": entry.source_path,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    arr_f = arr.astype(np.float64, copy=False)
    min_val = float(np.min(arr_f))
    max_val = float(np.max(arr_f))
    mean_val = float(np.mean(arr_f))
    std_val = float(np.std(arr_f))
    p1, p50, p99 = (float(v) for v in np.percentile(arr_f, [1.0, 50.0, 99.0]))

    dtype_max = 255.0
    if np.issubdtype(arr.dtype, np.integer):
        dtype_max = float(np.iinfo(arr.dtype).max)
    elif max_val <= 1.0:
        dtype_max = 1.0

    is_blank = (max_val == min_val) or (std_val <= 1e-6)
    norm_range = (p99 - p1) / dtype_max if dtype_max > 0 else 0.0
    is_low_dynamic_range = (not is_blank) and (norm_range < 0.03)
    zero_frac = float(np.mean(arr_f == 0.0))
    sat_frac = float(np.mean(arr_f >= dtype_max)) if dtype_max > 0 else 0.0
    is_saturated = (not is_blank) and (zero_frac > 0.95 or sat_frac > 0.50)

    dim_mismatch = (width != expected_size) or (height != expected_size)
    channels = int(arr.shape[2]) if arr.ndim == 3 else 1

    return {
        "image_id": entry.image_id,
        "source_path": entry.source_path,
        "ok": True,
        "width": int(width),
        "height": int(height),
        "mode": mode,
        "channels": channels,
        "dtype": str(arr.dtype),
        "dim_mismatch": dim_mismatch,
        "stats": {
            "min": min_val,
            "max": max_val,
            "mean": mean_val,
            "std": std_val,
            "p1": p1,
            "p50": p50,
            "p99": p99,
            "zero_fraction": zero_frac,
            "saturated_fraction": sat_frac,
        },
        "anomalies": {
            "blank_or_constant": is_blank,
            "low_dynamic_range": is_low_dynamic_range,
            "saturated": is_saturated,
        },
    }


def _summarize_image_checks(
    records: list[dict[str, Any]],
    expected_size: int,
) -> dict[str, Any]:
    corrupt = [
        {
            "image_id": r["image_id"],
            "source_path": r["source_path"],
            "error": r["error"],
        }
        for r in records
        if not r["ok"]
    ]
    valid = [r for r in records if r["ok"]]
    mode_counts = Counter(r["mode"] for r in valid)
    channel_counts = Counter(str(r["channels"]) for r in valid)
    dim_mismatches = [
        {
            "image_id": r["image_id"],
            "source_path": r["source_path"],
            "width": r["width"],
            "height": r["height"],
            "expected": f"{expected_size}x{expected_size}",
            "mode": r["mode"],
        }
        for r in valid
        if r["dim_mismatch"]
    ]
    blank_images = [
        {"image_id": r["image_id"], "source_path": r["source_path"], **r["stats"]}
        for r in valid
        if r["anomalies"]["blank_or_constant"]
    ]
    low_dr_images = [
        {"image_id": r["image_id"], "source_path": r["source_path"], **r["stats"]}
        for r in valid
        if r["anomalies"]["low_dynamic_range"]
    ]
    saturated_images = [
        {"image_id": r["image_id"], "source_path": r["source_path"], **r["stats"]}
        for r in valid
        if r["anomalies"]["saturated"]
    ]

    if valid:
        mins = [r["stats"]["min"] for r in valid]
        maxs = [r["stats"]["max"] for r in valid]
        means = [r["stats"]["mean"] for r in valid]
        stds = [r["stats"]["std"] for r in valid]
        p1s = [r["stats"]["p1"] for r in valid]
        p50s = [r["stats"]["p50"] for r in valid]
        p99s = [r["stats"]["p99"] for r in valid]
        intensity_summary: dict[str, Any] = {
            "count": len(valid),
            "global_min": float(min(mins)),
            "global_max": float(max(maxs)),
            "mean_of_means": float(np.mean(means)),
            "std_of_means": float(np.std(means)),
            "mean_of_stds": float(np.mean(stds)),
            "mean_p1": float(np.mean(p1s)),
            "mean_p50": float(np.mean(p50s)),
            "mean_p99": float(np.mean(p99s)),
        }
    else:
        intensity_summary = {"count": 0}

    return {
        "checked_count": len(records),
        "decoded_ok_count": len(valid),
        "corrupt_count": len(corrupt),
        "corrupt_images": corrupt,
        "mode_counts": dict(sorted(mode_counts.items())),
        "channel_counts": dict(sorted(channel_counts.items())),
        "dimension_mismatch_count": len(dim_mismatches),
        "dimension_mismatches": dim_mismatches,
        "intensity_summary": intensity_summary,
        "blank_or_constant_count": len(blank_images),
        "blank_or_constant_images": blank_images,
        "low_dynamic_range_count": len(low_dr_images),
        "low_dynamic_range_images": low_dr_images,
        "saturated_count": len(saturated_images),
        "saturated_images": saturated_images,
    }


def _extract_row_declared_dims(row: dict[str, str]) -> tuple[int, int] | None:
    for w_col, h_col in (
        ("width", "height"),
        ("img_width", "img_height"),
        ("target_width", "target_height"),
    ):
        if row.get(w_col) and row.get(h_col):
            try:
                return int(float(row[w_col])), int(float(row[h_col]))
            except ValueError:
                return None
    return None


def validate_boxes_and_rescaling(
    csv_ds: CsvAnnotationDataset,
    orig_ds: CsvAnnotationDataset | None,
    decoded_dims: dict[str, tuple[int, int]],
    factors: dict[str, tuple[float, float]],
    expected_size: int,
) -> dict[str, Any]:
    """Validate bounding-box bounds/geometry and cross-check rescaling against original CSVs."""
    total_rows = len(csv_ds.rows)
    box_rows = 0
    empty_box_rows = 0
    valid_boxes = 0
    csv_declared_dim_mismatches: list[dict[str, Any]] = []
    anomalies: dict[str, list[dict[str, Any]]] = {
        "partial_coords": [],
        "non_finite": [],
        "negative_coord": [],
        "exceeds_bounds": [],
        "inverted_or_zero_area": [],
        "unexpected_empty_box_class": [],
        "unexpected_box_on_no_finding": [],
    }
    class_box_counts: Counter[str] = Counter()

    for row_num, row in enumerate(csv_ds.rows, start=2):
        img_id = row["image_id"].strip()
        cls_name = row.get("class_name", "").strip()
        declared = _extract_row_declared_dims(row)
        if declared is not None:
            dw, dh = declared
            if dw != expected_size or dh != expected_size:
                csv_declared_dim_mismatches.append(
                    {
                        "row": row_num,
                        "image_id": img_id,
                        "declared_width": dw,
                        "declared_height": dh,
                    }
                )
            if img_id in decoded_dims and decoded_dims[img_id] != (dw, dh):
                csv_declared_dim_mismatches.append(
                    {
                        "row": row_num,
                        "image_id": img_id,
                        "declared_width": dw,
                        "declared_height": dh,
                        "actual_width": decoded_dims[img_id][0],
                        "actual_height": decoded_dims[img_id][1],
                    }
                )

        if not _has_any_coord(row):
            empty_box_rows += 1
            if cls_name != "No finding":
                anomalies["unexpected_empty_box_class"].append(
                    {"row": row_num, "image_id": img_id, "class_name": cls_name}
                )
            continue

        if not _has_all_coords(row):
            box_rows += 1
            anomalies["partial_coords"].append(
                {
                    "row": row_num,
                    "image_id": img_id,
                    "class_name": cls_name,
                    "coords": [
                        row.get(c) for c in ("x_min", "y_min", "x_max", "y_max")
                    ],
                }
            )
            continue

        box_rows += 1
        class_box_counts[cls_name] += 1
        if cls_name == "No finding":
            anomalies["unexpected_box_on_no_finding"].append(
                {"row": row_num, "image_id": img_id, "class_name": cls_name}
            )

        parsed = _parse_box(row)
        if parsed is None or not all(math.isfinite(v) for v in parsed):
            anomalies["non_finite"].append(
                {
                    "row": row_num,
                    "image_id": img_id,
                    "class_name": cls_name,
                    "coords": [
                        row.get(c) for c in ("x_min", "y_min", "x_max", "y_max")
                    ],
                }
            )
            continue

        x0, y0, x1, y1 = parsed
        bound_w, bound_h = decoded_dims.get(img_id, (expected_size, expected_size))
        row_invalid = False

        if min(x0, y0, x1, y1) < 0.0:
            row_invalid = True
            anomalies["negative_coord"].append(
                {
                    "row": row_num,
                    "image_id": img_id,
                    "rad_id": row.get("rad_id"),
                    "class_name": cls_name,
                    "box": [x0, y0, x1, y1],
                }
            )
        if x1 > bound_w or y1 > bound_h or x0 > bound_w or y0 > bound_h:
            row_invalid = True
            anomalies["exceeds_bounds"].append(
                {
                    "row": row_num,
                    "image_id": img_id,
                    "rad_id": row.get("rad_id"),
                    "class_name": cls_name,
                    "box": [x0, y0, x1, y1],
                    "bounds": [bound_w, bound_h],
                }
            )
        if x1 <= x0 or y1 <= y0:
            row_invalid = True
            anomalies["inverted_or_zero_area"].append(
                {
                    "row": row_num,
                    "image_id": img_id,
                    "rad_id": row.get("rad_id"),
                    "class_name": cls_name,
                    "box": [x0, y0, x1, y1],
                }
            )
        if not row_invalid:
            valid_boxes += 1

    rescaling_check: dict[str, Any] = {"available": False}
    if orig_ds is not None:
        rescaling_check = _cross_check_against_original(
            csv_ds=csv_ds,
            orig_ds=orig_ds,
            factors=factors,
            expected_size=expected_size,
        )

    return {
        "split": csv_ds.split,
        "total_rows": total_rows,
        "unique_image_ids": len(csv_ds.unique_image_ids),
        "box_rows": box_rows,
        "empty_box_rows": empty_box_rows,
        "valid_boxes": valid_boxes,
        "rib_fracture_boxes": class_box_counts.get("Rib fracture", 0),
        "rib_fracture_images": len(csv_ds.rib_fracture_image_ids),
        "clavicle_fracture_boxes": class_box_counts.get("Clavicle fracture", 0),
        "csv_declared_dim_mismatch_count": len(csv_declared_dim_mismatches),
        "csv_declared_dim_mismatches": csv_declared_dim_mismatches[:25],
        "anomaly_counts": {k: len(v) for k, v in anomalies.items()},
        "anomalies": {k: v[:50] for k, v in anomalies.items()},
        "rescaling_consistency": rescaling_check,
    }


def _cross_check_against_original(
    csv_ds: CsvAnnotationDataset,
    orig_ds: CsvAnnotationDataset,
    factors: dict[str, tuple[float, float]],
    expected_size: int,
) -> dict[str, Any]:
    """Compare row/class counts and rescaled coordinates against original VinDr annotations."""
    orig_by_key: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in orig_ds.rows:
        key = (
            row["image_id"].strip(),
            (row.get("rad_id") or "").strip(),
            row.get("class_name", "").strip(),
        )
        orig_by_key[key].append(row)

    new_by_key: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in csv_ds.rows:
        key = (
            row["image_id"].strip(),
            (row.get("rad_id") or "").strip(),
            row.get("class_name", "").strip(),
        )
        new_by_key[key].append(row)

    matched_keys = set(orig_by_key) & set(new_by_key)
    missing_keys = set(orig_by_key) - set(new_by_key)
    extra_keys = set(new_by_key) - set(orig_by_key)
    count_mismatches = [
        {
            "key": list(k),
            "orig_count": len(orig_by_key[k]),
            "csv384_count": len(new_by_key[k]),
        }
        for k in sorted(matched_keys)
        if len(orig_by_key[k]) != len(new_by_key[k])
    ]

    exact_unclipped_diffs: list[float] = []
    clipped_383_diffs: list[float] = []
    clipped_384_diffs: list[float] = []
    clamped_to_zero_rows = 0
    clamped_to_max_minus_1_rows = 0
    unmatched_factor_images = 0
    aspect_ratio_checks: list[float] = []
    rib_fracture_max_err = 0.0
    clavicle_fracture_max_err = 0.0
    large_scale_mismatches: list[dict[str, Any]] = []

    for key in sorted(matched_keys):
        orig_list = orig_by_key[key]
        new_list = new_by_key[key]
        if len(orig_list) != len(new_list):
            continue
        img_id, _, cls_name = key
        for ro, r3 in zip(orig_list, new_list):
            po = _parse_box(ro)
            p3 = _parse_box(r3)
            if po is None or p3 is None:
                continue
            ox0, oy0, ox1, oy1 = po
            cx0, cy0, cx1, cy1 = p3

            if img_id in factors:
                ow, oh = factors[img_id]
                ex0 = ox0 * expected_size / ow
                ey0 = oy0 * expected_size / oh
                ex1 = ox1 * expected_size / ow
                ey1 = oy1 * expected_size / oh

                if min(ex0, ey0, ex1, ey1) < 0.0:
                    clamped_to_zero_rows += 1
                if max(ex0, ey0, ex1, ey1) > float(expected_size - 1):
                    clamped_to_max_minus_1_rows += 1

                err_raw = max(
                    abs(cx0 - ex0), abs(cy0 - ey0), abs(cx1 - ex1), abs(cy1 - ey1)
                )
                exact_unclipped_diffs.append(err_raw)

                cap_m1 = float(expected_size - 1)
                err_c_m1 = max(
                    abs(cx0 - min(max(ex0, 0.0), cap_m1)),
                    abs(cy0 - min(max(ey0, 0.0), cap_m1)),
                    abs(cx1 - min(max(ex1, 0.0), cap_m1)),
                    abs(cy1 - min(max(ey1, 0.0), cap_m1)),
                )
                clipped_383_diffs.append(err_c_m1)

                cap_full = float(expected_size)
                err_c_full = max(
                    abs(cx0 - min(max(ex0, 0.0), cap_full)),
                    abs(cy0 - min(max(ey0, 0.0), cap_full)),
                    abs(cx1 - min(max(ex1, 0.0), cap_full)),
                    abs(cy1 - min(max(ey1, 0.0), cap_full)),
                )
                clipped_384_diffs.append(err_c_full)

                best_err = min(err_c_m1, err_c_full)
                if cls_name == "Rib fracture":
                    rib_fracture_max_err = max(rib_fracture_max_err, best_err)
                elif cls_name == "Clavicle fracture":
                    clavicle_fracture_max_err = max(clavicle_fracture_max_err, best_err)

                if best_err > 1e-2:
                    large_scale_mismatches.append(
                        {
                            "image_id": img_id,
                            "class_name": cls_name,
                            "orig_box": [ox0, oy0, ox1, oy1],
                            "csv384_box": [cx0, cy0, cx1, cy1],
                            "orig_dims": [ow, oh],
                            "min_abs_error": best_err,
                        }
                    )
            else:
                unmatched_factor_images += 1
                ow_box = ox1 - ox0
                oh_box = oy1 - oy0
                cw_box = cx1 - cx0
                ch_box = cy1 - cy0
                if ow_box > 1.0 and oh_box > 1.0 and cw_box > 0.0 and ch_box > 0.0:
                    sx = cw_box / ow_box
                    sy = ch_box / oh_box
                    aspect_ratio_checks.append(abs(sx - sy) / max(sx, sy, 1e-9))

    return {
        "available": True,
        "orig_row_count": len(orig_ds.rows),
        "csv384_row_count": len(csv_ds.rows),
        "missing_key_count": len(missing_keys),
        "extra_key_count": len(extra_keys),
        "key_count_mismatch_count": len(count_mismatches),
        "factors_available": len(factors) > 0,
        "boxes_checked_with_factors": len(exact_unclipped_diffs),
        "boxes_without_factors": unmatched_factor_images,
        "clamped_negative_orig_rows": clamped_to_zero_rows,
        "orig_exceeds_max_minus_1_rows": clamped_to_max_minus_1_rows,
        "max_abs_diff_unclipped": (
            float(max(exact_unclipped_diffs)) if exact_unclipped_diffs else None
        ),
        "max_abs_diff_clipped_to_size_minus_1": (
            float(max(clipped_383_diffs)) if clipped_383_diffs else None
        ),
        "max_abs_diff_clipped_to_size": (
            float(max(clipped_384_diffs)) if clipped_384_diffs else None
        ),
        "rib_fracture_max_abs_error": (
            float(rib_fracture_max_err) if exact_unclipped_diffs else None
        ),
        "clavicle_fracture_max_abs_error": (
            float(clavicle_fracture_max_err) if exact_unclipped_diffs else None
        ),
        "large_scale_mismatch_count": len(large_scale_mismatches),
        "large_scale_mismatches": large_scale_mismatches[:20],
        "fallback_aspect_diff_max": (
            float(max(aspect_ratio_checks)) if aspect_ratio_checks else None
        ),
    }


def compute_exclusions_summary(
    split_name: str,
    csv_ds: CsvAnnotationDataset,
    orig_ann: CsvAnnotationDataset | None,
    orig_labels_path: Path | None,
    image_index: dict[str, list[ImageEntry]],
    decoded_ok_ids: set[str],
) -> dict[str, Any]:
    """Reconcile 384 CSV against original annotations/image_labels and local image availability."""
    found_in_source = sorted(csv_ds.unique_image_ids & set(image_index))
    missing_from_source = sorted(csv_ds.unique_image_ids - set(image_index))
    rib_found = sorted(csv_ds.rib_fracture_image_ids & set(image_index))
    rib_missing = sorted(csv_ds.rib_fracture_image_ids - set(image_index))

    summary: dict[str, Any] = {
        "split": split_name,
        "csv384_unique_images": len(csv_ds.unique_image_ids),
        "csv384_rows": len(csv_ds.rows),
        "csv384_no_finding_rows": sum(
            1 for r in csv_ds.rows if r.get("class_name") == "No finding"
        ),
        "csv384_rib_fracture_images": len(csv_ds.rib_fracture_image_ids),
        "csv384_rib_fracture_boxes": csv_ds.rib_fracture_box_count,
        "found_in_source_count": len(found_in_source),
        "decoded_ok_count": len(csv_ds.unique_image_ids & decoded_ok_ids),
        "missing_from_source_count": len(missing_from_source),
        "missing_from_source_sample": missing_from_source[:20],
        "rib_fracture_found_in_source_count": len(rib_found),
        "rib_fracture_missing_from_source_count": len(rib_missing),
        "rib_fracture_missing_from_source_sample": rib_missing[:20],
    }

    if orig_ann is not None:
        excluded_imgs = sorted(orig_ann.unique_image_ids - csv_ds.unique_image_ids)
        extra_imgs = sorted(csv_ds.unique_image_ids - orig_ann.unique_image_ids)
        orig_neg_rows = 0
        orig_neg_imgs: set[str] = set()
        for row in orig_ann.rows:
            parsed = _parse_box(row)
            if parsed is not None and min(parsed) < 0.0:
                orig_neg_rows += 1
                orig_neg_imgs.add(row["image_id"].strip())
        summary.update(
            {
                "orig_annotations_unique_images": len(orig_ann.unique_image_ids),
                "orig_annotations_rows": len(orig_ann.rows),
                "orig_annotations_rib_fracture_images": len(
                    orig_ann.rib_fracture_image_ids
                ),
                "orig_annotations_rib_fracture_boxes": orig_ann.rib_fracture_box_count,
                "excluded_image_count_vs_orig": len(excluded_imgs),
                "excluded_images_sample": excluded_imgs[:20],
                "extra_image_count_vs_orig": len(extra_imgs),
                "excluded_row_count_vs_orig": len(orig_ann.rows) - len(csv_ds.rows),
                "orig_negative_coord_rows": orig_neg_rows,
                "orig_negative_coord_images": sorted(orig_neg_imgs),
                "orig_negative_coord_images_retained_in_384": sorted(
                    orig_neg_imgs & csv_ds.unique_image_ids
                ),
                "rib_fracture_image_retention_ratio": (
                    f"{len(csv_ds.rib_fracture_image_ids & orig_ann.rib_fracture_image_ids)}"
                    f"/{len(orig_ann.rib_fracture_image_ids)}"
                ),
                "rib_fracture_box_retention_ratio": (
                    f"{csv_ds.rib_fracture_box_count}/{orig_ann.rib_fracture_box_count}"
                ),
            }
        )

    if orig_labels_path is not None and orig_labels_path.exists():
        lbl_cols, lbl_rows = _load_csv(orig_labels_path)
        lbl_imgs = {r["image_id"].strip() for r in lbl_rows}
        rib_lbl_imgs = {
            r["image_id"].strip()
            for r in lbl_rows
            if "Rib fracture" in lbl_cols and float(r["Rib fracture"] or 0.0) == 1.0
        }
        summary.update(
            {
                "orig_image_labels_unique_images": len(lbl_imgs),
                "orig_image_labels_rib_fracture_images": len(rib_lbl_imgs),
                "missing_from_384_vs_image_labels": len(
                    lbl_imgs - csv_ds.unique_image_ids
                ),
            }
        )

    return summary


def _draw_text_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg_color: tuple[int, int, int],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 2
    draw.rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        fill=(18, 20, 26),
        outline=bg_color,
        width=1,
    )
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def render_rib_fracture_overlays(
    split: str,
    csv_ds: CsvAnnotationDataset,
    image_index: dict[str, list[ImageEntry]],
    zf_handle: zipfile.ZipFile | None,
    overlays_dir: Path,
    max_images: int | None,
    tiles_per_sheet: int = 6,
) -> list[str]:
    """Render contact-sheet PNG overlays for local 'Rib fracture' positive images."""
    candidate_ids = sorted(csv_ds.rib_fracture_image_ids & set(image_index))
    if max_images is not None and max_images >= 0:
        candidate_ids = candidate_ids[:max_images]
    if not candidate_ids:
        return []

    overlays_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    generated_files: list[str] = []

    cols = 3
    tile_pad = 12
    header_h = 40

    for sheet_idx, start in enumerate(
        range(0, len(candidate_ids), tiles_per_sheet), start=1
    ):
        batch_ids = candidate_ids[start : start + tiles_per_sheet]
        tiles: list[Image.Image] = []

        for img_id in batch_ids:
            entry = _select_preferred_entry(image_index[img_id], split)
            try:
                raw = _read_entry_bytes(entry, zf_handle)
                with Image.open(io.BytesIO(raw)) as src_img:
                    src_img.load()
                    w, h = src_img.size
                    rgb_img = src_img.convert("RGB")
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[WARN] Skipping unreadable overlay image {img_id}: {exc}",
                    file=sys.stderr,
                )
                continue

            rib_rows = [
                row
                for _, row in csv_ds.image_to_rows.get(img_id, [])
                if row.get("class_name") == "Rib fracture"
                and _parse_box(row) is not None
            ]
            readers = sorted(
                {
                    (row.get("rad_id") or "").strip()
                    for row in rib_rows
                    if (row.get("rad_id") or "").strip()
                }
            )
            reader_text = (
                f"{len(readers)} rdr ({','.join(readers[:3])}{'...' if len(readers) > 3 else ''})"
                if readers
                else "rdr: N/A"
            )

            tile_w = max(w, 384)
            tile = Image.new("RGB", (tile_w, h + header_h), color=(22, 25, 32))
            tile.paste(rgb_img, (0, header_h))
            draw = ImageDraw.Draw(tile)

            line1 = f"[{split}] {img_id[:16]}...  {w}x{h}"
            line2 = f"RibFx: {len(rib_rows)} boxes | {reader_text}"
            draw.text((6, 5), line1, fill=(235, 242, 255), font=font)
            draw.text((6, 21), line2, fill=(130, 225, 255), font=font)

            reader_color_map: dict[str, tuple[int, int, int]] = {}
            occupied_label_boxes: list[tuple[int, int, int, int]] = []

            for box_idx, row in enumerate(rib_rows, start=1):
                parsed = _parse_box(row)
                if parsed is None:
                    continue
                x0, y0, x1, y1 = parsed
                rad = (row.get("rad_id") or "").strip() or f"b{box_idx}"
                if rad not in reader_color_map:
                    reader_color_map[rad] = READER_PALETTE[
                        len(reader_color_map) % len(READER_PALETTE)
                    ]
                color = reader_color_map[rad]
                dx0 = max(0, min(tile_w - 1, round(x0)))
                dy0 = header_h + max(0, min(h - 1, round(y0)))
                dx1 = max(0, min(tile_w - 1, round(x1)))
                dy1 = header_h + max(0, min(h - 1, round(y1)))
                draw.rectangle([dx0, dy0, dx1, dy1], outline=color, width=2)

                label = (row.get("rad_id") or "").strip() or f"#{box_idx}"
                lx = max(2, min(tile_w - 42, dx0))
                ly = max(header_h + 2, dy0 - 14)
                for ox0, oy0, ox1, oy1 in occupied_label_boxes:
                    if not (lx + 36 < ox0 or lx > ox1 or ly + 12 < oy0 or ly > oy1):
                        ly = min(header_h + h - 14, oy1 + 3)
                _draw_text_badge(draw, lx, ly, label, color, font)
                occupied_label_boxes.append((lx, ly, lx + 36, ly + 12))

            tiles.append(tile)

        if not tiles:
            continue

        max_tw = max(t.width for t in tiles)
        max_th = max(t.height for t in tiles)
        rows_count = math.ceil(len(tiles) / cols)
        sheet_w = cols * max_tw + (cols + 1) * tile_pad
        sheet_h = rows_count * max_th + (rows_count + 1) * tile_pad
        sheet = Image.new("RGB", (sheet_w, sheet_h), color=(12, 14, 18))

        for idx, tile in enumerate(tiles):
            r_idx = idx // cols
            c_idx = idx % cols
            px = tile_pad + c_idx * (max_tw + tile_pad)
            py = tile_pad + r_idx * (max_th + tile_pad)
            sheet.paste(tile, (px, py))

        out_path = overlays_dir / f"{split}_rib_fracture_overlays_{sheet_idx:02d}.png"
        sheet.save(out_path, format="PNG")
        generated_files.append(str(out_path))

    return generated_files


def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Kaggle 384 VinDr-CXR Image & Annotation QA Summary",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Split Scope:** `{report['config']['split_scope']}`",
        f"- **Expected Dimensions:** `{report['config']['expected_size']}x{report['config']['expected_size']}`",
        "",
        "## 1. Input Sources",
    ]
    for key in ("images_dir", "images_zip"):
        src = report["sources"].get(key)
        if src is None:
            lines.append(f"- `{key}`: not provided")
        else:
            lines.append(
                f"- `{key}`: `{src['path']}` -> **{src['status']}** (`png_count={src['png_count']}`)"
                + (f" — `{src['error']}`" if src.get("error") else "")
            )
    lines.append(
        f"- Duplicate `image_id` entries across sources: `{len(report['sources']['duplicate_image_ids'])}`"
    )
    lines.append(
        f"- Unmatched extra PNGs not in scoped CSVs: `{len(report['unmatched_source_images'])}`"
    )
    lines.append("")

    for split, split_data in report["splits"].items():
        img_qa = split_data["image_qa"]
        box_qa = split_data["box_qa"]
        excl = split_data["exclusions"]
        resc = box_qa["rescaling_consistency"]
        lines.extend(
            [
                f"## 2. Split `{split}`",
                "",
                "### Image Integrity, Dimensions & Intensity",
                f"- Checked / Decoded OK / Corrupt: `{img_qa['checked_count']}` / `{img_qa['decoded_ok_count']}` / `{img_qa['corrupt_count']}`",
                f"- Modes: `{img_qa['mode_counts']}` | Dimension mismatches: `{img_qa['dimension_mismatch_count']}`",
                f"- Intensity anomalies (blank / low-DR / saturated): `{img_qa['blank_or_constant_count']}` / `{img_qa['low_dynamic_range_count']}` / `{img_qa['saturated_count']}`",
            ]
        )
        if img_qa["intensity_summary"].get("count", 0) > 0:
            isum = img_qa["intensity_summary"]
            lines.append(
                f"- Intensity summary (`n={isum['count']}`): `min={isum['global_min']:.1f}`, `max={isum['global_max']:.1f}`, "
                f"`mean_of_means={isum['mean_of_means']:.2f}`, `mean_of_stds={isum['mean_of_stds']:.2f}`, "
                f"`mean_p1={isum['mean_p1']:.2f}`, `mean_p50={isum['mean_p50']:.2f}`, `mean_p99={isum['mean_p99']:.2f}`"
            )

        lines.extend(
            [
                "",
                "### Bounding Boxes & Rescaling Consistency",
                f"- CSV rows / Unique images: `{box_qa['total_rows']}` / `{box_qa['unique_image_ids']}`",
                f"- Non-empty box rows / Valid boxes: `{box_qa['box_rows']}` / `{box_qa['valid_boxes']}`",
                f"- `'Rib fracture'` boxes / images: `{box_qa['rib_fracture_boxes']}` / `{box_qa['rib_fracture_images']}` | `'Clavicle fracture'` boxes: `{box_qa['clavicle_fracture_boxes']}`",
                f"- Box anomaly counts: `{box_qa['anomaly_counts']}`",
            ]
        )
        if resc.get("available"):
            lines.append(
                f"- Original CSV rescaling check: `missing_keys={resc['missing_key_count']}`, `extra_keys={resc['extra_key_count']}`, "
                f"`max_abs_diff_unclipped={resc['max_abs_diff_unclipped']}`, "
                f"`max_abs_diff_clipped_to_size_minus_1={resc['max_abs_diff_clipped_to_size_minus_1']}`, "
                f"`max_abs_diff_clipped_to_size={resc['max_abs_diff_clipped_to_size']}`, "
                f"`clamped_negative_orig_rows={resc['clamped_negative_orig_rows']}`"
            )

        lines.extend(
            [
                "",
                "### Exclusions & Source Reconciliation",
                f"- Local images found / missing: `{excl['found_in_source_count']}` / `{excl['missing_from_source_count']}`",
                f"- `'Rib fracture'` local images found / missing: `{excl['rib_fracture_found_in_source_count']}` / `{excl['rib_fracture_missing_from_source_count']}`",
            ]
        )
        if "orig_annotations_rows" in excl:
            lines.append(
                f"- vs Original annotations: `excluded_images={excl['excluded_image_count_vs_orig']}`, "
                f"`excluded_rows={excl['excluded_row_count_vs_orig']}`, "
                f"`orig_negative_coord_rows={excl['orig_negative_coord_rows']}` (`retained_images={len(excl['orig_negative_coord_images_retained_in_384'])}`), "
                f"`rib_fracture_retention={excl['rib_fracture_image_retention_ratio']}` imgs / `{excl['rib_fracture_box_retention_ratio']}` boxes"
            )
        lines.append(
            f"- Overlay sheets generated (`{len(split_data['overlay_files'])}`): `{split_data['overlay_files']}`"
        )
        lines.append("")

    return "\n".join(lines)


def run_qa(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Execute full QA pipeline and write JSON, Markdown, and overlay outputs."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = output_dir / "overlays"

    images_dir = Path(args.images_dir) if args.images_dir else None
    images_zip = Path(args.images_zip) if args.images_zip else None
    orig_dir = Path(args.orig_annotations_dir) if args.orig_annotations_dir else None
    factors_dir = Path(args.factors_dir) if args.factors_dir else None

    image_index, zf_handle, source_status = discover_images(images_dir, images_zip)

    try:
        splits_to_run = (
            ["train", "test"] if args.split_scope == "both" else [args.split_scope]
        )
        csv_paths = {"train": Path(args.train_384), "test": Path(args.test_384)}
        orig_ann_paths = {
            "train": orig_dir / "annotations_train.csv" if orig_dir else None,
            "test": orig_dir / "annotations_test.csv" if orig_dir else None,
        }
        orig_lbl_paths = {
            "train": orig_dir / "image_labels_train.csv" if orig_dir else None,
            "test": orig_dir / "image_labels_test.csv" if orig_dir else None,
        }
        factor_paths = {
            "train": factors_dir / "train_factors.csv" if factors_dir else None,
            "test": factors_dir / "test_factors.csv" if factors_dir else None,
        }

        scoped_csv_ids: set[str] = set()
        splits_report: dict[str, Any] = {}

        for split in splits_to_run:
            csv_ds = load_annotation_csv(csv_paths[split], split=split)
            scoped_csv_ids |= csv_ds.unique_image_ids

            orig_ann: CsvAnnotationDataset | None = None
            orig_p = orig_ann_paths[split]
            if orig_p is not None and orig_p.exists():
                orig_ann = load_annotation_csv(orig_p, split=split)

            factors = load_factors_csv(factor_paths[split])

            present_ids = sorted(csv_ds.unique_image_ids & set(image_index))
            image_records = [
                _decode_and_inspect_image(
                    _select_preferred_entry(image_index[img_id], split),
                    zf_handle,
                    expected_size=args.expected_size,
                )
                for img_id in present_ids
            ]
            image_qa = _summarize_image_checks(
                image_records, expected_size=args.expected_size
            )
            decoded_dims = {
                r["image_id"]: (r["width"], r["height"])
                for r in image_records
                if r["ok"]
            }
            decoded_ok_ids = set(decoded_dims)

            box_qa = validate_boxes_and_rescaling(
                csv_ds=csv_ds,
                orig_ds=orig_ann,
                decoded_dims=decoded_dims,
                factors=factors,
                expected_size=args.expected_size,
            )
            exclusions = compute_exclusions_summary(
                split_name=split,
                csv_ds=csv_ds,
                orig_ann=orig_ann,
                orig_labels_path=orig_lbl_paths[split],
                image_index=image_index,
                decoded_ok_ids=decoded_ok_ids,
            )

            max_overlays = None if args.all_positives else args.max_overlay_images
            overlay_files = render_rib_fracture_overlays(
                split=split,
                csv_ds=csv_ds,
                image_index=image_index,
                zf_handle=zf_handle,
                overlays_dir=overlays_dir,
                max_images=max_overlays,
            )

            splits_report[split] = {
                "csv_path": csv_ds.path,
                "image_qa": image_qa,
                "box_qa": box_qa,
                "exclusions": exclusions,
                "overlay_files": overlay_files,
            }

        unmatched_source_images = sorted(set(image_index) - scoped_csv_ids)
        report: dict[str, Any] = {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "config": {
                "split_scope": args.split_scope,
                "expected_size": args.expected_size,
                "max_overlay_images": None
                if args.all_positives
                else args.max_overlay_images,
                "all_positives": args.all_positives,
                "train_384": str(args.train_384),
                "test_384": str(args.test_384),
                "orig_annotations_dir": str(args.orig_annotations_dir),
                "factors_dir": str(args.factors_dir) if args.factors_dir else None,
            },
            "sources": source_status,
            "unmatched_source_images": unmatched_source_images[:100],
            "unmatched_source_image_count": len(unmatched_source_images),
            "splits": splits_report,
        }

        report_json_path = output_dir / "k384_qa_report.json"
        report_md_path = output_dir / "k384_qa_summary.md"
        report_json_path.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        report_md_path.write_text(
            _render_markdown_summary(report) + "\n", encoding="utf-8"
        )

        requested_source_count = int(images_dir is not None) + int(
            images_zip is not None
        )
        exit_code = 0
        if (
            requested_source_count > 0
            and source_status["usable_sources"] == 0
            and not args.allow_missing_sources
        ):
            exit_code = 2

        return report, exit_code
    finally:
        if zf_handle is not None:
            zf_handle.close()


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run QA checks on Kaggle 384x384 VinDr-CXR PNGs and rescaled CSVs."
    )
    parser.add_argument(
        "--images-zip",
        type=str,
        default=None,
        help="Path to ZIP archive containing <image_id>.png files (e.g. data/vindr-cxr/k384.zip).",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=None,
        help="Path to directory containing <image_id>.png files (e.g. data/vindr-cxr/sample).",
    )
    parser.add_argument(
        "--train-384",
        type=str,
        default="outputs/vindr_review/train_384.csv",
        help="Path to train_384.csv.",
    )
    parser.add_argument(
        "--test-384",
        type=str,
        default="outputs/vindr_review/test_384.csv",
        help="Path to test_384.csv.",
    )
    parser.add_argument(
        "--orig-annotations-dir",
        type=str,
        default="data/vindr-cxr/annotations",
        help="Directory with annotations_{train,test}.csv and image_labels_{train,test}.csv.",
    )
    parser.add_argument(
        "--factors-dir",
        type=str,
        default="outputs/vindr_review",
        help="Optional directory with {train,test}_factors.csv for exact scale verification.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/k384_review",
        help="Output directory for k384_qa_report.json, k384_qa_summary.md, and overlays/.",
    )
    parser.add_argument(
        "--expected-size",
        type=int,
        default=384,
        help="Expected square image width/height in pixels (default: 384).",
    )
    parser.add_argument(
        "--max-overlay-images",
        type=int,
        default=36,
        help="Maximum number of local 'Rib fracture' positive images per split to render in overlays.",
    )
    parser.add_argument(
        "--all-positives",
        action="store_true",
        help="Render all local 'Rib fracture' positive images in overlay sheets (overrides --max-overlay-images).",
    )
    parser.add_argument(
        "--split-scope",
        choices=("train", "test", "both"),
        default="both",
        help="Which split(s) to evaluate (default: both).",
    )
    parser.add_argument(
        "--allow-missing-sources",
        action="store_true",
        help="Exit 0 even if no provided image source (--images-dir / --images-zip) is readable.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    report, exit_code = run_qa(args)
    if exit_code != 0:
        for key in ("images_dir", "images_zip"):
            src = report["sources"].get(key)
            if src and src.get("status") != "ok":
                print(f"[ERROR] {key}: {src.get('error')}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
