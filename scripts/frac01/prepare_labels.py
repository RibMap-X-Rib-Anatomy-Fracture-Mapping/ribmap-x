"""Prepare FRAC-01 label policy and unified manifest from VinDr-CXR 384 CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ribmapx.detection.audit import (
    compute_iou,
    connected_components_distinct_readers,
)

SCHEMA_VERSION = "frac01_labels_v1"
RIB_FRACTURE_CLASS = "Rib fracture"
CLAVICLE_FRACTURE_CLASS = "Clavicle fracture"
NO_FINDING_CLASS = "No finding"
CONSENSUS_MIN_READERS = 2


@dataclass(frozen=True)
class ValidBoxRow:
    """Validated bounding-box or No-finding row from a 384-scaled CSV."""

    image_id: str
    rad_id: str | None
    class_name: str
    x_min: float | None
    y_min: float | None
    x_max: float | None
    y_max: float | None
    row_index: int

    @property
    def has_box(self) -> bool:
        return (
            self.x_min is not None
            and self.y_min is not None
            and self.x_max is not None
            and self.y_max is not None
        )

    @property
    def coords(self) -> tuple[float, float, float, float]:
        if not self.has_box:
            raise ValueError("Row does not contain bounding-box coordinates")
        return (
            float(self.x_min),  # type: ignore[arg-type]
            float(self.y_min),  # type: ignore[arg-type]
            float(self.x_max),  # type: ignore[arg-type]
            float(self.y_max),  # type: ignore[arg-type]
        )

    def to_box_dict(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.coords
        return {
            "row_index": self.row_index,
            "rad_id": self.rad_id,
            "x_min": x1,
            "y_min": y1,
            "x_max": x2,
            "y_max": y2,
        }


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_coord(raw: str | None, field: str, image_size: int) -> float:
    text = (raw or "").strip()
    if text == "":
        raise ValueError(f"missing {field}")
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"non-numeric {field}={raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite {field}={value}")
    if value < 0.0 or value > float(image_size):
        raise ValueError(f"{field}={value} out of bounds [0, {image_size}]")
    return value


def load_384_annotations(
    path: Path,
    *,
    split: str,
    require_rad_id: bool,
    image_size: int,
) -> tuple[list[ValidBoxRow], list[dict[str, Any]], dict[str, Any]]:
    """Load and validate a 384-scaled VinDr-CXR annotations CSV."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotations CSV not found: {path}")

    required_cols = {"image_id", "class_name", "x_min", "y_min", "x_max", "y_max"}
    if require_rad_id:
        required_cols.add("rad_id")

    valid_rows: list[ValidBoxRow] = []
    malformed_rows: list[dict[str, Any]] = []
    row_count = 0

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        field_set = {name.strip() for name in reader.fieldnames if name is not None}
        missing_cols = sorted(required_cols - field_set)
        if missing_cols:
            raise ValueError(
                f"Missing required columns in {path}: {', '.join(missing_cols)}"
            )
        has_rad_id = "rad_id" in field_set

        for row_index, raw_row in enumerate(reader, start=2):
            row_count += 1
            row = {
                (k.strip() if k is not None else ""): (v or "").strip()
                for k, v in raw_row.items()
            }
            image_id = row.get("image_id", "")
            class_name = row.get("class_name", "")
            rad_raw = row.get("rad_id", "")
            rad_id: str | None = rad_raw if (has_rad_id and rad_raw != "") else None

            try:
                if not image_id:
                    raise ValueError("missing image_id")
                if not class_name:
                    raise ValueError("missing class_name")
                if require_rad_id and not rad_id:
                    raise ValueError("missing rad_id")

                coord_fields = ("x_min", "y_min", "x_max", "y_max")
                coord_texts = [row.get(f, "") for f in coord_fields]
                all_empty = all(text == "" for text in coord_texts)
                any_non_empty = any(text != "" for text in coord_texts)

                if class_name == NO_FINDING_CLASS:
                    if any_non_empty:
                        raise ValueError("No finding row must not have coordinates")
                    valid_rows.append(
                        ValidBoxRow(
                            image_id=image_id,
                            rad_id=rad_id,
                            class_name=class_name,
                            x_min=None,
                            y_min=None,
                            x_max=None,
                            y_max=None,
                            row_index=row_index,
                        )
                    )
                    continue

                if all_empty:
                    raise ValueError(f"empty coordinates on {class_name!r} row")

                x_min = _parse_coord(row.get("x_min"), "x_min", image_size)
                y_min = _parse_coord(row.get("y_min"), "y_min", image_size)
                x_max = _parse_coord(row.get("x_max"), "x_max", image_size)
                y_max = _parse_coord(row.get("y_max"), "y_max", image_size)
                if x_min >= x_max or y_min >= y_max:
                    raise ValueError(
                        f"degenerate or inverted box ({x_min}, {y_min}, {x_max}, {y_max})"
                    )

                valid_rows.append(
                    ValidBoxRow(
                        image_id=image_id,
                        rad_id=rad_id,
                        class_name=class_name,
                        x_min=x_min,
                        y_min=y_min,
                        x_max=x_max,
                        y_max=y_max,
                        row_index=row_index,
                    )
                )
            except ValueError as exc:
                malformed_rows.append(
                    {
                        "split": split,
                        "row_index": row_index,
                        "image_id": image_id,
                        "rad_id": rad_id,
                        "class_name": class_name,
                        "reason": str(exc),
                    }
                )

    meta = {
        "path": str(path),
        "sha256": sha256_file(path),
        "row_count": row_count,
        "valid_row_count": len(valid_rows),
        "malformed_row_count": len(malformed_rows),
    }
    return valid_rows, malformed_rows, meta


def load_image_labels(
    path: Path,
    *,
    require_rad_id: bool,
) -> tuple[dict[str, list[tuple[int, str | None, set[str]]]], dict[str, Any]]:
    """Load wide or long image-level global labels CSV."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image labels CSV not found: {path}")

    labels_by_image: dict[str, list[tuple[int, str | None, set[str]]]] = defaultdict(
        list
    )
    row_count = 0

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        fields = [name.strip() for name in reader.fieldnames if name is not None]
        field_set = set(fields)
        if "image_id" not in field_set:
            raise ValueError(f"Missing required column 'image_id' in {path}")
        if require_rad_id and "rad_id" not in field_set:
            raise ValueError(f"Missing required column 'rad_id' in {path}")

        has_rad_id = "rad_id" in field_set
        meta_cols = {"image_id", "rad_id"}
        non_meta_cols = [c for c in fields if c not in meta_cols]
        is_long_format = non_meta_cols in (["class_name"], ["label"])

        for row_index, raw_row in enumerate(reader, start=2):
            row_count += 1
            row = {
                (k.strip() if k is not None else ""): (v or "").strip()
                for k, v in raw_row.items()
            }
            image_id = row.get("image_id", "")
            if not image_id:
                raise ValueError(f"Row {row_index}: empty image_id in {path}")
            rad_raw = row.get("rad_id", "")
            rad_id: str | None = rad_raw if (has_rad_id and rad_raw != "") else None
            if require_rad_id and not rad_id:
                raise ValueError(f"Row {row_index}: empty rad_id in {path}")

            active: set[str] = set()
            if is_long_format:
                val = row.get(non_meta_cols[0], "")
                if val:
                    active.add(val)
            else:
                for col in non_meta_cols:
                    raw_val = row.get(col, "")
                    if raw_val == "":
                        continue
                    try:
                        num = float(raw_val)
                    except ValueError as exc:
                        raise ValueError(
                            f"Row {row_index}: non-numeric label value {raw_val!r} for {col}"
                        ) from exc
                    if not math.isfinite(num) or num < 0.0:
                        raise ValueError(
                            f"Row {row_index}: invalid label value {num} for {col}"
                        )
                    if num > 0.0:
                        active.add(col)

            labels_by_image[image_id].append((row_index, rad_id, active))

    meta = {
        "path": str(path),
        "sha256": sha256_file(path),
        "row_count": row_count,
        "unique_image_count": len(labels_by_image),
    }
    return dict(labels_by_image), meta


def cluster_fracture_boxes(
    image_id: str,
    boxes: Sequence[ValidBoxRow],
    iou_threshold: float,
    *,
    no_finding_disagreement: bool = False,
) -> list[dict[str, Any]]:
    """Build connected components at IoU >= iou_threshold across distinct readers."""
    raw_components = connected_components_distinct_readers(boxes, iou_threshold)

    components: list[dict[str, Any]] = []
    for comp_idx, comp in enumerate(raw_components, start=1):
        rad_ids = sorted({b.rad_id for b in comp if b.rad_id is not None})
        distinct_reader_count = len(rad_ids)
        box_count = len(comp)
        rep_box = {
            "x_min": sum(b.coords[0] for b in comp) / box_count,
            "y_min": sum(b.coords[1] for b in comp) / box_count,
            "x_max": sum(b.coords[2] for b in comp) / box_count,
            "y_max": sum(b.coords[3] for b in comp) / box_count,
        }
        is_transitive = any(
            compute_iou(a.coords, b.coords) < iou_threshold
            for a, b in combinations(comp, 2)
        )
        has_repeated_reader = box_count > distinct_reader_count
        is_protocol_supported = (
            distinct_reader_count >= CONSENSUS_MIN_READERS
            and not is_transitive
            and not has_repeated_reader
            and not no_finding_disagreement
        )
        if is_protocol_supported:
            support_type = "consensus"
        elif distinct_reader_count >= CONSENSUS_MIN_READERS:
            support_type = "needs_review"
        else:
            support_type = "single_reader"
        components.append(
            {
                "component_id": f"{image_id}__comp_{comp_idx:03d}",
                "support_type": support_type,
                "is_protocol_supported": is_protocol_supported,
                "distinct_reader_count": distinct_reader_count,
                "box_count": box_count,
                "rad_ids": rad_ids,
                "representative_box": rep_box,
                "member_boxes": [b.to_box_dict() for b in comp],
                "is_transitive": is_transitive,
                "has_repeated_reader": has_repeated_reader,
            }
        )
    return components


def _build_reader_votes(
    valid_rows: Sequence[ValidBoxRow],
    label_entries: Sequence[tuple[int, str | None, set[str]]],
    *,
    is_test_consensus: bool,
) -> dict[str, Any]:
    """Summarize per-reader votes combining image_labels and valid box rows."""
    per_reader_img_labels: dict[str, set[str]] = defaultdict(set)
    per_reader_box_classes: dict[str, set[str]] = defaultdict(set)
    per_reader_rf_boxes: dict[str, int] = defaultdict(int)
    reader_keys_seen: set[str] = set()

    def _reader_key(rad_id: str | None) -> str:
        return rad_id if rad_id is not None else "consensus"

    for _, rad_id, active in label_entries:
        key = _reader_key(rad_id)
        reader_keys_seen.add(key)
        per_reader_img_labels[key].update(active)

    for row in valid_rows:
        key = _reader_key(row.rad_id)
        reader_keys_seen.add(key)
        per_reader_box_classes[key].add(row.class_name)
        if row.class_name == RIB_FRACTURE_CLASS and row.has_box:
            per_reader_rf_boxes[key] += 1

    per_reader: dict[str, Any] = {}
    named_readers = (
        []
        if is_test_consensus
        else [k for k in sorted(reader_keys_seen) if k != "consensus"]
    )
    no_finding_readers = 0
    rib_fracture_readers = 0
    clavicle_fracture_readers = 0
    other_finding_readers = 0

    for key in sorted(reader_keys_seen):
        img_cls = sorted(per_reader_img_labels.get(key, set()))
        box_cls = sorted(per_reader_box_classes.get(key, set()))
        combined = set(img_cls) | set(box_cls)
        has_nf = NO_FINDING_CLASS in combined
        has_rf = RIB_FRACTURE_CLASS in combined
        has_cf = CLAVICLE_FRACTURE_CLASS in combined
        has_other = bool(combined - {NO_FINDING_CLASS, RIB_FRACTURE_CLASS})

        per_reader[key] = {
            "rad_id": None if key == "consensus" else key,
            "image_labels_classes": img_cls,
            "box_classes": box_cls,
            "rib_fracture_box_count": per_reader_rf_boxes.get(key, 0),
            "has_no_finding": has_nf,
            "has_rib_fracture": has_rf,
            "has_clavicle_fracture": has_cf,
            "has_other_finding": has_other,
        }
        if not is_test_consensus and key != "consensus":
            if has_nf:
                no_finding_readers += 1
            if has_rf:
                rib_fracture_readers += 1
            if has_cf:
                clavicle_fracture_readers += 1
            if has_other:
                other_finding_readers += 1

    return {
        "total_readers": len(named_readers),
        "no_finding_readers": no_finding_readers,
        "rib_fracture_readers": rib_fracture_readers,
        "clavicle_fracture_readers": clavicle_fracture_readers,
        "other_finding_readers": other_finding_readers,
        "per_reader": per_reader,
    }


def _detect_no_finding_disagreement(
    *,
    valid_rows: Sequence[ValidBoxRow],
    label_entries: Sequence[tuple[int, str | None, set[str]]],
) -> bool:
    """Detect whether any reader voted 'No finding' alongside a finding or empty row."""
    valid_rib_boxes = [
        r for r in valid_rows if r.class_name == RIB_FRACTURE_CLASS and r.has_box
    ]
    valid_other_boxes = [
        r
        for r in valid_rows
        if r.class_name not in {RIB_FRACTURE_CLASS, NO_FINDING_CLASS} and r.has_box
    ]
    ann_no_finding = any(r.class_name == NO_FINDING_CLASS for r in valid_rows)
    global_no_finding = any(
        NO_FINDING_CLASS in active for _, _, active in label_entries
    )
    global_rib_fracture = any(
        RIB_FRACTURE_CLASS in active for _, _, active in label_entries
    )
    global_other = {
        lbl
        for _, _, active in label_entries
        for lbl in active
        if lbl not in {NO_FINDING_CLASS, RIB_FRACTURE_CLASS}
    }
    has_no_finding_vote = ann_no_finding or global_no_finding
    has_any_finding = (
        bool(valid_rib_boxes)
        or global_rib_fracture
        or bool(valid_other_boxes)
        or bool(global_other)
    )
    empty_reader_with_no_finding = has_no_finding_vote and any(
        NO_FINDING_CLASS not in active for _, _, active in label_entries
    )
    return (has_no_finding_vote and has_any_finding) or empty_reader_with_no_finding


def _classify_image(
    *,
    source_split: str,
    valid_rows: Sequence[ValidBoxRow],
    label_entries: Sequence[tuple[int, str | None, set[str]]],
    malformed_rows: Sequence[dict[str, Any]],
    iou_components: Sequence[dict[str, Any]],
    no_finding_disagreement: bool | None = None,
) -> tuple[str, bool]:
    """Determine label_group and no_finding_disagreement without fabricating negatives."""
    valid_rib_boxes = [
        r for r in valid_rows if r.class_name == RIB_FRACTURE_CLASS and r.has_box
    ]
    valid_other_boxes = [
        r
        for r in valid_rows
        if r.class_name not in {RIB_FRACTURE_CLASS, NO_FINDING_CLASS} and r.has_box
    ]
    ann_no_finding = any(r.class_name == NO_FINDING_CLASS for r in valid_rows)
    global_no_finding = any(
        NO_FINDING_CLASS in active for _, _, active in label_entries
    )
    global_rib_fracture = any(
        RIB_FRACTURE_CLASS in active for _, _, active in label_entries
    )
    global_other = {
        lbl
        for _, _, active in label_entries
        for lbl in active
        if lbl not in {NO_FINDING_CLASS, RIB_FRACTURE_CLASS}
    }
    has_no_finding_vote = ann_no_finding or global_no_finding
    if no_finding_disagreement is None:
        no_finding_disagreement = _detect_no_finding_disagreement(
            valid_rows=valid_rows,
            label_entries=label_entries,
        )

    if malformed_rows:
        return "malformed_excluded", no_finding_disagreement

    if valid_rib_boxes:
        if source_split == "test":
            return "test_positive_consensus", no_finding_disagreement
        has_supported_consensus = any(
            c["is_protocol_supported"] for c in iou_components
        )
        if has_supported_consensus:
            return "positive_consensus", no_finding_disagreement
        has_needs_review_cluster = any(
            c["support_type"] == "needs_review" for c in iou_components
        )
        if has_needs_review_cluster or no_finding_disagreement:
            return "positive_needs_review", no_finding_disagreement
        return "positive_single_reader_only", no_finding_disagreement

    if global_rib_fracture or no_finding_disagreement:
        return "ambiguous_reader_disagreement", no_finding_disagreement
    if valid_other_boxes or global_other:
        return "hard_negative_other_findings", no_finding_disagreement
    if has_no_finding_vote:
        return "consensus_no_finding", no_finding_disagreement
    return "unverified_or_empty_labels", no_finding_disagreement


def build_manifest(
    *,
    train_384_path: Path,
    test_384_path: Path,
    image_labels_train_path: Path,
    image_labels_test_path: Path,
    iou_threshold: float = 0.5,
    image_size: int = 384,
) -> dict[str, Any]:
    """Build the full FRAC-01 label manifest dictionary."""
    if not math.isfinite(iou_threshold) or not (0.0 < iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")

    train_rows, train_malformed, train_384_meta = load_384_annotations(
        train_384_path,
        split="train",
        require_rad_id=True,
        image_size=image_size,
    )
    test_rows, test_malformed, test_384_meta = load_384_annotations(
        test_384_path,
        split="test",
        require_rad_id=False,
        image_size=image_size,
    )
    train_lbls, train_lbl_meta = load_image_labels(
        image_labels_train_path,
        require_rad_id=True,
    )
    test_lbls, test_lbl_meta = load_image_labels(
        image_labels_test_path,
        require_rad_id=False,
    )

    train_ann_by_img: dict[str, list[ValidBoxRow]] = defaultdict(list)
    for row in train_rows:
        train_ann_by_img[row.image_id].append(row)

    test_ann_by_img: dict[str, list[ValidBoxRow]] = defaultdict(list)
    for row in test_rows:
        test_ann_by_img[row.image_id].append(row)

    train_mal_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in train_malformed:
        if rec["image_id"]:
            train_mal_by_img[rec["image_id"]].append(rec)

    test_mal_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in test_malformed:
        if rec["image_id"]:
            test_mal_by_img[rec["image_id"]].append(rec)

    train_ids = set(train_ann_by_img) | set(train_lbls) | set(train_mal_by_img)
    test_ids = set(test_ann_by_img) | set(test_lbls) | set(test_mal_by_img)
    overlap_ids = sorted(train_ids & test_ids)
    if overlap_ids:
        raise ValueError(
            f"Train/test image_id leakage detected ({len(overlap_ids)} shared IDs): "
            f"{overlap_ids[:5]}"
        )

    images: dict[str, dict[str, Any]] = {}
    transitive_queue: list[dict[str, Any]] = []
    repeated_reader_queue: list[dict[str, Any]] = []
    no_finding_disagreement_queue: list[str] = []

    def _empty_split_summary() -> dict[str, Any]:
        return {
            "total_images": 0,
            "rib_fracture_images": 0,
            "rib_fracture_boxes": 0,
            "iou_components": 0,
            "consensus_components": 0,
            "needs_review_components": 0,
            "single_reader_components": 0,
            "positive_consensus_images": 0,
            "positive_needs_review_images": 0,
            "positive_single_reader_only_images": 0,
            "test_positive_consensus_images": 0,
            "consensus_no_finding": 0,
            "hard_negative_other_findings": 0,
            "ambiguous_reader_disagreement": 0,
            "unverified_or_empty_labels": 0,
            "malformed_excluded_rows": 0,
            "malformed_excluded_images": 0,
            "malformed_excluded_label_group_images": 0,
            "review_flags": {
                "transitive_component": 0,
                "repeated_reader_in_component": 0,
                "no_finding_disagreement": 0,
                "malformed_excluded": 0,
            },
        }

    summary: dict[str, dict[str, Any]] = {
        "train": _empty_split_summary(),
        "test": _empty_split_summary(),
    }
    summary["train"]["malformed_excluded_rows"] = len(train_malformed)
    summary["test"]["malformed_excluded_rows"] = len(test_malformed)

    split_specs = (
        ("train", sorted(train_ids), train_ann_by_img, train_lbls, train_mal_by_img),
        ("test", sorted(test_ids), test_ann_by_img, test_lbls, test_mal_by_img),
    )

    all_entries: list[tuple[str, dict[str, Any]]] = []
    for source_split, split_ids, ann_map, lbl_map, mal_map in split_specs:
        is_test = source_split == "test"
        split_sum = summary[source_split]

        for image_id in split_ids:
            valid_rows = sorted(ann_map.get(image_id, []), key=lambda r: r.row_index)
            lbl_entries = sorted(lbl_map.get(image_id, []), key=lambda e: e[0])
            mal_rows = sorted(mal_map.get(image_id, []), key=lambda r: r["row_index"])

            valid_rf_rows = [
                r
                for r in valid_rows
                if r.class_name == RIB_FRACTURE_CLASS and r.has_box
            ]

            no_finding_disagreement = _detect_no_finding_disagreement(
                valid_rows=valid_rows,
                label_entries=lbl_entries,
            )

            if is_test:
                fracture_boxes_384: list[dict[str, Any]] = []
                iou_components: list[dict[str, Any]] = []
                test_consensus_boxes_384 = [r.to_box_dict() for r in valid_rf_rows]
                consensus_count = 0
                needs_review_count = 0
                single_reader_count = 0
            else:
                fracture_boxes_384 = [r.to_box_dict() for r in valid_rf_rows]
                iou_components = (
                    cluster_fracture_boxes(
                        image_id,
                        valid_rf_rows,
                        iou_threshold,
                        no_finding_disagreement=no_finding_disagreement,
                    )
                    if valid_rf_rows
                    else []
                )
                test_consensus_boxes_384 = []
                consensus_count = sum(
                    1 for c in iou_components if c["support_type"] == "consensus"
                )
                needs_review_count = sum(
                    1 for c in iou_components if c["support_type"] == "needs_review"
                )
                single_reader_count = sum(
                    1 for c in iou_components if c["support_type"] == "single_reader"
                )

            label_group, no_finding_disagreement = _classify_image(
                source_split=source_split,
                valid_rows=valid_rows,
                label_entries=lbl_entries,
                malformed_rows=mal_rows,
                iou_components=iou_components,
                no_finding_disagreement=no_finding_disagreement,
            )

            is_transitive = any(c["is_transitive"] for c in iou_components)
            has_repeated = any(c["has_repeated_reader"] for c in iou_components)
            has_malformed = bool(mal_rows)

            review_flags = {
                "transitive_component": is_transitive,
                "repeated_reader_in_component": has_repeated,
                "no_finding_disagreement": no_finding_disagreement,
                "malformed_excluded": has_malformed,
            }

            reader_votes = _build_reader_votes(
                valid_rows,
                lbl_entries,
                is_test_consensus=is_test,
            )

            ann_row_indices = sorted(
                [r.row_index for r in valid_rows] + [m["row_index"] for m in mal_rows]
            )
            lbl_row_indices = [entry[0] for entry in lbl_entries]

            record: dict[str, Any] = {
                "image_id": image_id,
                "source_split": source_split,
                "image_size": image_size,
                "anatomical_rib_ids_present": False,
                "is_test_consensus": is_test,
                "provenance": {
                    "annotations_384_rows": ann_row_indices,
                    "image_labels_rows": lbl_row_indices,
                },
                "reader_votes": reader_votes,
                "fracture_boxes_384": fracture_boxes_384,
                "iou_components": iou_components,
                "consensus_component_count": consensus_count,
                "needs_review_component_count": needs_review_count,
                "single_reader_component_count": single_reader_count,
                "test_consensus_boxes_384": test_consensus_boxes_384,
                "label_group": label_group,
                "review_flags": review_flags,
                "malformed_rows": mal_rows,
            }
            all_entries.append((image_id, record))

            split_sum["total_images"] += 1
            if valid_rf_rows:
                split_sum["rib_fracture_images"] += 1
                split_sum["rib_fracture_boxes"] += len(valid_rf_rows)
            if not is_test:
                split_sum["iou_components"] += len(iou_components)
                split_sum["consensus_components"] += consensus_count
                split_sum["needs_review_components"] += needs_review_count
                split_sum["single_reader_components"] += single_reader_count

            if label_group == "positive_consensus":
                split_sum["positive_consensus_images"] += 1
            elif label_group == "positive_needs_review":
                split_sum["positive_needs_review_images"] += 1
            elif label_group == "positive_single_reader_only":
                split_sum["positive_single_reader_only_images"] += 1
            elif label_group == "test_positive_consensus":
                split_sum["test_positive_consensus_images"] += 1
            elif label_group == "consensus_no_finding":
                split_sum["consensus_no_finding"] += 1
            elif label_group == "hard_negative_other_findings":
                split_sum["hard_negative_other_findings"] += 1
            elif label_group == "ambiguous_reader_disagreement":
                split_sum["ambiguous_reader_disagreement"] += 1
            elif label_group == "unverified_or_empty_labels":
                split_sum["unverified_or_empty_labels"] += 1
            elif label_group == "malformed_excluded":
                split_sum["malformed_excluded_label_group_images"] += 1

            if has_malformed:
                split_sum["malformed_excluded_images"] += 1
                split_sum["review_flags"]["malformed_excluded"] += 1
            if is_transitive:
                split_sum["review_flags"]["transitive_component"] += 1
            if has_repeated:
                split_sum["review_flags"]["repeated_reader_in_component"] += 1
            if no_finding_disagreement:
                split_sum["review_flags"]["no_finding_disagreement"] += 1
                no_finding_disagreement_queue.append(image_id)

            for comp in iou_components:
                if comp["is_transitive"]:
                    transitive_queue.append(
                        {
                            "image_id": image_id,
                            "component_id": comp["component_id"],
                            "distinct_reader_count": comp["distinct_reader_count"],
                            "box_count": comp["box_count"],
                            "rad_ids": comp["rad_ids"],
                        }
                    )
                if comp["has_repeated_reader"]:
                    repeated_reader_queue.append(
                        {
                            "image_id": image_id,
                            "component_id": comp["component_id"],
                            "distinct_reader_count": comp["distinct_reader_count"],
                            "box_count": comp["box_count"],
                            "rad_ids": comp["rad_ids"],
                        }
                    )

    for image_id, record in sorted(all_entries, key=lambda item: item[0]):
        images[image_id] = record

    excluded_malformed = sorted(
        train_malformed + test_malformed,
        key=lambda rec: (rec["split"], rec["row_index"], rec["image_id"]),
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "inputs": {
                "train_384": train_384_meta,
                "test_384": test_384_meta,
                "image_labels_train": train_lbl_meta,
                "image_labels_test": test_lbl_meta,
            },
            "policy": {
                "image_size": image_size,
                "iou_threshold": float(iou_threshold),
                "consensus_min_readers": CONSENSUS_MIN_READERS,
                "anatomical_rib_ids_present": False,
                "no_fabricated_negatives": True,
            },
        },
        "summary": summary,
        "excluded_malformed": excluded_malformed,
        "review_queue": {
            "transitive_component": transitive_queue,
            "transitive_component_image_ids": sorted(
                {item["image_id"] for item in transitive_queue}
            ),
            "repeated_reader_in_component": repeated_reader_queue,
            "repeated_reader_in_component_image_ids": sorted(
                {item["image_id"] for item in repeated_reader_queue}
            ),
            "no_finding_disagreement": sorted(no_finding_disagreement_queue),
        },
        "images": images,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for FRAC-01 label preparation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-384",
        type=Path,
        default=Path("outputs/vindr_review/train_384.csv"),
        help="Path to 384-scaled VinDr-CXR train annotations CSV.",
    )
    parser.add_argument(
        "--test-384",
        type=Path,
        default=Path("outputs/vindr_review/test_384.csv"),
        help="Path to 384-scaled VinDr-CXR test annotations CSV.",
    )
    parser.add_argument(
        "--image-labels-train",
        type=Path,
        default=Path("data/vindr-cxr/annotations/image_labels_train.csv"),
        help="Path to VinDr-CXR image_labels_train.csv.",
    )
    parser.add_argument(
        "--image-labels-test",
        type=Path,
        default=Path("data/vindr-cxr/annotations/image_labels_test.csv"),
        help="Path to VinDr-CXR image_labels_test.csv.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for connected-component fracture clustering (default: 0.5).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=384,
        help="Expected square canvas size in pixels (default: 384).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/frac01_v1/labels.json"),
        help="Output JSON manifest path (default: outputs/frac01_v1/labels.json).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run FRAC-01 label policy and manifest generation CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = build_manifest(
        train_384_path=args.train_384,
        test_384_path=args.test_384,
        image_labels_train_path=args.image_labels_train,
        image_labels_test_path=args.image_labels_test,
        iou_threshold=args.iou_threshold,
        image_size=args.image_size,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2) + "\n"
    output_path.write_bytes(payload.encode("utf-8"))

    cli_summary = {
        "schema_version": manifest["schema_version"],
        "output": str(output_path),
        "policy": manifest["provenance"]["policy"],
        "summary": manifest["summary"],
        "excluded_malformed_count": len(manifest["excluded_malformed"]),
        "review_queue_counts": {
            "transitive_component": len(
                manifest["review_queue"]["transitive_component"]
            ),
            "repeated_reader_in_component": len(
                manifest["review_queue"]["repeated_reader_in_component"]
            ),
            "no_finding_disagreement": len(
                manifest["review_queue"]["no_finding_disagreement"]
            ),
        },
    }
    print(json.dumps(cli_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
