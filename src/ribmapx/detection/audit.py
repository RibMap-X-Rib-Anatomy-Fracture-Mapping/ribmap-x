"""FRAC-01 VinDr-CXR fracture audit, S0 leakage check, and feasibility reporting."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

import cv2
import numpy as np

from ribmapx.preprocessing.vindr import Source, read_image

RIB_FRACTURE_CLASS = "Rib fracture"
CLAVICLE_FRACTURE_CLASS = "Clavicle fracture"
NO_FINDING_CLASS = "No finding"
PROTOCOL_TARGET_RIB_LABELS: tuple[str, ...] = tuple(
    f"{side}{i}" for side in "RL" for i in range(1, 11)
)
IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".dicom",
    ".dcm",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
)
DEFAULT_IOU_THRESHOLDS: tuple[float, ...] = (0.3, 0.5)
DEFAULT_SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)


@dataclass(frozen=True)
class AnnotationBox:
    """Validated row from a VinDr-CXR annotations CSV."""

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
            raise ValueError("Annotation row does not have a bounding box")
        return (
            float(self.x_min),  # type: ignore[arg-type]
            float(self.y_min),  # type: ignore[arg-type]
            float(self.x_max),  # type: ignore[arg-type]
            float(self.y_max),  # type: ignore[arg-type]
        )

    @property
    def width(self) -> float:
        x1, _, x2, _ = self.coords
        return x2 - x1

    @property
    def height(self) -> float:
        _, y1, _, y2 = self.coords
        return y2 - y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height


@dataclass(frozen=True)
class ImageFingerprint:
    """Compact structural fingerprint for cross-dataset duplicate detection."""

    image_id: str
    source_path: str
    width: int
    height: int
    aspect_ratio: float
    dhash: int
    inv_dhash: int
    thumb_norm: np.ndarray
    photometric: str | None = None


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_coord(raw: str | None, field: str, row_index: int) -> float:
    text = (raw or "").strip()
    if text == "":
        raise ValueError(f"Row {row_index}: missing {field}")
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"Row {row_index}: non-numeric {field}={raw!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"Row {row_index}: {field} must be finite and >= 0, got {value}"
        )
    return value


def load_annotations_csv(
    path: Path,
    *,
    require_rad_id: bool = True,
    strict: bool = True,
) -> tuple[list[AnnotationBox], dict[str, Any]]:
    """Load and validate a VinDr-CXR annotations CSV file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotations CSV not found: {path}")

    file_sha = sha256_file(path)
    required_cols = {"image_id", "class_name", "x_min", "y_min", "x_max", "y_max"}
    if require_rad_id:
        required_cols.add("rad_id")

    boxes: list[AnnotationBox] = []
    invalid_rows: list[dict[str, Any]] = []
    total_rows = 0
    no_finding_rows = 0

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
            total_rows += 1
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
                    raise ValueError(f"Row {row_index}: empty image_id")
                if not class_name:
                    raise ValueError(f"Row {row_index}: empty class_name")
                if require_rad_id and not rad_id:
                    raise ValueError(f"Row {row_index}: empty rad_id")

                coord_texts = [
                    row.get("x_min", ""),
                    row.get("y_min", ""),
                    row.get("x_max", ""),
                    row.get("y_max", ""),
                ]
                all_empty = all(t == "" for t in coord_texts)
                if class_name == NO_FINDING_CLASS and all_empty:
                    no_finding_rows += 1
                    boxes.append(
                        AnnotationBox(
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

                x_min = _parse_coord(row.get("x_min"), "x_min", row_index)
                y_min = _parse_coord(row.get("y_min"), "y_min", row_index)
                x_max = _parse_coord(row.get("x_max"), "x_max", row_index)
                y_max = _parse_coord(row.get("y_max"), "y_max", row_index)
                if x_min >= x_max or y_min >= y_max:
                    raise ValueError(
                        f"Row {row_index}: inverted/degenerate box "
                        f"({x_min}, {y_min}, {x_max}, {y_max})"
                    )
                boxes.append(
                    AnnotationBox(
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
                if strict:
                    raise
                invalid_rows.append(
                    {
                        "row_index": row_index,
                        "image_id": image_id,
                        "rad_id": rad_id,
                        "class_name": class_name,
                        "error": str(exc),
                    }
                )

    quarantined_image_ids = sorted(
        {entry["image_id"] for entry in invalid_rows if entry["image_id"]}
    )
    invalid_rib_fracture_rows = [
        entry for entry in invalid_rows if entry["class_name"] == RIB_FRACTURE_CLASS
    ]
    invalid_rib_fracture_image_ids = sorted(
        {entry["image_id"] for entry in invalid_rib_fracture_rows if entry["image_id"]}
    )
    meta = {
        "path": str(path),
        "sha256": file_sha,
        "row_count": total_rows,
        "valid_box_count": sum(1 for b in boxes if b.has_box),
        "no_finding_row_count": no_finding_rows,
        "invalid_row_count": len(invalid_rows),
        "invalid_rows": invalid_rows,
        "quarantined_image_count": len(quarantined_image_ids),
        "quarantined_image_ids": quarantined_image_ids,
        "invalid_rib_fracture_row_count": len(invalid_rib_fracture_rows),
        "invalid_rib_fracture_image_count": len(invalid_rib_fracture_image_ids),
        "invalid_rib_fracture_image_ids": invalid_rib_fracture_image_ids,
        "invalid_rib_fracture_rows": invalid_rib_fracture_rows,
        "has_rad_id_column": has_rad_id,
    }
    return boxes, meta


def load_image_labels_csv(
    path: Path,
    *,
    require_rad_id: bool = True,
) -> tuple[dict[str, list[tuple[str | None, set[str]]]], dict[str, Any]]:
    """Load wide or long image-level global labels CSV (e.g. image_labels_train.csv)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image labels CSV not found: {path}")

    file_sha = sha256_file(path)
    labels_by_image: dict[str, list[tuple[str | None, set[str]]]] = defaultdict(list)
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
        label_columns = non_meta_cols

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
                col_name = non_meta_cols[0]
                val = row.get(col_name, "")
                if val:
                    active.add(val)
            else:
                for col in label_columns:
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

            labels_by_image[image_id].append((rad_id, active))

    meta = {
        "path": str(path),
        "sha256": file_sha,
        "row_count": row_count,
        "unique_image_count": len(labels_by_image),
        "label_columns": label_columns,
        "has_rad_id_column": has_rad_id,
    }
    return dict(labels_by_image), meta


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute intersection-over-union for two [x_min, y_min, x_max, y_max] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0.0 else 0.0


def _summarize_values(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "mean": None,
            "p95": None,
            "max": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p50": float(np.percentile(arr, 50.0)),
        "mean": float(np.mean(arr)),
        "p95": float(np.percentile(arr, 95.0)),
        "max": float(np.max(arr)),
    }


class _ClusterableBox(Protocol):
    rad_id: str | None
    row_index: int

    @property
    def coords(self) -> tuple[float, float, float, float]: ...


_BoxT = TypeVar("_BoxT", bound=_ClusterableBox)


def connected_components_distinct_readers(
    boxes: Sequence[_BoxT],
    threshold: float,
) -> list[list[_BoxT]]:
    """Build connected components at IoU >= threshold using distinct-reader edges only."""
    ordered = sorted(boxes, key=lambda b: b.row_index)
    n = len(ordered)
    visited = [False] * n
    components: list[list[_BoxT]] = []

    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[_BoxT] = []
        while stack:
            idx = stack.pop()
            box_i = ordered[idx]
            comp.append(box_i)
            coords_i = box_i.coords
            for j in range(n):
                if visited[j]:
                    continue
                box_j = ordered[j]
                if (
                    box_i.rad_id is None
                    or box_j.rad_id is None
                    or box_i.rad_id == box_j.rad_id
                ):
                    continue
                if compute_iou(coords_i, box_j.coords) >= threshold:
                    visited[j] = True
                    stack.append(j)
        comp.sort(key=lambda b: b.row_index)
        components.append(comp)
    components.sort(key=lambda comp: comp[0].row_index)
    return components


_connected_components = connected_components_distinct_readers


def cluster_rib_fracture_boxes(
    boxes: Sequence[AnnotationBox],
    iou_thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
) -> dict[str, Any]:
    """Cluster 'Rib fracture' boxes across distinct readers per image at each IoU."""
    for thr in iou_thresholds:
        if not math.isfinite(thr) or not (0.0 < thr <= 1.0):
            raise ValueError(f"IoU threshold must be in (0, 1], got {thr}")

    rib_boxes = [b for b in boxes if b.class_name == RIB_FRACTURE_CLASS and b.has_box]
    by_image: dict[str, list[AnnotationBox]] = defaultdict(list)
    for box in rib_boxes:
        by_image[box.image_id].append(box)

    raw_geometry = {
        "width": _summarize_values([b.width for b in rib_boxes]),
        "height": _summarize_values([b.height for b in rib_boxes]),
        "area": _summarize_values([b.area for b in rib_boxes]),
        "aspect_ratio": _summarize_values([b.aspect_ratio for b in rib_boxes]),
    }

    by_threshold: dict[str, Any] = {}
    for thr in iou_thresholds:
        thr_key = f"{thr:g}"
        agreement = {
            "1_reader": 0,
            "2_readers": 0,
            "3_plus_readers": 0,
            "unknown_no_rad_id": 0,
        }
        clustered_areas: list[float] = []
        clustered_ratios: list[float] = []
        total_clusters = 0

        for image_id in sorted(by_image):
            comps = _connected_components(by_image[image_id], thr)
            for comp in comps:
                total_clusters += 1
                x1 = float(np.mean([b.coords[0] for b in comp]))
                y1 = float(np.mean([b.coords[1] for b in comp]))
                x2 = float(np.mean([b.coords[2] for b in comp]))
                y2 = float(np.mean([b.coords[3] for b in comp]))
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                clustered_areas.append(w * h)
                if h > 0.0:
                    clustered_ratios.append(w / h)

                if any(b.rad_id is None for b in comp):
                    agreement["unknown_no_rad_id"] += 1
                else:
                    n_readers = len({b.rad_id for b in comp if b.rad_id is not None})
                    if n_readers <= 1:
                        agreement["1_reader"] += 1
                    elif n_readers == 2:
                        agreement["2_readers"] += 1
                    else:
                        agreement["3_plus_readers"] += 1

        by_threshold[thr_key] = {
            "iou_threshold": float(thr),
            "clustered_instance_count": total_clusters,
            "reader_agreement_distribution": agreement,
            "clustered_geometry": {
                "area": _summarize_values(clustered_areas),
                "aspect_ratio": _summarize_values(clustered_ratios),
            },
        }

    return {
        "raw_box_count": len(rib_boxes),
        "positive_image_count": len(by_image),
        "raw_geometry": raw_geometry,
        "by_iou_threshold": by_threshold,
    }


def summarize_taxonomy(
    boxes: Sequence[AnnotationBox],
    image_labels: Mapping[str, list[tuple[str | None, set[str]]]] | None = None,
) -> dict[str, Any]:
    """Summarize class taxonomy, fracture specificity, and co-occurring classes."""
    box_counts: Counter[str] = Counter()
    class_images: dict[str, set[str]] = defaultdict(set)
    rib_frac_images: set[str] = set()

    for box in boxes:
        if box.has_box:
            box_counts[box.class_name] += 1
        class_images[box.class_name].add(box.image_id)
        if box.class_name == RIB_FRACTURE_CLASS and box.has_box:
            rib_frac_images.add(box.image_id)

    global_class_images: dict[str, set[str]] = defaultdict(set)
    if image_labels:
        for image_id, reader_entries in image_labels.items():
            for _, active in reader_entries:
                for label in active:
                    global_class_images[label].add(image_id)

    co_box_classes: Counter[str] = Counter()
    for box in boxes:
        if (
            box.image_id in rib_frac_images
            and box.has_box
            and box.class_name != RIB_FRACTURE_CLASS
        ):
            co_box_classes[box.class_name] += 1

    co_image_classes: Counter[str] = Counter()
    for img_id in rib_frac_images:
        seen_other_box = {
            b.class_name
            for b in boxes
            if b.image_id == img_id and b.has_box and b.class_name != RIB_FRACTURE_CLASS
        }
        seen_global: set[str] = set()
        if image_labels and img_id in image_labels:
            for _, active in image_labels[img_id]:
                seen_global.update(lbl for lbl in active if lbl != RIB_FRACTURE_CLASS)
        for cls_name in seen_other_box | seen_global:
            co_image_classes[cls_name] += 1

    return {
        "rib_fracture_box_count": box_counts.get(RIB_FRACTURE_CLASS, 0),
        "rib_fracture_image_count": len(rib_frac_images),
        "clavicle_fracture_box_count": box_counts.get(CLAVICLE_FRACTURE_CLASS, 0),
        "clavicle_fracture_image_count": len(
            class_images.get(CLAVICLE_FRACTURE_CLASS, set())
        ),
        "per_class_box_counts": dict(sorted(box_counts.items())),
        "per_class_image_counts": {k: len(v) for k, v in sorted(class_images.items())},
        "global_label_image_counts": {
            k: len(v) for k, v in sorted(global_class_images.items())
        },
        "co_occurring_with_rib_fracture": {
            "other_box_counts": dict(sorted(co_box_classes.items())),
            "other_image_counts": dict(sorted(co_image_classes.items())),
        },
    }


def stratify_images(
    boxes: Sequence[AnnotationBox],
    image_labels: Mapping[str, list[tuple[str | None, set[str]]]] | None = None,
    available_image_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Stratify images into positive and negative groups without fabrication."""
    boxes_by_image: dict[str, list[AnnotationBox]] = defaultdict(list)
    for box in boxes:
        boxes_by_image[box.image_id].append(box)

    annotated_ids = set(boxes_by_image) | (set(image_labels) if image_labels else set())
    unannotated_excluded = (
        sorted(available_image_ids - annotated_ids)
        if available_image_ids is not None
        else []
    )

    positive_rib_fracture: list[str] = []
    consensus_no_finding: list[str] = []
    hard_negative_other_findings: list[str] = []
    ambiguous_reader_disagreement: list[str] = []
    unverified_or_empty_labels: list[str] = []

    clavicle_hard_negative_count = 0
    positive_with_no_finding_disagreement = 0

    for image_id in sorted(annotated_ids):
        img_boxes = boxes_by_image.get(image_id, [])
        rib_boxes = [
            b for b in img_boxes if b.class_name == RIB_FRACTURE_CLASS and b.has_box
        ]
        other_boxes = [
            b
            for b in img_boxes
            if b.class_name not in {RIB_FRACTURE_CLASS, NO_FINDING_CLASS} and b.has_box
        ]
        ann_no_finding = any(b.class_name == NO_FINDING_CLASS for b in img_boxes)

        lbl_entries = image_labels.get(image_id, []) if image_labels else []
        global_no_finding = any(NO_FINDING_CLASS in active for _, active in lbl_entries)
        global_other = {
            lbl
            for _, active in lbl_entries
            for lbl in active
            if lbl not in {NO_FINDING_CLASS, RIB_FRACTURE_CLASS}
        }
        has_no_finding_vote = ann_no_finding or global_no_finding

        if rib_boxes:
            positive_rib_fracture.append(image_id)
            if has_no_finding_vote:
                positive_with_no_finding_disagreement += 1
            continue

        if any(RIB_FRACTURE_CLASS in active for _, active in lbl_entries):
            ambiguous_reader_disagreement.append(image_id)
            continue
        has_other_finding = bool(other_boxes) or bool(global_other)
        if has_no_finding_vote and has_other_finding:
            ambiguous_reader_disagreement.append(image_id)
        elif has_other_finding:
            hard_negative_other_findings.append(image_id)
            has_clavicle = any(
                b.class_name == CLAVICLE_FRACTURE_CLASS for b in other_boxes
            ) or (CLAVICLE_FRACTURE_CLASS in global_other)
            if has_clavicle:
                clavicle_hard_negative_count += 1
        elif has_no_finding_vote and any(
            NO_FINDING_CLASS not in active for _, active in lbl_entries
        ):
            ambiguous_reader_disagreement.append(image_id)
        elif has_no_finding_vote:
            consensus_no_finding.append(image_id)
        else:
            unverified_or_empty_labels.append(image_id)

    return {
        "total_annotated_images": len(annotated_ids),
        "counts": {
            "positive_rib_fracture": len(positive_rib_fracture),
            "consensus_no_finding": len(consensus_no_finding),
            "hard_negative_other_findings": len(hard_negative_other_findings),
            "hard_negative_clavicle_fracture": clavicle_hard_negative_count,
            "ambiguous_reader_disagreement": len(ambiguous_reader_disagreement),
            "unverified_or_empty_labels": len(unverified_or_empty_labels),
            "unannotated_excluded": len(unannotated_excluded),
            "positive_with_no_finding_disagreement": (
                positive_with_no_finding_disagreement
            ),
        },
        "ids": {
            "positive_rib_fracture": positive_rib_fracture,
            "consensus_no_finding": consensus_no_finding,
            "hard_negative_other_findings": hard_negative_other_findings,
            "ambiguous_reader_disagreement": ambiguous_reader_disagreement,
            "unverified_or_empty_labels": unverified_or_empty_labels,
            "unannotated_excluded": unannotated_excluded,
        },
    }


def index_image_source(source_path: Path) -> tuple[Source, dict[str, str]]:
    """Index image files by stem from a directory or ZIP archive."""
    source = Source(source_path)
    ext_set = set(IMAGE_EXTENSIONS)
    stem_to_member: dict[str, str] = {}

    if source.zipped:
        candidates = sorted(source.members)
    else:
        candidates = sorted(
            p.relative_to(source.path).as_posix()
            for p in source.path.rglob("*")
            if p.is_file()
        )

    for rel in candidates:
        p = Path(rel)
        if p.suffix.lower() in ext_set:
            stem_to_member.setdefault(p.stem, rel)
    return source, stem_to_member


def _read_photometric(source: Source, member_path: str) -> str | None:
    if Path(member_path).suffix.lower() not in {".dcm", ".dicom"}:
        return None
    import pydicom

    raw = source.read(member_path)
    ds = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True)
    val = ds.get("PhotometricInterpretation")
    return str(val) if val is not None else None


def _dhash_bits(gray_norm: np.ndarray) -> int:
    thumb = cv2.resize(gray_norm, (9, 8), interpolation=cv2.INTER_AREA)
    diff = thumb[:, 1:] > thumb[:, :-1]
    value = 0
    for bit in diff.reshape(-1):
        value = (value << 1) | int(bool(bit))
    return value


def compute_image_fingerprint(
    image: np.ndarray,
    image_id: str,
    source_path: str,
    photometric: str | None = None,
) -> ImageFingerprint:
    """Compute P1/P99-normalized structural fingerprint (dHash + 32x32 thumb)."""
    if image.ndim != 2 or image.size == 0:
        raise ValueError(f"Expected non-empty 2D image for {image_id}")
    height, width = int(image.shape[0]), int(image.shape[1])
    arr = image.astype(np.float32, copy=False)
    lo, hi = np.percentile(arr, [1.0, 99.0])
    if hi > lo:
        norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    else:
        norm = np.zeros_like(arr, dtype=np.float32)

    thumb_32 = cv2.resize(norm, (32, 32), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    return ImageFingerprint(
        image_id=image_id,
        source_path=source_path,
        width=width,
        height=height,
        aspect_ratio=float(width) / float(height),
        dhash=_dhash_bits(norm),
        inv_dhash=_dhash_bits(1.0 - norm),
        thumb_norm=thumb_32,
        photometric=photometric,
    )


def compute_ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Compute zero-mean normalized cross-correlation between two 2D arrays."""
    a_c = a.astype(np.float64) - float(np.mean(a))
    b_c = b.astype(np.float64) - float(np.mean(b))
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom <= 1e-8:
        return 0.0
    return float(np.sum(a_c * b_c) / denom)


def _load_id_mapping(path: Path) -> dict[str, list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"ID mapping JSON must be an object: {path}")
    mapping: dict[str, list[str]] = {}
    for key, val in raw.items():
        if val is None or val == "":
            continue
        elif isinstance(val, str):
            mapping[str(key)] = [val]
        elif isinstance(val, list):
            # Only an explicit empty list asserts a reviewed non-match.
            if all(isinstance(v, str) and v.strip() for v in val):
                mapping[str(key)] = val
        else:
            raise ValueError(f"Unsupported mapping value for {key!r} in {path}")
    return mapping


def audit_s0_overlap(
    audited_image_ids: Sequence[str],
    *,
    vindr_ribcxr_split_path: Path | None = None,
    id_mapping_json_path: Path | None = None,
    images_dir: Path | None = None,
    vindr_ribcxr_images: Path | None = None,
    dhash_max_distance: int = 10,
    ncc_min: float = 0.90,
    aspect_ratio_tol: float = 0.05,
) -> dict[str, Any]:
    """Audit potential image/ID overlap with VinDr-RibCXR S0 train/val/holdout."""
    audited_set = set(audited_image_ids)
    result: dict[str, Any] = {
        "verification_status": "unverified_missing_inputs",
        "coverage_complete": False,
        "coverage": {
            "audited_cxr_total": len(audited_set),
            "s0_total": 0,
            "s0_holdout_total": 0,
            "s0_train_val_total": 0,
            "id_mapping_complete": False,
            "id_mapping_covered_cxr_count": 0,
            "id_mapping_missing_cxr_count": len(audited_set),
            "content_complete": False,
            "content_checked_cxr_count": 0,
            "content_missing_cxr_count": len(audited_set),
            "content_checked_s0_count": 0,
            "content_missing_s0_count": 0,
            "content_checked_s0_holdout_count": 0,
            "content_missing_s0_holdout_count": 0,
            "content_checked_s0_train_val_count": 0,
            "content_missing_s0_train_val_count": 0,
        },
        "verification_methods": [],
        "split_manifest_path": str(vindr_ribcxr_split_path)
        if vindr_ribcxr_split_path
        else None,
        "split_manifest_sha256": None,
        "s0_counts": {},
        "holdout_overlap_ids": [],
        "train_overlap_ids": [],
        "val_overlap_ids": [],
        "all_overlap_cxr_ids": [],
        "matches": [],
        "missing_details": [],
    }

    if vindr_ribcxr_split_path is None or not Path(vindr_ribcxr_split_path).is_file():
        result["missing_details"].append(
            "VinDr-RibCXR split manifest missing or not provided"
        )
        return result

    split_path = Path(vindr_ribcxr_split_path)
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    partitions = manifest.get("partitions", {})
    s0_train = set(partitions.get("train", []))
    s0_val = set(partitions.get("val", []))
    s0_test = set(partitions.get("test", []))
    s0_records = manifest.get("records", {})
    result["split_manifest_sha256"] = manifest.get("sha256") or sha256_file(split_path)
    result["s0_counts"] = {
        "train": len(s0_train),
        "val": len(s0_val),
        "test": len(s0_test),
    }

    part_lookup: dict[str, str] = {}
    for part_name, ids in (("train", s0_train), ("val", s0_val), ("test", s0_test)):
        for s0_id in ids:
            part_lookup[s0_id] = part_name

    s0_all_ids = set(part_lookup)
    s0_holdout_ids = s0_test
    s0_train_val_ids = s0_train | s0_val
    result["coverage"].update(
        {
            "s0_total": len(s0_all_ids),
            "s0_holdout_total": len(s0_holdout_ids),
            "s0_train_val_total": len(s0_train_val_ids),
            "content_missing_s0_count": len(s0_all_ids),
            "content_missing_s0_holdout_count": len(s0_holdout_ids),
            "content_missing_s0_train_val_count": len(s0_train_val_ids),
        }
    )
    if not s0_all_ids:
        result["missing_details"].append(
            "VinDr-RibCXR split manifest contains no S0 image IDs"
        )
    elif not s0_holdout_ids:
        result["missing_details"].append(
            "VinDr-RibCXR split manifest contains no holdout ('test') S0 image IDs"
        )

    matches: list[dict[str, Any]] = []
    overlap_cxr_by_part: dict[str, set[str]] = {
        "train": set(),
        "val": set(),
        "test": set(),
    }

    # 1) Direct ID overlap check
    for cxr_id in sorted(audited_set & set(part_lookup)):
        part_name = part_lookup[cxr_id]
        overlap_cxr_by_part[part_name].add(cxr_id)
        matches.append(
            {
                "method": "direct_image_id",
                "cxr_image_id": cxr_id,
                "s0_image_id": cxr_id,
                "s0_partition": part_name,
            }
        )

    # 2) Explicit ID mapping check
    id_mapping_complete = False
    if id_mapping_json_path is not None:
        map_path = Path(id_mapping_json_path)
        if not map_path.is_file():
            result["missing_details"].append(f"ID mapping JSON not found: {map_path}")
        else:
            result["verification_methods"].append("id_mapping_json")
            mapping = _load_id_mapping(map_path)
            for cxr_id in sorted(audited_set):
                for target_id in mapping.get(cxr_id, []):
                    if target_id in part_lookup:
                        part_name = part_lookup[target_id]
                        overlap_cxr_by_part[part_name].add(cxr_id)
                        matches.append(
                            {
                                "method": "id_mapping_json",
                                "cxr_image_id": cxr_id,
                                "s0_image_id": target_id,
                                "s0_partition": part_name,
                            }
                        )
            covered_cxr = {
                i
                for i in audited_set & set(mapping)
                if all(target in part_lookup for target in mapping[i])
            }
            missing_mapping_cxr = audited_set - covered_cxr
            id_mapping_complete = (
                bool(audited_set)
                and bool(s0_all_ids)
                and bool(s0_holdout_ids)
                and not missing_mapping_cxr
            )
            result["coverage"]["id_mapping_complete"] = id_mapping_complete
            result["coverage"]["id_mapping_covered_cxr_count"] = len(covered_cxr)
            result["coverage"]["id_mapping_missing_cxr_count"] = len(
                missing_mapping_cxr
            )
            if missing_mapping_cxr:
                result["missing_details"].append(
                    f"ID mapping JSON missing or unresolved for {len(missing_mapping_cxr)} of "
                    f"{len(audited_set)} audited CXR image IDs"
                )

    # 3) Content-based perceptual/structural matching
    content_complete = False
    if images_dir is not None and vindr_ribcxr_images is not None:
        cxr_path = Path(images_dir)
        s0_path = Path(vindr_ribcxr_images)
        if not cxr_path.exists() or not s0_path.exists():
            result["missing_details"].append(
                "One or both image sources for content overlap audit do not exist"
            )
        else:
            result["verification_methods"].append("content_dhash_ncc")
            cxr_src, cxr_index = index_image_source(cxr_path)
            s0_src, s0_stem_index = index_image_source(s0_path)

            s0_fps: list[tuple[str, str, ImageFingerprint]] = []
            missing_s0: list[str] = []
            for s0_id in sorted(part_lookup):
                rec_path = (
                    s0_records.get(s0_id, {}).get("path")
                    if isinstance(s0_records.get(s0_id), dict)
                    else None
                )
                member = None
                if rec_path:
                    try:
                        member = s0_src.image_name(rec_path)
                    except ValueError:
                        member = None
                if member is None:
                    member = s0_stem_index.get(s0_id)
                if member is None:
                    missing_s0.append(s0_id)
                    continue
                img = read_image(s0_src, member)
                photo = _read_photometric(s0_src, member)
                s0_fps.append(
                    (
                        s0_id,
                        part_lookup[s0_id],
                        compute_image_fingerprint(img, s0_id, member, photo),
                    )
                )

            missing_cxr: list[str] = []
            cxr_fps: list[ImageFingerprint] = []
            for cxr_id in sorted(audited_set):
                member = cxr_index.get(cxr_id)
                if member is None:
                    missing_cxr.append(cxr_id)
                    continue
                img = read_image(cxr_src, member)
                photo = _read_photometric(cxr_src, member)
                cxr_fps.append(compute_image_fingerprint(img, cxr_id, member, photo))

            for cxr_fp in cxr_fps:
                for s0_id, s0_part, s0_fp in s0_fps:
                    max_ar = max(cxr_fp.aspect_ratio, s0_fp.aspect_ratio)
                    ar_diff = abs(cxr_fp.aspect_ratio - s0_fp.aspect_ratio) / max_ar
                    if ar_diff > aspect_ratio_tol:
                        continue
                    dist_direct = (cxr_fp.dhash ^ s0_fp.dhash).bit_count()
                    dist_inv = (cxr_fp.dhash ^ s0_fp.inv_dhash).bit_count()
                    min_dist = min(dist_direct, dist_inv)
                    if min_dist > dhash_max_distance:
                        continue
                    ncc = compute_ncc(cxr_fp.thumb_norm, s0_fp.thumb_norm)
                    if abs(ncc) >= ncc_min:
                        overlap_cxr_by_part[s0_part].add(cxr_fp.image_id)
                        matches.append(
                            {
                                "method": "content_dhash_ncc",
                                "cxr_image_id": cxr_fp.image_id,
                                "s0_image_id": s0_id,
                                "s0_partition": s0_part,
                                "dhash_distance": int(min_dist),
                                "ncc": round(float(ncc), 6),
                                "inverted_polarity": bool(
                                    ncc < 0.0 or dist_inv < dist_direct
                                ),
                                "aspect_ratio_diff": round(float(ar_diff), 6),
                            }
                        )

            checked_s0_ids = {s0_id for s0_id, _, _ in s0_fps}
            checked_cxr_ids = {fp.image_id for fp in cxr_fps}
            missing_s0_holdout = sorted(s0_holdout_ids - checked_s0_ids)
            missing_s0_train_val = sorted(s0_train_val_ids - checked_s0_ids)
            if missing_s0:
                result["missing_details"].append(
                    f"Missing {len(missing_s0)} S0 images in {s0_path} "
                    f"(holdout={len(missing_s0_holdout)}, "
                    f"train/val={len(missing_s0_train_val)})"
                )
            if missing_cxr:
                result["missing_details"].append(
                    f"Missing {len(missing_cxr)} audited CXR images in {cxr_path}"
                )
            content_complete = (
                bool(audited_set)
                and bool(s0_all_ids)
                and bool(s0_holdout_ids)
                and not missing_s0
                and not missing_cxr
            )
            result["coverage"].update(
                {
                    "content_complete": content_complete,
                    "content_checked_cxr_count": len(checked_cxr_ids),
                    "content_missing_cxr_count": len(missing_cxr),
                    "content_checked_s0_count": len(checked_s0_ids),
                    "content_missing_s0_count": len(missing_s0),
                    "content_checked_s0_holdout_count": len(
                        s0_holdout_ids & checked_s0_ids
                    ),
                    "content_missing_s0_holdout_count": len(missing_s0_holdout),
                    "content_checked_s0_train_val_count": len(
                        s0_train_val_ids & checked_s0_ids
                    ),
                    "content_missing_s0_train_val_count": len(missing_s0_train_val),
                }
            )
    else:
        if images_dir is None or vindr_ribcxr_images is None:
            result["missing_details"].append(
                "Both --images-dir and --vindr-ribcxr-images are required for content-based overlap verification"
            )

    all_overlap = sorted(
        overlap_cxr_by_part["train"]
        | overlap_cxr_by_part["val"]
        | overlap_cxr_by_part["test"]
    )
    result["holdout_overlap_ids"] = sorted(overlap_cxr_by_part["test"])
    result["train_overlap_ids"] = sorted(overlap_cxr_by_part["train"])
    result["val_overlap_ids"] = sorted(overlap_cxr_by_part["val"])
    result["all_overlap_cxr_ids"] = all_overlap
    result["matches"] = matches

    coverage_complete = content_complete or id_mapping_complete
    result["coverage_complete"] = coverage_complete

    if matches and coverage_complete:
        result["verification_status"] = "overlap_detected"
    elif matches:
        result["verification_status"] = "overlap_detected_incomplete"
    elif coverage_complete:
        result["verification_status"] = "verified_no_overlap"
    else:
        result["verification_status"] = "unverified_missing_inputs"

    return result


def _allocate_counts(
    total: int, ratios: tuple[float, float, float]
) -> tuple[int, int, int]:
    if total == 0:
        return (0, 0, 0)
    raw = [total * r for r in ratios]
    floors = [math.floor(x) for x in raw]
    remainder = total - sum(floors)
    order = sorted(
        range(3), key=lambda idx: (raw[idx] - floors[idx], -idx), reverse=True
    )
    for idx in order[:remainder]:
        floors[idx] += 1
    return (floors[0], floors[1], floors[2])


def build_candidate_splits(
    stratification: Mapping[str, Any],
    excluded_overlap_ids: set[str],
    *,
    excluded_quarantined_ids: set[str] | None = None,
    seed: int = 42,
    ratios: tuple[float, float, float] = DEFAULT_SPLIT_RATIOS,
) -> dict[str, Any]:
    """Build deterministic stratified train/val/test candidate splits (in-memory)."""
    if len(ratios) != 3 or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    rng = random.Random(seed)
    quarantined = set(excluded_quarantined_ids) if excluded_quarantined_ids else set()
    all_excluded = set(excluded_overlap_ids) | quarantined
    strata_keys = (
        "positive_rib_fracture",
        "consensus_no_finding",
        "hard_negative_other_findings",
    )
    partitions: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    stratum_breakdown: dict[str, dict[str, int]] = {}
    ids_map = stratification.get("ids", {})

    for stratum in strata_keys:
        eligible = sorted(set(ids_map.get(stratum, [])) - all_excluded)
        rng.shuffle(eligible)
        n_train, n_val, n_test = _allocate_counts(len(eligible), ratios)
        tr_ids = eligible[:n_train]
        va_ids = eligible[n_train : n_train + n_val]
        te_ids = eligible[n_train + n_val : n_train + n_val + n_test]
        partitions["train"].extend(tr_ids)
        partitions["val"].extend(va_ids)
        partitions["test"].extend(te_ids)
        stratum_breakdown[stratum] = {
            "eligible": len(eligible),
            "train": len(tr_ids),
            "val": len(va_ids),
            "test": len(te_ids),
        }

    for split_ids in partitions.values():
        split_ids.sort()

    canonical = json.dumps(partitions, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return {
        "seed": seed,
        "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "excluded_overlap_count": len(excluded_overlap_ids),
        "excluded_quarantined_count": len(quarantined),
        "counts": {k: len(v) for k, v in partitions.items()},
        "stratum_breakdown": stratum_breakdown,
        "partitions": partitions,
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "written_to_data_splits": False,
    }


def _build_quarantine_split_summary(
    meta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if meta is None or meta.get("missing") or meta.get("unreadable"):
        return {
            "invalid_row_count": 0,
            "quarantined_image_count": 0,
            "quarantined_image_ids": [],
            "invalid_rib_fracture_row_count": 0,
            "invalid_rib_fracture_image_count": 0,
            "invalid_rib_fracture_image_ids": [],
            "invalid_rib_fracture_rows": [],
            "invalid_rows": [],
        }
    invalid_rows = list(meta.get("invalid_rows", []))
    quarantined_ids = sorted(
        {str(r["image_id"]) for r in invalid_rows if r.get("image_id")}
    )
    rib_rows = [r for r in invalid_rows if r.get("class_name") == RIB_FRACTURE_CLASS]
    rib_ids = sorted({str(r["image_id"]) for r in rib_rows if r.get("image_id")})
    return {
        "invalid_row_count": int(meta.get("invalid_row_count", len(invalid_rows))),
        "quarantined_image_count": len(quarantined_ids),
        "quarantined_image_ids": quarantined_ids,
        "invalid_rib_fracture_row_count": len(rib_rows),
        "invalid_rib_fracture_image_count": len(rib_ids),
        "invalid_rib_fracture_image_ids": rib_ids,
        "invalid_rib_fracture_rows": rib_rows,
        "invalid_rows": invalid_rows,
    }


def _collect_sample_qa(
    images_dir: Path | None,
    candidate_ids: Sequence[str],
    boxes: Sequence[AnnotationBox],
    samples: int,
) -> dict[str, Any]:
    if samples == 0:
        return {"requested": 0, "inspected": 0, "items": []}
    if images_dir is None or not Path(images_dir).exists():
        return {
            "requested": samples,
            "inspected": 0,
            "items": [],
            "note": "--images-dir not provided or missing; pixel sample QA skipped.",
        }

    source, index = index_image_source(Path(images_dir))
    box_counts = Counter(
        b.image_id for b in boxes if b.class_name == RIB_FRACTURE_CLASS and b.has_box
    )
    available = [img_id for img_id in sorted(candidate_ids) if img_id in index]
    if not available:
        return {
            "requested": samples,
            "inspected": 0,
            "items": [],
            "note": "No matching positive image files found in --images-dir.",
        }

    count = min(samples, len(available))
    indices = sorted(
        {round(i * (len(available) - 1) / max(1, count - 1)) for i in range(count)}
    )
    items: list[dict[str, Any]] = []
    for idx in indices:
        img_id = available[idx]
        member = index[img_id]
        arr = read_image(source, member)
        p1, p99 = np.percentile(arr, [1.0, 99.0])
        items.append(
            {
                "image_id": img_id,
                "shape": [int(arr.shape[0]), int(arr.shape[1])],
                "aspect_ratio": round(float(arr.shape[1]) / float(arr.shape[0]), 4),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "p1": float(p1),
                "p99": float(p99),
                "photometric": _read_photometric(source, member),
                "rib_fracture_box_count": int(box_counts.get(img_id, 0)),
            }
        )
    return {"requested": samples, "inspected": len(items), "items": items}


def run_cxr_audit(
    *,
    annotations_train_path: Path | None = None,
    image_labels_train_path: Path | None = None,
    annotations_test_path: Path | None = None,
    image_labels_test_path: Path | None = None,
    images_dir: Path | None = None,
    vindr_ribcxr_images: Path | None = None,
    vindr_ribcxr_split_path: Path | None = None,
    id_mapping_json_path: Path | None = None,
    iou_thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
    min_positive_images: int | None = None,
    seed: int = 42,
    samples: int = 0,
    strict_boxes: bool = True,
) -> dict[str, Any]:
    """Run full FRAC-01 VinDr-CXR feasibility audit and return report dict."""
    if not 0 <= samples <= 10:
        raise ValueError(f"samples must be between 0 and 10, got {samples}")
    if min_positive_images is not None and min_positive_images < 1:
        raise ValueError(
            f"min_positive_images must be >= 1 when provided, got {min_positive_images}"
        )

    provenance_inputs: dict[str, Any] = {}
    blocking_reasons: list[str] = []

    train_boxes: list[AnnotationBox] = []
    train_box_meta: dict[str, Any] | None = None
    if annotations_train_path is not None and Path(annotations_train_path).is_file():
        train_boxes, train_box_meta = load_annotations_csv(
            Path(annotations_train_path), require_rad_id=True, strict=strict_boxes
        )
        provenance_inputs["annotations_train"] = train_box_meta
    else:
        blocking_reasons.append(
            f"Missing annotations_train.csv ({annotations_train_path})"
        )

    train_img_labels: dict[str, list[tuple[str | None, set[str]]]] | None = None
    if image_labels_train_path is None:
        provenance_inputs["image_labels_train"] = {"path": None, "missing": True}
        blocking_reasons.append(
            "Missing image_labels_train.csv (not provided; required to verify "
            "consensus 'No finding' and negative stratification)"
        )
    elif not Path(image_labels_train_path).is_file():
        provenance_inputs["image_labels_train"] = {
            "path": str(image_labels_train_path),
            "missing": True,
        }
        blocking_reasons.append(
            f"Missing image_labels_train.csv ({image_labels_train_path})"
        )
    else:
        try:
            train_img_labels, lbl_meta = load_image_labels_csv(
                Path(image_labels_train_path), require_rad_id=True
            )
            provenance_inputs["image_labels_train"] = lbl_meta
            if lbl_meta["row_count"] == 0:
                blocking_reasons.append("image_labels_train.csv is empty (0 rows)")
        except (OSError, ValueError, csv.Error, UnicodeDecodeError) as exc:
            provenance_inputs["image_labels_train"] = {
                "path": str(image_labels_train_path),
                "unreadable": True,
                "error": str(exc),
            }
            blocking_reasons.append(
                f"Unreadable or invalid image_labels_train.csv "
                f"({image_labels_train_path}): {exc}"
            )

    available_image_ids: set[str] | None = None
    if images_dir is not None and Path(images_dir).exists():
        _, img_index = index_image_source(Path(images_dir))
        available_image_ids = set(img_index)

    train_taxonomy = summarize_taxonomy(train_boxes, train_img_labels)
    train_clustering = cluster_rib_fracture_boxes(train_boxes, iou_thresholds)
    train_strat = stratify_images(
        train_boxes, train_img_labels, available_image_ids=available_image_ids
    )

    if train_box_meta is not None and train_box_meta["row_count"] == 0:
        blocking_reasons.append("annotations_train.csv is empty (0 rows)")

    if train_img_labels:
        label_readers = {
            (image_id, reader)
            for image_id, entries in train_img_labels.items()
            for reader, _ in entries
        }
        missing = {(b.image_id, b.rad_id) for b in train_boxes} - label_readers
        if missing:
            blocking_reasons.append(
                f"Missing image-level labels for {len(missing)} image/reader pairs"
            )
    train_quarantine = _build_quarantine_split_summary(train_box_meta)
    train_quarantined_ids = set(train_quarantine["quarantined_image_ids"])

    audited_ids = sorted(
        {b.image_id for b in train_boxes}
        | train_quarantined_ids
        | (set(train_img_labels) if train_img_labels else set())
    )
    s0_overlap = audit_s0_overlap(
        audited_ids,
        vindr_ribcxr_split_path=vindr_ribcxr_split_path,
        id_mapping_json_path=id_mapping_json_path,
        images_dir=images_dir,
        vindr_ribcxr_images=vindr_ribcxr_images,
    )

    overlap_excluded = set(s0_overlap["all_overlap_cxr_ids"])
    candidate_splits = build_candidate_splits(
        train_strat,
        overlap_excluded,
        excluded_quarantined_ids=train_quarantined_ids,
        seed=seed,
    )
    eligible_positive_count = candidate_splits["stratum_breakdown"][
        "positive_rib_fracture"
    ]["eligible"]
    eligible_consensus_no_finding = candidate_splits["stratum_breakdown"][
        "consensus_no_finding"
    ]["eligible"]
    eligible_hard_negative = candidate_splits["stratum_breakdown"][
        "hard_negative_other_findings"
    ]["eligible"]
    # Credible negatives are verified negative images (consensus 'No finding' +
    # hard negatives with other findings), excluding S0 overlaps, quarantined
    # invalid-box images, reader disagreements, unverified/empty labels, and
    # unannotated image files.
    eligible_credible_negative_count = (
        eligible_consensus_no_finding + eligible_hard_negative
    )

    if train_taxonomy["rib_fracture_image_count"] == 0:
        blocking_reasons.append(
            "Zero verified 'Rib fracture' images in annotations_train.csv"
        )
    elif eligible_positive_count == 0:
        blocking_reasons.append(
            "Zero eligible 'Rib fracture' images remain after S0 overlap and quarantine exclusion"
        )

    if eligible_credible_negative_count == 0:
        blocking_reasons.append(
            "Zero eligible credible negative images "
            "(consensus_no_finding + hard_negative_other_findings after S0 overlap and quarantine exclusion)"
        )

    if not s0_overlap["coverage_complete"]:
        if s0_overlap["matches"]:
            blocking_reasons.append(
                "Incomplete S0 overlap coverage despite detected match(es): "
                "all audited CXR and S0 split images must be verified"
            )
        else:
            blocking_reasons.append(
                "S0 holdout overlap unverified (missing image sources or complete ID mapping)"
            )

    if min_positive_images is None:
        blocking_reasons.append(
            "No protocol-approved --min-positive-images threshold supplied; "
            "training remains blocked pending FRAC-01 protocol amendment"
        )
    elif eligible_positive_count < min_positive_images:
        blocking_reasons.append(
            f"Eligible 'Rib fracture' images ({eligible_positive_count}) "
            f"< --min-positive-images ({min_positive_images})"
        )

    # Optional test CSV audit (kept strictly separate from candidate train/val splits)
    test_boxes: list[AnnotationBox] = []
    test_box_meta: dict[str, Any] | None = None
    test_img_labels: dict[str, list[tuple[str | None, set[str]]]] | None = None
    has_test_boxes = False
    has_test_labels = False
    if annotations_test_path is not None:
        ann_test_p = Path(annotations_test_path)
        if ann_test_p.is_file():
            test_boxes, test_box_meta = load_annotations_csv(
                ann_test_p, require_rad_id=False, strict=strict_boxes
            )
            provenance_inputs["annotations_test"] = test_box_meta
            has_test_boxes = True
        else:
            provenance_inputs["annotations_test"] = {
                "path": str(annotations_test_path),
                "missing": True,
            }

    if image_labels_test_path is not None:
        lbl_test_p = Path(image_labels_test_path)
        if lbl_test_p.is_file():
            test_img_labels, test_lbl_meta = load_image_labels_csv(
                lbl_test_p, require_rad_id=False
            )
            provenance_inputs["image_labels_test"] = test_lbl_meta
            has_test_labels = True
        else:
            provenance_inputs["image_labels_test"] = {
                "path": str(image_labels_test_path),
                "missing": True,
            }

    test_quarantine = _build_quarantine_split_summary(test_box_meta)
    test_quarantined_ids = set(test_quarantine["quarantined_image_ids"])

    train_all_ids = (
        {b.image_id for b in train_boxes}
        | train_quarantined_ids
        | (set(train_img_labels) if train_img_labels else set())
    )
    test_all_ids = (
        {b.image_id for b in test_boxes}
        | test_quarantined_ids
        | (set(test_img_labels) if test_img_labels else set())
    )
    train_test_overlap_ids = sorted(train_all_ids & test_all_ids)

    if has_test_boxes or has_test_labels:
        test_s0_overlap = audit_s0_overlap(
            sorted(test_all_ids),
            vindr_ribcxr_split_path=vindr_ribcxr_split_path,
            id_mapping_json_path=id_mapping_json_path,
            images_dir=images_dir,
            vindr_ribcxr_images=vindr_ribcxr_images,
        )
        test_audit: dict[str, Any] = {
            "provided": True,
            "taxonomy": summarize_taxonomy(test_boxes, test_img_labels),
            "clustering": cluster_rib_fracture_boxes(test_boxes, iou_thresholds),
            "negative_stratification": stratify_images(test_boxes, test_img_labels),
            "train_test_overlap_count": len(train_test_overlap_ids),
            "train_test_overlap_ids": train_test_overlap_ids,
            "s0_overlap_audit": test_s0_overlap,
        }
        if train_test_overlap_ids:
            blocking_reasons.append(
                f"Train/test image_id intersection detected "
                f"({len(train_test_overlap_ids)} shared IDs)"
            )
    else:
        test_audit = {
            "provided": False,
            "train_test_overlap_count": 0,
            "train_test_overlap_ids": [],
        }

    verdict = "BLOCKED" if blocking_reasons else "READY"
    sample_qa = _collect_sample_qa(
        images_dir,
        [
            img_id
            for img_id in train_strat["ids"]["positive_rib_fracture"]
            if img_id not in train_quarantined_ids
        ],
        train_boxes,
        samples,
    )

    return {
        "audit_id": "FRAC-01-CXR",
        "feasibility_verdict": verdict,
        "training_status": "BLOCKED",
        "blocking_reasons": blocking_reasons,
        "min_positive_images_threshold": min_positive_images,
        "eligible_positive_rib_fracture_images": eligible_positive_count,
        "eligible_credible_negative_images": eligible_credible_negative_count,
        "eligible_credible_negative_breakdown": {
            "consensus_no_finding": eligible_consensus_no_finding,
            "hard_negative_other_findings": eligible_hard_negative,
        },
        "invalid_box_quarantine": {
            "strict_boxes": strict_boxes,
            "train": train_quarantine,
            "test": test_quarantine,
            "total_invalid_row_count": (
                train_quarantine["invalid_row_count"]
                + test_quarantine["invalid_row_count"]
            ),
            "total_quarantined_image_count": (
                train_quarantine["quarantined_image_count"]
                + test_quarantine["quarantined_image_count"]
            ),
            "total_invalid_rib_fracture_row_count": (
                train_quarantine["invalid_rib_fracture_row_count"]
                + test_quarantine["invalid_rib_fracture_row_count"]
            ),
        },
        "rib_ids_present": False,
        "rib_ids_status": {
            "rib_ids_present": False,
            "available_rib_labels": [],
            "protocol_target_labels": list(PROTOCOL_TARGET_RIB_LABELS),
            "downstream_limitation": (
                "VinDr-CXR contains 2D bounding boxes for 'Rib fracture' without "
                "anatomical rib IDs (R1-R10, L1-L10) or laterality tags. Downstream "
                "association must rely on geometric overlap/distance with segmentation "
                "masks and abstain when ribs overlap or localization is ambiguous; "
                "per-rib association accuracy cannot be measured on VinDr-CXR alone."
            ),
        },
        "train_audit": {
            "taxonomy": train_taxonomy,
            "clustering": train_clustering,
            "negative_stratification": train_strat,
        },
        "test_audit": test_audit,
        "s0_overlap_audit": s0_overlap,
        "candidate_splits": candidate_splits,
        "sample_qa": sample_qa,
        "provenance": {
            "seed": seed,
            "iou_thresholds": [float(t) for t in iou_thresholds],
            "inputs": provenance_inputs,
        },
    }


def render_feasibility_markdown(report: Mapping[str, Any]) -> str:
    """Render concise human-readable Markdown summary from feasibility report."""
    train_tax = report["train_audit"]["taxonomy"]
    train_clust = report["train_audit"]["clustering"]
    neg_counts = report["train_audit"]["negative_stratification"]["counts"]
    s0 = report["s0_overlap_audit"]
    splits = report["candidate_splits"]

    lines = [
        "# FRAC-01 VinDr-CXR Feasibility Audit",
        "",
        f"- **Data feasibility:** `{report['feasibility_verdict']}`",
        "- **Training status:** BLOCKED pending protocol approval",
        f"- **Rib IDs Present (R1-R10 / L1-L10):** `{report['rib_ids_present']}`",
        f"- **Eligible Positive 'Rib fracture' Images:** `{report['eligible_positive_rib_fracture_images']}`",
        f"- **Eligible Credible Negative Images:** `{report.get('eligible_credible_negative_images', 0)}`",
        f"- **Caller Threshold (`--min-positive-images`):** `{report['min_positive_images_threshold']}`",
        "",
        "## Blocking Reasons",
    ]
    if report["blocking_reasons"]:
        lines.extend(f"- {reason}" for reason in report["blocking_reasons"])
    else:
        lines.append("- None (all caller-supplied checks satisfied).")

    lines.extend(
        [
            "",
            "## Train Taxonomy & Fracture Specificity",
            f"- `'Rib fracture'` boxes / images: `{train_tax['rib_fracture_box_count']}` / `{train_tax['rib_fracture_image_count']}`",
            f"- `'Clavicle fracture'` boxes / images: `{train_tax['clavicle_fracture_box_count']}` / `{train_tax['clavicle_fracture_image_count']}`",
            "",
            "## Multi-Reader Clustering",
            f"- Raw `'Rib fracture'` boxes: `{train_clust['raw_box_count']}` across `{train_clust['positive_image_count']}` images",
        ]
    )
    for thr_key, info in train_clust["by_iou_threshold"].items():
        agree = info["reader_agreement_distribution"]
        lines.append(
            f"- IoU >= `{thr_key}`: `{info['clustered_instance_count']}` clusters "
            f"(1-reader={agree['1_reader']}, 2-readers={agree['2_readers']}, "
            f"3+-readers={agree['3_plus_readers']}, no-rad-id={agree['unknown_no_rad_id']})"
        )

    lines.extend(
        [
            "",
            "## Negative Group Stratification (Anti-Fabrication)",
            f"- `positive_rib_fracture`: `{neg_counts['positive_rib_fracture']}`",
            f"- `consensus_no_finding`: `{neg_counts['consensus_no_finding']}`",
            (
                f"- `hard_negative_other_findings`: `{neg_counts['hard_negative_other_findings']}` "
                f"(Clavicle fracture images: `{neg_counts['hard_negative_clavicle_fracture']}`)"
            ),
            f"- `ambiguous_reader_disagreement`: `{neg_counts['ambiguous_reader_disagreement']}`",
            f"- `unverified_or_empty_labels`: `{neg_counts['unverified_or_empty_labels']}`",
            f"- `unannotated_excluded`: `{neg_counts['unannotated_excluded']}`",
            "",
            "## S0 Overlap Audit",
            f"- Verification status: `{s0['verification_status']}`",
            f"- Coverage complete: `{s0.get('coverage_complete', False)}`",
            f"- Holdout (`test`) overlap IDs: `{len(s0['holdout_overlap_ids'])}`",
            f"- Train / Val overlap IDs: `{len(s0['train_overlap_ids'])}` / `{len(s0['val_overlap_ids'])}`",
            f"- Train/test image_id intersection: `{report.get('test_audit', {}).get('train_test_overlap_count', 0)}`",
            "",
            f"## Deterministic Candidate Splits (`seed={splits['seed']}`)",
            f"- Counts (train / val / test): `{splits['counts']['train']}` / `{splits['counts']['val']}` / `{splits['counts']['test']}`",
            f"- Excluded (S0 overlap / quarantined invalid boxes): `{splits.get('excluded_overlap_count', 0)}` / `{splits.get('excluded_quarantined_count', 0)}`",
            f"- Split SHA-256: `{splits['sha256']}`",
            "",
            *_render_quarantine_markdown(report.get("invalid_box_quarantine", {})),
            "## Downstream Rib-Association Limitation",
            f"- {report['rib_ids_status']['downstream_limitation']}",
        ]
    )
    return "\n".join(lines) + "\n"


def _render_quarantine_markdown(quarantine: Mapping[str, Any]) -> list[str]:
    strict_mode = quarantine.get("strict_boxes", True)
    train_q = quarantine.get("train", {})
    test_q = quarantine.get("test", {})
    lines = [
        "## Invalid Box Quarantine",
        f"- Validation mode: `strict_boxes={strict_mode}`",
        (
            f"- Train invalid rows / quarantined images: "
            f"`{train_q.get('invalid_row_count', 0)}` / "
            f"`{train_q.get('quarantined_image_count', 0)}` "
            f"(invalid `'Rib fracture'` rows: `{train_q.get('invalid_rib_fracture_row_count', 0)}` "
            f"across `{train_q.get('invalid_rib_fracture_image_count', 0)}` images)"
        ),
        (
            f"- Test invalid rows / quarantined images: "
            f"`{test_q.get('invalid_row_count', 0)}` / "
            f"`{test_q.get('quarantined_image_count', 0)}` "
            f"(invalid `'Rib fracture'` rows: `{test_q.get('invalid_rib_fracture_row_count', 0)}` "
            f"across `{test_q.get('invalid_rib_fracture_image_count', 0)}` images)"
        ),
    ]
    for split_label, split_q in (("train", train_q), ("test", test_q)):
        rib_rows = split_q.get("invalid_rib_fracture_rows", [])
        if rib_rows:
            lines.append(f"- Flagged `{split_label}` invalid `'Rib fracture'` rows:")
            for row in rib_rows:
                lines.append(
                    f"  - line `{row.get('row_index')}` | image `{row.get('image_id')}` "
                    f"| rad `{row.get('rad_id')}` | {row.get('error')}"
                )
        inv_rows = split_q.get("invalid_rows", [])
        if inv_rows:
            lines.append(f"- All `{split_label}` quarantined rows:")
            for row in inv_rows:
                lines.append(
                    f"  - line `{row.get('row_index')}` | image `{row.get('image_id')}` "
                    f"| rad `{row.get('rad_id')}` | class `{row.get('class_name')}` "
                    f"| {row.get('error')}"
                )
    lines.append("")
    return lines


def write_feasibility_reports(
    report: Mapping[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write feasibility_report.json and feasibility_summary.md with LF endings."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "feasibility_report.json"
    md_path = out_dir / "feasibility_summary.md"

    json_text = json.dumps(report, indent=2) + "\n"
    md_text = render_feasibility_markdown(report)
    if "ct_inventory" in report:
        ct = report["ct_inventory"]
        md_text += (
            "\n## RibFrac CT inventory\n\n"
            f"Cases inspected: {ct['cases']}. "
            f"CTs passing QA by official partition: {ct['valid_by_partition']}.\n"
            "See ct_manifest.json for per-case exclusions and anatomy checks.\n"
        )
    json_path.write_bytes(json_text.encode("utf-8"))
    md_path.write_bytes(md_text.encode("utf-8"))
    return json_path, md_path
