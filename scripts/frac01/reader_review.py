"""Reproduce the v1 reader-agreement evidence JSON using UTF-8 LF serialization."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ribmapx.detection.audit import (
    compute_iou,
    connected_components_distinct_readers,
    load_annotations_csv,
)


def build_reader_review(annotations_dir: Path) -> list[dict[str, Any]]:
    """Build per-image reader vote and IoU clustering evidence for train positives."""
    annotations_dir = Path(annotations_dir)
    boxes, _ = load_annotations_csv(
        annotations_dir / "annotations_train.csv", strict=False
    )
    groups = defaultdict(list)
    for box in boxes:
        if box.class_name == "Rib fracture":
            groups[box.image_id].append(box)
    with (annotations_dir / "image_labels_train.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        neg = {
            row["image_id"]
            for row in csv.DictReader(handle)
            if float(row["No finding"]) == 1
        }
    data: list[dict[str, Any]] = []
    for image_id, rows in sorted(groups.items()):
        entry: dict[str, Any] = {
            "image_id": image_id,
            "no_finding_disagreement": image_id in neg,
            "positive_readers": len({box.rad_id for box in rows}),
            "raw_boxes": len(rows),
        }
        for threshold in (0.3, 0.5):
            entry[str(threshold)] = [
                {
                    "source_rows": [item.row_index for item in comp],
                    "readers": len({item.rad_id for item in comp}),
                    "transitive": any(
                        compute_iou(x.coords, y.coords) < threshold
                        for x, y in combinations(comp, 2)
                    ),
                }
                for comp in connected_components_distinct_readers(rows, threshold)
            ]
        data.append(entry)
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=Path("data/vindr-cxr/annotations"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/vindr_review/reader_review.json"),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    data = build_reader_review(args.annotations_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(len(data), sum(d["no_finding_disagreement"] for d in data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
