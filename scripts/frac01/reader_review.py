"""Reproduce the v1 reader evidence file using its pinned CRLF serialization."""

import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ribmapx.detection.audit import (
    _connected_components,
    compute_iou,
    load_annotations_csv,
)


def main() -> None:
    root = Path("data/vindr-cxr/annotations")
    boxes, _ = load_annotations_csv(root / "annotations_train.csv", strict=False)
    groups = defaultdict(list)
    for b in boxes:
        if b.class_name == "Rib fracture":
            groups[b.image_id].append(b)
    with open(root / "image_labels_train.csv", encoding="utf-8-sig") as f:
        neg = {r["image_id"] for r in csv.DictReader(f) if float(r["No finding"]) == 1}
    data = []
    for i, rows in sorted(groups.items()):
        entry = {
            "image_id": i,
            "no_finding_disagreement": i in neg,
            "positive_readers": len({b.rad_id for b in rows}),
            "raw_boxes": len(rows),
        }
        for t in (0.3, 0.5):
            entry[str(t)] = [
                {
                    "source_rows": [x.row_index for x in g],
                    "readers": len({x.rad_id for x in g}),
                    "transitive": any(
                        compute_iou(x.coords, y.coords) < t
                        for x, y in combinations(g, 2)
                    ),
                }
                for g in _connected_components(rows, t)
            ]
        data.append(entry)
    Path("outputs/vindr_review/reader_review.json").write_text(
        json.dumps(data, indent=2), encoding="utf8", newline="\r\n"
    )
    print(len(data), sum(d["no_finding_disagreement"] for d in data))


if __name__ == "__main__":
    main()
