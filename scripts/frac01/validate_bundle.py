"""Validate the local FRAC-01 v1 bundle and summarize label support by split."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("outputs/frac01_v1")
V1 = "a823cbf0ab8969947957e88a22b9dae1a977018fd32b81318e27c096badc7af8"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate(split: dict, labels: dict, ct: dict) -> dict:
    images = labels["images"]
    parts = split["partitions"]
    digest = hashlib.sha256(
        json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    require(digest == V1 == split["partitions_sha256"], "Unexpected partition digest")
    require(
        split["training_status"] == ct["training_status"] == "BLOCKED",
        "Training not authorized",
    )
    require(
        labels["provenance"]["policy"]["iou_threshold"] == 0.5, "Unexpected IoU policy"
    )
    official = set(split["official_test"]["image_ids"])
    require(
        len(official) == 3000
        and official == {i for i, x in images.items() if x["source_split"] == "test"},
        "Official test mismatch",
    )
    require(
        len(images) == 18000
        and sum(len(images[i]["test_consensus_boxes_384"]) for i in official) == 17,
        "Unexpected label roster",
    )
    seen = set(official)
    counts = {}
    queue = []
    for part, ids in parts.items():
        require(
            not seen.intersection(ids) and len(ids) == len(set(ids)),
            "Partition leakage",
        )
        seen.update(ids)
        stats = Counter()
        for i in ids:
            x = images[i]
            require(
                x["source_split"] == "train" and not x["malformed_rows"],
                "Invalid internal member",
            )
            group = x["label_group"]
            require(
                group
                in {
                    "positive_consensus",
                    "positive_needs_review",
                    "positive_single_reader_only",
                    "consensus_no_finding",
                    "hard_negative_other_findings",
                },
                "Unresolved negative label",
            )
            stats[group] += 1
            require(
                bool(x["fracture_boxes_384"]) == group.startswith("positive_"),
                "Box/label mismatch",
            )
            if not x["fracture_boxes_384"]:
                continue
            stats["positive"] += 1
            votes = x["reader_votes"]["rib_fracture_readers"]
            stats[f"readers_{votes}"] += 1
            comps = x["iou_components"]
            stats["total_components"] += len(comps)
            clean = 0
            for c in comps:
                expected_supported = (
                    c["distinct_reader_count"] >= 2
                    and not c["is_transitive"]
                    and not c["has_repeated_reader"]
                    and not x["review_flags"]["no_finding_disagreement"]
                )
                require(
                    c["is_protocol_supported"] is expected_supported
                    and (c["support_type"] == "consensus") is expected_supported,
                    "Component support policy mismatch",
                )
                if expected_supported:
                    clean += 1
            require(
                (group == "positive_consensus") is (clean > 0),
                "Positive label_group policy mismatch",
            )
            stats["supported_components"] += clean
            stats["images_with_supported_component"] += int(clean > 0)
            if clean < len(comps):
                queue.append(
                    {
                        "image_id": i,
                        "partition": part,
                        "reader_count": votes,
                        "flags": x["review_flags"],
                    }
                )
        require(
            stats["positive"] == split["positive_counts"][part],
            "Positive count mismatch",
        )
        require(
            all(
                stats[f"readers_{k}"] == v
                for k, v in split["positive_reader_counts"][part].items()
            ),
            "Reader support mismatch",
        )
        counts[part] = dict(stats)
    cases = ct["cases"]
    require(
        len(cases) == 500
        and sum(x["instances"] for x in cases.values()) == 4422
        and sum(x["valid_pa"] for x in cases.values()) == 489,
        "CT summary mismatch",
    )
    require(
        all(x.get("s1_split") in {"train", "val", "excluded"} for x in cases.values())
        and not any(
            x.get("s1_split") == "excluded" and x["valid_pa"] for x in cases.values()
        ),
        "CT S1 split metadata mismatch",
    )
    return {
        "training_status": "BLOCKED",
        "partitions_sha256": digest,
        "partitions": counts,
        "review_queue": queue,
    }


def main() -> None:
    files = {
        n: (ROOT / f"{n}.json").read_bytes() for n in ("split", "labels", "ct_geometry")
    }
    result = validate(*(json.loads(data) for data in files.values()))
    result["file_sha256"] = {
        n: hashlib.sha256(data).hexdigest() for n, data in files.items()
    }
    (ROOT / "validation.json").write_bytes(
        (json.dumps(result, indent=2) + "\n").encode()
    )
    print(result["partitions"], len(result["review_queue"]), result["file_sha256"])


if __name__ == "__main__":
    main()
