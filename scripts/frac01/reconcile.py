"""Build an image-level review split after CSV, ZIP and S0 content QA."""

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ribmapx.detection.audit import build_candidate_splits


def find_duplicates(
    archive: Path, train: set[str], test: set[str]
) -> dict[str, list[str]]:
    """Screen by CRC and uncompressed length, then verify identical PNG bytes."""
    index = defaultdict(list)
    seen = set()
    expected = train | test
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            name = Path(entry.filename)
            if name.suffix.lower() != ".png":
                continue
            if name.stem in seen or name.stem not in expected:
                raise ValueError("Duplicate or unexpected PNG identifier")
            seen.add(name.stem)
            index[entry.CRC, entry.file_size].append(entry)
        if seen != train | test:
            raise ValueError("Incomplete PNG coverage")
        matches = {}
        for items in index.values():
            if len(items) < 2:
                continue
            for item in items:
                digest = hashlib.sha256(source.read(item)).hexdigest()
                matches.setdefault(digest, []).append(Path(item.filename).stem)
    return {k: sorted(v) for k, v in matches.items() if len(v) > 1}


def invalid_boxes(
    path: Path, expected: set[str] | None = None, rows: int | None = None
) -> set[str]:
    seen = set()
    count = 0
    bad = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            count += 1
            seen.add(row["image_id"])
            if row["class_name"] == "No finding":
                continue
            if not all(
                0 <= float(row[a + "_min"]) < float(row[a + "_max"]) <= 384
                for a in "xy"
            ):
                bad.add(row["image_id"])
    if expected is not None and (seen != expected or count != rows):
        raise ValueError("Resized CSV coverage mismatch")
    return bad


def reconcile(csv_audit: dict, overlap: dict, archive: Path, resized: Path) -> dict:
    if not overlap["coverage"]["full_csv_coverage"]:
        raise ValueError(
            "Pilot rankings cannot determine exclusions for the full split"
        )
    strata = csv_audit["train_audit"]["negative_stratification"]
    train = set().union(*strata["ids"].values())
    test = set().union(
        *csv_audit["test_audit"]["negative_stratification"]["ids"].values()
    )
    if train & test or len(train) != 15000 or len(test) != 3000:
        raise ValueError("Expected disjoint official train/test cohorts")
    if overlap["coverage"]["dimensions"] != {"384x384": 18000}:
        raise ValueError("Expected 18,000 decoded 384-square images")
    groups = find_duplicates(archive, train, test)
    # Preserve the official test. Quarantine both sides of within-train duplicate
    # pairs until label conflicts and provenance have been reviewed.
    duplicate_ids = train & set().union(*groups.values())
    original = set(
        csv_audit["invalid_box_quarantine"]["train"]["quarantined_image_ids"]
    )
    bad = invalid_boxes(
        resized,
        train,
        csv_audit["provenance"]["inputs"]["annotations_train"]["row_count"],
    )
    if not bad <= train:
        raise ValueError("Unknown training ID in QA exclusions")
    ranked = overlap["s0_ranked_candidates"]
    if len({r["s0_image_id"] for r in ranked}) != 245:
        raise ValueError("Incomplete S0 roster")
    ambiguity_margin = float(
        overlap.get("calibration", {}).get("runner_up_margin", 0.02)
    )
    flagged: set[str] = set()
    for record in ranked:
        status = record["review_priority"]
        if status == "weak_ranked_candidate":
            continue
        matches = record["ranked_matches"]
        flagged.add(matches[0]["kaggle_image_id"])
        gap = record.get("best_minus_runner_up")
        if (
            status == "possible_overlap_review"
            and gap is not None
            and gap < ambiguity_margin
            and len(matches) > 1
        ):
            flagged.add(matches[1]["kaggle_image_id"])
    flagged.update(csv_audit["s0_overlap_audit"]["all_overlap_cxr_ids"])
    test_s0 = csv_audit.get("test_audit", {}).get("s0_overlap_audit")
    if isinstance(test_s0, dict):
        flagged.update(test_s0.get("all_overlap_cxr_ids", ()))
    if not flagged <= train | test:
        raise ValueError("S0 ranking references unknown image")
    result = build_candidate_splits(
        strata,
        flagged & train,
        excluded_quarantined_ids=original | bad | duplicate_ids,
        seed=42,
    )
    return {
        "training_status": "BLOCKED",
        "candidate_splits": result,
        "identical_png_groups": groups,
        "quarantined_duplicate_train": sorted(duplicate_ids),
        "original_box_exclusions": sorted(original),
        "resized_box_exclusions": sorted(bad),
        "s0_review_train": sorted(flagged & train),
        "s0_review_official_test": sorted(flagged & test),
        "limitations": [
            "Top-ranked S0 candidates (plus runner-up when possible_overlap_review gap < 0.02) require confirmation.",
            "29/245 S0 queries remain weak_ranked_candidate and 6/49 S0 holdout queries were not confirmed by the 0.80 high-pass screen.",
            "No patient-level clearance or protocol approval.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/vindr-cxr/k384.zip"))
    parser.add_argument("--review", type=Path, default=Path("outputs/vindr_review"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/k384_review"))
    args = parser.parse_args()
    result = reconcile(
        json.loads((args.review / "feasibility_report.json").read_bytes()),
        json.loads((args.output_dir / "k384_overlap.json").read_bytes()),
        args.archive,
        args.review / "train_384.csv",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "review_split.json").write_bytes(
        (json.dumps(result, indent=2) + "\n").encode("utf-8")
    )
    print(result["candidate_splits"]["stratum_breakdown"])


if __name__ == "__main__":
    main()
