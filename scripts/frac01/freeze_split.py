"""Freeze the reviewed FRAC-01 v1 cohort locally, with no training authorization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

PARTITIONS = ("train", "val", "test")
SEED = 42
ELIGIBLE = 14_640
TOTALS = dict(zip(PARTITIONS, (10_248, 2_196, 2_196), strict=True))
POSITIVE_TOTALS = dict(zip(PARTITIONS, (62, 13, 13), strict=True))
# Largest-remainder quotas for each reader stratum using the 62:13:13 target.
READER_QUOTAS = {1: (35, 7, 7), 2: (14, 3, 3), 3: (13, 3, 3)}
EXCLUSION_KEYS = (
    "s0_review_train",
    "quarantined_duplicate_train",
    "original_box_exclusions",
    "resized_box_exclusions",
)
INPUT_SHA256 = {
    "review_split": "99afc52e91c33ad049d4179f489580f815a4f15c277fc2a787104031419e3c30",
    "reader_review": "1ec9c7bf5dbc43e6bb4ccdf08d8e3449cf426352217f5b946ec255009219cadc",
    "annotations_train": "31de3c771dd1a222a59c16e60450efcc4d04dfa688a62227997fe19c77cde406",
    "annotations_test": "23be546c210c5560433247d9a8caa8573468d24a4a30e671e580962650e682dd",
}
INPUT_SHA256_MODE = {
    "review_split": "canonical_json",
    "reader_review": "canonical_json",
    "annotations_train": "raw_bytes",
    "annotations_test": "raw_bytes",
}


def sha256_json(value: object) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _checked_bytes(path: Path, source: str) -> bytes:
    raw = path.read_bytes()
    observed = hashlib.sha256(raw).hexdigest()
    expected = INPUT_SHA256[source]
    if observed != expected:
        raise ValueError(
            f"{source} SHA-256 mismatch: expected {expected}, got {observed}"
        )
    return raw


def _checked_json(path: Path, source: str) -> Any:
    value = json.loads(path.read_text(encoding="utf-8"))
    observed = sha256_json(value)
    expected = INPUT_SHA256[source]
    if observed != expected:
        raise ValueError(
            f"{source} canonical JSON SHA-256 mismatch: expected {expected}, got {observed}"
        )
    return value


def _unique_ids(values: object, name: str) -> set[str]:
    if not isinstance(values, list) or not all(
        isinstance(item, str) and item.strip() and item == item.strip()
        for item in values
    ):
        raise ValueError(f"{name} must contain a list of non-empty image IDs")
    ids = set(values)
    if len(values) != len(ids):
        raise ValueError(f"{name} contains duplicate image IDs")
    return ids


def _read_annotations(
    raw: bytes, *, has_readers: bool
) -> tuple[set[str], dict[str, set[str]]]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    required = {"image_id", "class_name"}
    if has_readers:
        required.add("rad_id")
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("Official annotation CSV is missing required columns")
    ids: set[str] = set()
    positives: dict[str, set[str]] = defaultdict(set)
    for row in reader:
        image_id = (row["image_id"] or "").strip()
        class_name = (row["class_name"] or "").strip()
        if not image_id or not class_name:
            raise ValueError("Official annotation CSV has a missing image ID or class")
        ids.add(image_id)
        if class_name == "Rib fracture":
            radiologist = (row["rad_id"] or "").strip() if has_readers else ""
            if has_readers and not radiologist:
                raise ValueError(
                    "Official train fracture annotation is missing a reader"
                )
            positives[image_id].add(radiologist)
    return ids, dict(positives)


def _reader_counts(
    review: list[dict[str, Any]], official: dict[str, set[str]]
) -> dict[str, int]:
    ids = _unique_ids([row["image_id"] for row in review], "reader review")
    if ids != official.keys():
        raise ValueError("Reader review does not match the official train positives")
    counts = {row["image_id"]: row["positive_readers"] for row in review}
    if any(type(n) is not int or n not in READER_QUOTAS for n in counts.values()):
        raise ValueError("Reader review count must be the integer 1, 2 or 3")
    if any(count != len(official[image_id]) for image_id, count in counts.items()):
        raise ValueError(
            "Reader review counts differ from distinct official annotators"
        )
    return counts


def _review_exclusions(
    review: dict[str, Any], train: set[str], test: set[str]
) -> tuple[set[str], set[str], set[str]]:
    train_lists = {name: _unique_ids(review[name], name) for name in EXCLUSION_KEYS}
    excluded = set().union(*train_lists.values())
    if not excluded <= train:
        raise ValueError("Review exclusion contains an ID outside official train")
    test_review = _unique_ids(review["s0_review_official_test"], "official test review")
    if not test_review <= test:
        raise ValueError("Official test review contains an ID outside official test")

    duplicate_ids: set[str] = set()
    for group in review["identical_png_groups"].values():
        ids = _unique_ids(group, "identical PNG group")
        if len(ids) < 2 or ids & duplicate_ids or not ids <= train | test:
            raise ValueError(
                "Review contains an invalid or overlapping PNG duplicate group"
            )
        duplicate_ids.update(ids)
    if duplicate_ids & train != train_lists["quarantined_duplicate_train"]:
        raise ValueError("Duplicate PNG train copies do not match quarantine")
    candidate = review["candidate_splits"]
    quarantine = set().union(*(train_lists[name] for name in EXCLUSION_KEYS[1:]))
    if candidate["excluded_overlap_count"] != len(
        train_lists["s0_review_train"]
    ) or candidate["excluded_quarantined_count"] != len(quarantine):
        raise ValueError(
            "Review candidate exclusion counts do not match the listed IDs"
        )
    return excluded, test_review, duplicate_ids & test


def _validated_partitions(
    review: dict[str, Any], train: set[str], excluded: set[str]
) -> dict[str, set[str]]:
    candidate = review["candidate_splits"]
    if candidate["seed"] != SEED:
        raise ValueError("Review candidate split does not use seed 42")
    partitions = candidate["partitions"]
    if set(partitions) != set(PARTITIONS):
        raise ValueError("Review candidate partitions must be train, val and test")
    if candidate["sha256"] != sha256_json(partitions):
        raise ValueError("Review candidate partition SHA-256 mismatch")

    groups = {name: _unique_ids(partitions[name], name) for name in PARTITIONS}
    eligible = set().union(*groups.values())
    if len(eligible) != sum(map(len, groups.values())):
        raise ValueError("Review candidate partitions overlap")
    if not eligible <= train:
        raise ValueError("Review candidates must belong to the official train cohort")
    if eligible & excluded:
        raise ValueError("Review candidates contain a quarantined or overlap ID")
    counts = {name: len(ids) for name, ids in groups.items()}
    if len(eligible) != ELIGIBLE or counts != TOTALS or candidate["counts"] != counts:
        raise ValueError(
            "Review candidates differ from the locked v1 membership counts"
        )
    return groups


def _assign_positives(
    positives: set[str], counts: dict[str, int]
) -> tuple[dict[str, set[str]], dict[str, dict[str, int]]]:
    rng = random.Random(SEED)
    assignments: dict[str, set[str]] = {name: set() for name in PARTITIONS}
    summary: dict[str, dict[str, int]] = {name: {} for name in PARTITIONS}
    for readers, quotas in READER_QUOTAS.items():
        members = sorted(image for image in positives if counts[image] == readers)
        if len(members) != sum(quotas):
            raise ValueError(
                f"Unexpected eligible positive count for {readers} reader(s)"
            )
        rng.shuffle(members)
        start = 0
        for name, quota in zip(PARTITIONS, quotas, strict=True):
            assignments[name].update(members[start : start + quota])
            summary[name][str(readers)] = quota
            start += quota
    return assignments, summary


def build_manifest(
    review: dict[str, Any],
    reader_review: list[dict[str, Any]],
    annotations_train: bytes,
    annotations_test: bytes,
) -> dict[str, Any]:
    """Validate the reviewed roster, then reassign only its positive images."""
    train, official_positives = _read_annotations(annotations_train, has_readers=True)
    test, test_positives = _read_annotations(annotations_test, has_readers=False)
    if train & test or len(train) != 15_000 or len(test) != 3_000:
        raise ValueError(
            "Expected 15,000 official train and 3,000 disjoint official test images"
        )
    if len(official_positives) != 90 or len(test_positives) != 11:
        raise ValueError("Unexpected official Rib fracture image counts")
    reader_counts = _reader_counts(reader_review, official_positives)
    excluded, test_review, test_duplicates = _review_exclusions(review, train, test)
    original = _validated_partitions(review, train, excluded)

    eligible = set().union(*original.values())
    positives = set(reader_counts) - excluded
    if positives != eligible & reader_counts.keys() or len(positives) != 88:
        raise ValueError(
            "Eligible reviewed positives differ from the locked 88-image roster"
        )
    if {
        name: len(ids & positives) for name, ids in original.items()
    } != POSITIVE_TOTALS:
        raise ValueError("Review candidate positive totals differ from v1")

    assigned, reader_summary = _assign_positives(positives, reader_counts)
    if {name: len(ids) for name, ids in assigned.items()} != POSITIVE_TOTALS:
        raise ValueError("Reader-stratified positive totals differ from v1")
    partitions = {
        name: sorted((original[name] - positives) | assigned[name])
        for name in PARTITIONS
    }
    members = [image for ids in partitions.values() for image in ids]
    if len(members) != ELIGIBLE or set(members) != eligible:
        raise ValueError("Frozen partitions changed the eligible roster or overlap")

    manifest = {
        "version": "frac01_v1",
        "training_status": "BLOCKED",
        "seed": SEED,
        "grouping": "image_id_only_patient_identity_unavailable",
        "partitions": partitions,
        "counts": TOTALS,
        "positive_counts": POSITIVE_TOTALS,
        "negative_counts": {
            name: TOTALS[name] - POSITIVE_TOTALS[name] for name in PARTITIONS
        },
        "positive_reader_counts": reader_summary,
        "official_test": {
            "image_ids": sorted(test),
            "count": len(test),
            "positive_count": len(test_positives),
            "possible_s0_overlap_ids": sorted(test_review),
            "duplicate_png_ids": sorted(test_duplicates),
        },
        "provenance": {
            "inputs_sha256": dict(INPUT_SHA256),
            "inputs_sha256_mode": dict(INPUT_SHA256_MODE),
            "review_partitions_sha256": review["candidate_splits"]["sha256"],
            "review_excluded_train_count": len(excluded),
            "selection": (
                "Preserve exact eligible roster and per-partition negatives; "
                "sort then shuffle positives with seed 42 within reader strata."
            ),
        },
        "partitions_sha256": sha256_json(partitions),
    }
    manifest["sha256"] = sha256_json(manifest)
    return manifest


def write_immutable(path: Path, payload: bytes) -> bool:
    """Publish a complete file atomically without replacing a different version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
    try:
        with staged.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise FileExistsError(
                    f"Refusing to replace a different freeze at {path}"
                ) from None
            return False
    finally:
        staged.unlink()
    return True


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review-split",
        type=Path,
        default=root / "outputs/k384_review/review_split.json",
    )
    parser.add_argument(
        "--reader-review",
        type=Path,
        default=root / "outputs/vindr_review/reader_review.json",
    )
    parser.add_argument(
        "--annotations-dir", type=Path, default=root / "data/vindr-cxr/annotations"
    )
    parser.add_argument(
        "--output", type=Path, default=root / "outputs/frac01_v1/split.json"
    )
    args = parser.parse_args()

    try:
        manifest = build_manifest(
            _checked_json(args.review_split, "review_split"),
            _checked_json(args.reader_review, "reader_review"),
            _checked_bytes(
                args.annotations_dir / "annotations_train.csv", "annotations_train"
            ),
            _checked_bytes(
                args.annotations_dir / "annotations_test.csv", "annotations_test"
            ),
        )
        payload = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        created = write_immutable(args.output, payload)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")

    state = "created" if created else "verified existing"
    print(f"{state}: {args.output}")
    print(f"counts={manifest['counts']} positive_counts={manifest['positive_counts']}")
    print(
        f"partitions_sha256={manifest['partitions_sha256']} sha256={manifest['sha256']}"
    )


if __name__ == "__main__":
    main()
