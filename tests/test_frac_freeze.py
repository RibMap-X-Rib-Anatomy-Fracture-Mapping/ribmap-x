import hashlib
from pathlib import Path
from typing import Any

import pytest

from scripts.frac01 import freeze_split as freeze


@pytest.fixture
def staged() -> tuple[dict[str, Any], list[dict[str, Any]], bytes, bytes]:
    train = [f"tr{i:05}" for i in range(15_000)]
    test = [f"te{i:05}" for i in range(3_000)]
    positive_reader_counts = [1] * 49 + [2] * 20 + [3] * 19 + [2] * 2
    readers = [
        {"image_id": image, "positive_readers": n}
        for image, n in zip(train, positive_reader_counts)
    ]
    positives, negatives = train[:88], train[90:14642]
    partitions = {}
    positive_start = negative_start = 0
    for name in freeze.PARTITIONS:
        p = freeze.POSITIVE_TOTALS[name]
        n = freeze.TOTALS[name] - p
        partitions[name] = (
            positives[positive_start : positive_start + p]
            + negatives[negative_start : negative_start + n]
        )
        positive_start += p
        negative_start += n

    review = {
        "candidate_splits": {
            "seed": 42,
            "counts": dict(freeze.TOTALS),
            "partitions": partitions,
            "sha256": freeze.sha256_json(partitions),
            "excluded_overlap_count": 2,
            "excluded_quarantined_count": 2,
        },
        "s0_review_train": train[88:90],
        "s0_review_official_test": [test[1]],
        "quarantined_duplicate_train": [train[-1]],
        "original_box_exclusions": [train[-2]],
        "resized_box_exclusions": [],
        "identical_png_groups": {"example": [train[-1], test[0]]},
    }
    raw_train = ["image_id,rad_id,class_name"]
    for i, image in enumerate(train):
        if i < len(positive_reader_counts):
            raw_train.extend(
                f"{image},R{reader},Rib fracture"
                for reader in range(positive_reader_counts[i])
            )
        else:
            raw_train.append(f"{image},R0,No finding")
    raw_test = ["image_id,class_name"]
    raw_test.extend(
        f"{image},{'Rib fracture' if i < 11 else 'No finding'}"
        for i, image in enumerate(test)
    )
    return review, readers, "\n".join(raw_train).encode(), "\n".join(raw_test).encode()


def test_freeze_changes_only_positive_membership_and_reproduces(staged):
    review, readers, train, test = staged
    frozen = freeze.build_manifest(*staged)
    assert frozen == freeze.build_manifest(review, readers[::-1], train, test)
    assert frozen["training_status"] == "BLOCKED"
    assert frozen["counts"] == {"train": 10248, "val": 2196, "test": 2196}
    assert frozen["positive_counts"] == {"train": 62, "val": 13, "test": 13}
    expected = {
        "train": {"1": 35, "2": 14, "3": 13},
        "val": {"1": 7, "2": 3, "3": 3},
        "test": {"1": 7, "2": 3, "3": 3},
    }
    assert frozen["positive_reader_counts"] == expected

    original = review["candidate_splits"]["partitions"]
    result = frozen["partitions"]
    counts = {row["image_id"]: row["positive_readers"] for row in readers}
    assert set().union(*original.values()) == set().union(*result.values())
    for name, ids in result.items():
        assert set(ids) - counts.keys() == set(original[name]) - counts.keys()
        assert sum(counts.get(image) == 3 for image in ids) == expected[name]["3"]
    holdout = frozen["official_test"]
    assert len(holdout["image_ids"]) == 3000
    assert holdout["positive_count"] == 11
    assert holdout["possible_s0_overlap_ids"] == ["te00001"]
    assert holdout["duplicate_png_ids"] == ["te00000"]
    assert set(holdout["image_ids"]).isdisjoint(set().union(*result.values()))
    assert frozen["partitions_sha256"] == freeze.sha256_json(result)
    digest = frozen.pop("sha256")
    assert digest == freeze.sha256_json(frozen)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ("te00001", "official train cohort"),
        ("tr00088", "quarantined or overlap ID"),
        ("tr00062", "partitions overlap"),
    ],
)
def test_guard_rejects_leakage_even_if_nested_digest_is_recomputed(
    staged, replacement, message
):
    candidate = staged[0]["candidate_splits"]
    partitions = candidate["partitions"]
    partitions["train"][-1] = replacement
    candidate["sha256"] = freeze.sha256_json(partitions)
    with pytest.raises(ValueError, match=message):
        freeze.build_manifest(*staged)


def test_candidate_sha256_is_verified(staged):
    staged[0]["candidate_splits"]["partitions"]["train"].reverse()
    with pytest.raises(ValueError, match="partition SHA-256 mismatch"):
        freeze.build_manifest(*staged)


def test_reader_review_must_match_distinct_official_radiologists(staged):
    staged[1][0]["positive_readers"] = 2
    with pytest.raises(ValueError, match="distinct official annotators"):
        freeze.build_manifest(*staged)


def test_raw_input_sha256_and_canonical_json_invariance(tmp_path: Path, monkeypatch):
    csv_path = tmp_path / "annotations_train.csv"
    raw = b"image_id,rad_id,class_name\nimg1,R1,No finding\n"
    monkeypatch.setitem(
        freeze.INPUT_SHA256, "annotations_train", hashlib.sha256(raw).hexdigest()
    )
    csv_path.write_bytes(raw)
    assert freeze._checked_bytes(csv_path, "annotations_train") == raw
    csv_path.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="annotations_train SHA-256 mismatch"):
        freeze._checked_bytes(csv_path, "annotations_train")

    json_path = tmp_path / "review.json"
    obj = {"b": 2, "a": [1, 2]}
    monkeypatch.setitem(freeze.INPUT_SHA256, "review_split", freeze.sha256_json(obj))
    json_path.write_bytes(b'{\r\n  "b": 2,\r\n  "a": [1, 2]\r\n}\r\n')
    assert freeze._checked_json(json_path, "review_split") == obj
    json_path.write_bytes(b'{"a":[1,2],"b":2}\n')
    assert freeze._checked_json(json_path, "review_split") == obj
    json_path.write_bytes(b'{"a":[1,3],"b":2}\n')
    with pytest.raises(
        ValueError, match="review_split canonical JSON SHA-256 mismatch"
    ):
        freeze._checked_json(json_path, "review_split")


def test_immutable_writer_accepts_identical_retry_and_rejects_a_change(tmp_path: Path):
    path = tmp_path / "split.json"
    assert freeze.write_immutable(path, b"original")
    assert not freeze.write_immutable(path, b"original")
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        freeze.write_immutable(path, b"changed")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]
