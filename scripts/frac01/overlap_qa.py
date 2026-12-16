"""Rank local Kaggle VinDr-CXR images against the 245 frozen S0 images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

# Keep decoding threads separate from the batched NCC matrix multiplication.
for thread_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(thread_var, "4")

from typing import Self

import cv2
import numpy as np

PARTITIONS = ("train", "val", "test")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
RIB = "Rib fracture"
INTENSITY_WEIGHT = 0.55
AMBIGUITY_MARGIN = 0.02
MAX_IMAGE_BYTES = 64 * 1024 * 1024


def print_progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class ImageSource:
    """Read files or ZIP members directly, with no extraction."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.archive = None if path.is_dir() else zipfile.ZipFile(path)
        self.sizes = (
            {
                member.filename: member.file_size
                for member in self.archive.infolist()
                if not member.is_dir()
            }
            if self.archive
            else {}
        )
        if self.archive:
            duplicate_names = Counter(
                member.filename
                for member in self.archive.infolist()
                if not member.is_dir()
            )
            if any(n > 1 for n in duplicate_names.values()):
                self.archive.close()
                raise ValueError("Archive contains duplicate member names")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        if self.archive:
            self.archive.close()

    def names(self) -> Iterable[str]:
        if self.archive:
            return self.sizes.keys()
        return (
            file.relative_to(self.path).as_posix()
            for file in self.path.rglob("*")
            if file.is_file()
        )

    def decode(self, name: str) -> np.ndarray:
        if self.archive:
            if self.sizes[name] > MAX_IMAGE_BYTES:
                raise ValueError("Image member exceeds size cap")
            raw = self.archive.read(name)
        else:
            path = self.path / name
            if path.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("Image file exceeds size cap")
            raw = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("Could not decode image")
        if image.ndim == 3:
            if image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            elif image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                raise ValueError("Unsupported number of image channels")
        if image.ndim != 2 or min(image.shape) < 16:
            raise ValueError("Unsupported image dimensions")
        return image


def fold_stem(name: str) -> str:
    stem = PurePosixPath(name).stem.casefold()
    for suffix in (".dicom", ".dcm"):
        if stem.endswith(suffix):
            return stem.removesuffix(suffix)
    return stem


def image_index(source: ImageSource) -> dict[str, list[str]]:
    index = defaultdict(list)
    for name in source.names():
        if PurePosixPath(name).suffix.casefold() in EXTENSIONS:
            index[fold_stem(name)].append(name)
    return index


def load_s0(path: Path) -> tuple[list[tuple[str, str, str]], str]:
    manifest = json.loads(path.read_bytes())
    declared = manifest.pop("sha256", None)
    canonical = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != declared:
        raise ValueError("Frozen S0 manifest checksum mismatch")

    members = []
    seen = set()
    for partition in PARTITIONS:
        for image_id in manifest["partitions"][partition]:
            if image_id in seen:
                raise ValueError("Frozen S0 partitions have overlapping image IDs")
            seen.add(image_id)
            member_path = manifest["records"][image_id]["path"].replace("\\", "/")
            members.append((partition, image_id, fold_stem(member_path)))
    if set(manifest["records"]) != seen:
        raise ValueError("Frozen S0 partitions do not cover all manifest records")
    if len({stem for _, _, stem in members}) != len(members):
        raise ValueError("Frozen S0 manifest contains duplicate image basenames")
    return members, declared


def read_taxonomy(path: Path) -> tuple[set[str], set[str]]:
    images = set()
    rib = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"image_id", "class_name"} <= set(
            reader.fieldnames
        ):
            raise ValueError(f"Missing annotation fields in {path.name}")
        for row in reader:
            image_id = row["image_id"].strip().casefold()
            if not image_id:
                raise ValueError(f"Empty image ID in {path.name}")
            images.add(image_id)
            if row["class_name"] == RIB:
                rib.add(image_id)
    return images, rib


def load_kaggle_metadata(
    original_dir: Path, resized_dir: Path
) -> dict[str, tuple[str, bool]]:
    index = {}
    for source_split in ("train", "test"):
        original = original_dir / f"annotations_{source_split}.csv"
        resized = resized_dir / f"{source_split}_384.csv"
        images, rib = read_taxonomy(original)
        resized_images, resized_rib = read_taxonomy(resized)
        if images != resized_images or rib != resized_rib:
            raise ValueError(
                f"Original and resized {source_split} CSV ID/positive sets differ"
            )
        for image_id in images:
            if image_id in index:
                raise ValueError("Kaggle official train and test image IDs overlap")
            index[image_id] = (source_split, image_id in rib)
    return index


def unit_vector(image: np.ndarray) -> np.ndarray:
    vector = image.astype(np.float32, copy=True).ravel()
    vector -= float(vector.mean())
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-5:
        raise ValueError("Degenerate normalized thumbnail")
    return vector / norm


def features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Stretch both inputs to a square, matching the 384 resize convention.
    thumb = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    interior = thumb[4:-4, 4:-4].astype(np.float32)
    low, high = np.percentile(interior, (2, 98))
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("Degenerate image intensity range")
    interior = np.clip(interior, low, high)
    luma = cv2.resize(interior, (32, 32), interpolation=cv2.INTER_AREA)
    detail = luma - cv2.GaussianBlur(luma, (0, 0), 1.35)
    return unit_vector(luma), unit_vector(detail)


def features_stacked(items: Iterable[tuple]) -> tuple[np.ndarray, ...]:
    return tuple(
        np.stack(channel).astype(np.float32, copy=False) for channel in zip(*items)
    )


def ncc(reference: tuple, search: tuple) -> tuple[np.ndarray, ...]:
    luminance = reference[0] @ search[0].T
    detail = reference[1] @ search[1].T
    combined = INTENSITY_WEIGHT * luminance + (1 - INTENSITY_WEIGHT) * detail
    return np.abs(combined), combined, luminance, detail


def references(source: ImageSource, roster: list, workers: int) -> tuple:
    index = image_index(source)

    def prepare(record: tuple[str, str, str]) -> tuple:
        _, image_id, stem = record
        names = index.get(stem, [])
        if len(names) != 1:
            raise ValueError(
                f"Expected one S0 image member for {image_id}, found {len(names)}"
            )
        image = source.decode(names[0])
        small = cv2.resize(image, (384, 384), interpolation=cv2.INTER_AREA)
        lo, hi = np.percentile(small, (1, 99))
        if hi <= lo:
            raise ValueError("S0 image calibration lacks contrast")
        contrast = np.clip((small.astype(np.float32) - lo) / (hi - lo), 0, 1)
        # Two known-match controls exercise inversion, nonlinear windowing, and crop.
        inverted = np.rint(255 * (1 - contrast**0.8)).astype(np.uint8)
        cropped = np.rint(255 * contrast[8:-15, 13:-5] ** 1.2).astype(np.uint8)
        return features(image), features(inverted), features(cropped)

    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for prepared in executor.map(prepare, roster):
            results.append(prepared)
            if len(results) % 50 == 0:
                print_progress(
                    f"S0 reference and controls {len(results)}/{len(roster)}"
                )
    return tuple(features_stacked(items) for items in zip(*results))


def distribution(values: np.ndarray) -> dict:
    return {
        key: round(float(number), 6)
        for key, number in zip(
            ("min", "p05", "p50", "p95", "p99", "max"),
            np.percentile(values, (0, 5, 50, 95, 99, 100)),
        )
    }


def calibrate(reference: tuple, inverted: tuple, cropped: tuple) -> dict:
    n = len(reference[0])
    if n < 2:
        raise ValueError("At least two S0 references are required to calibrate ranking")
    stats = {}
    impostors = []
    true_scores = {}
    for name, anchor in (
        ("native", reference),
        ("384_inverted_windowed", inverted),
        ("cropped_windowed_stress", cropped),
    ):
        values = ncc(anchor, reference)[0]
        if name != "native":
            true_scores[name] = np.diag(values).copy()
        rows = values.copy()
        np.fill_diagonal(rows, -np.inf)
        wrong = rows.max(axis=1)
        impostors.append(wrong)
        stats[name] = {"nearest_other_s0": distribution(wrong)}
        if name in true_scores:
            true = true_scores[name]
            stats[name].update(
                {
                    "known_same_image": distribution(true),
                    "known_match_strictly_ranked_first": int(np.sum(true > wrong)),
                }
            )

    maximum_wrong = np.maximum.reduce(impostors)
    high = max(
        float(maximum_wrong.max()),
        float(np.percentile(true_scores["384_inverted_windowed"], 5)),
    )
    review = float(np.percentile(maximum_wrong, 95))
    return {
        "reference_count": n,
        "controls": stats,
        "pooled_nearest_other_s0": distribution(maximum_wrong),
        "review_score": review,
        "high_similarity_score": high,
        "runner_up_margin": AMBIGUITY_MARGIN,
        "interpretation": (
            "Ranking thresholds calibrated against transformed S0 copies and distinct S0 "
            "image IDs. The 18,000-image search and source-conversion differences can change "
            "false match and miss rates. Scores are not duplicate probabilities."
        ),
    }


def batches(items: Iterable, size: int) -> Iterator[list]:
    iterator = iter(items)
    while batch := list(itertools.islice(iterator, size)):
        yield batch


def rank_candidates(
    source: ImageSource,
    metadata: dict,
    reference: tuple,
    workers: int,
    batch_size: int,
    top_k: int,
) -> tuple[list, dict, set[str]]:
    index = image_index(source)
    names = []
    errors = []
    ignored = 0
    for image_id, member_names in sorted(index.items()):
        if image_id not in metadata:
            ignored += len(member_names)
        elif len(member_names) != 1:
            errors.append(
                {"kaggle_image_id": image_id, "error": "ambiguous member names"}
            )
        else:
            names.append((image_id, member_names[0]))

    def prepare(item: tuple[str, str]) -> tuple:
        image_id, member = item
        try:
            image = source.decode(member)
            return image_id, features(image), tuple(image.shape), None
        except (
            OSError,
            ValueError,
            RuntimeError,
            cv2.error,
            zipfile.BadZipFile,
        ) as exc:
            return image_id, None, (), str(exc)

    top = [[] for _ in reference[0]]
    dimensions = Counter()
    checked = Counter()
    successful_ids = set()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for batch_number, batch in enumerate(batches(names, batch_size), 1):
            prepared = []
            for image_id, embedding, shape, error in executor.map(prepare, batch):
                if error is not None:
                    errors.append({"kaggle_image_id": image_id, "error": error})
                else:
                    prepared.append((image_id, embedding))
                    dimensions[f"{shape[1]}x{shape[0]}"] += 1
                    checked[metadata[image_id][0]] += 1
                    successful_ids.add(image_id)
            if not prepared:
                continue
            scores, signed, luma, detail = ncc(
                reference, features_stacked([x[1] for x in prepared])
            )
            shortlist = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
            for row, indices in enumerate(shortlist):
                found = top[row]
                for col in indices:
                    image_id = prepared[col][0]
                    polarity = -1 if signed[row, col] < 0 else 1
                    split, rib_positive = metadata[image_id]
                    found.append(
                        {
                            "kaggle_image_id": image_id,
                            "kaggle_split": split,
                            "kaggle_rib_positive": rib_positive,
                            "score": float(scores[row, col]),
                            "luminance_ncc": float(luma[row, col]) * polarity,
                            "detail_ncc": float(detail[row, col]) * polarity,
                            "polarity": "inverted" if polarity < 0 else "same",
                        }
                    )
                found.sort(key=lambda m: (-m["score"], m["kaggle_image_id"]))
                del found[top_k:]
            if (
                batch_number % 8 == 0
                or batch_number == (len(names) + batch_size - 1) // batch_size
            ):
                print_progress(
                    f"Kaggle images ranked {sum(checked.values())}/{len(names)}"
                )

    expected = Counter(split for split, _ in metadata.values())
    coverage = {
        "expected_by_kaggle_split": dict(sorted(expected.items())),
        "ranked_by_kaggle_split": {name: checked[name] for name in sorted(expected)},
        "missing_or_failed_by_kaggle_split": {
            name: expected[name] - checked[name] for name in sorted(expected)
        },
        "source_unlisted_image_members": ignored,
        "dimensions": dict(sorted(dimensions.items())),
        "failed_or_ambiguous_images": errors,
        "full_csv_coverage": len(successful_ids) == len(metadata),
    }
    if not successful_ids:
        raise ValueError("No decodable images linked to the Kaggle annotation IDs")
    return top, coverage, successful_ids


def build_report(
    roster: list, top: list, calibration: dict, seen: set[str]
) -> tuple[dict, list]:
    by_partition = {partition: Counter() for partition in PARTITIONS}
    records = []
    for (partition, image_id, stem), ranking in zip(roster, top, strict=True):
        score = ranking[0]["score"]
        gap = score - ranking[1]["score"] if len(ranking) > 1 else None
        if (
            score >= calibration["high_similarity_score"]
            and gap is not None
            and gap >= AMBIGUITY_MARGIN
        ):
            status = "high_similarity_review"
        elif score >= calibration["review_score"]:
            status = "possible_overlap_review"
        else:
            status = "weak_ranked_candidate"
        by_partition[partition][status] += 1
        exact_id = stem if stem in seen else None
        if exact_id:
            by_partition[partition]["exact_stem_matches"] += 1
        records.append(
            {
                "s0_image_id": image_id,
                "s0_partition": partition,
                "exact_kaggle_stem": exact_id,
                "review_priority": status,
                "best_minus_runner_up": round(gap, 6) if gap is not None else None,
                "ranked_matches": [
                    {
                        key: round(value, 6) if isinstance(value, float) else value
                        for key, value in match.items()
                    }
                    for match in ranking
                ],
            }
        )
    return {key: dict(counts) for key, counts in by_partition.items()}, records


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Kaggle ZIP or image directory")
    parser.add_argument(
        "--s0-zip",
        type=Path,
        default=repo / "data/vindr-ribcxr/Data.zip",
        help="Path to VinDr-RibCXR Data.zip or extracted image directory.",
    )
    parser.add_argument(
        "--s0-split", type=Path, default=repo / "data/splits/vindr_ribcxr_real_v1.json"
    )
    parser.add_argument(
        "--annotations", type=Path, default=repo / "data/vindr-cxr/annotations"
    )
    parser.add_argument(
        "--csv-384-dir", type=Path, default=repo / "outputs/vindr_review"
    )
    parser.add_argument("--output", type=Path, help="Local JSON output path")
    parser.add_argument(
        "--calibration-only",
        action="store_true",
        help="Run known-match controls without Kaggle images",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if (
        not 1 <= args.workers <= 16
        or not 16 <= args.batch_size <= 2048
        or not 2 <= args.top_k <= 20
    ):
        parser.error("Use workers 1–16, batch size 16–2048 and top-k 2–20")
    output_root = repo / "outputs/k384_review"
    if not args.calibration_only and args.source is None:
        archive = repo / "data/vindr-cxr/k384.zip"
        pilot = repo / "data/vindr-cxr/sample"
        if archive.is_file() and zipfile.is_zipfile(archive):
            args.source = archive
        elif pilot.is_dir():
            args.source = pilot
        else:
            parser.error(
                "Provide --source or use --calibration-only before Kaggle images are staged"
            )
    if not args.s0_zip.exists():
        parser.error(
            f"S0 image source not found at {args.s0_zip}; pass --s0-zip explicitly "
            "or stage VinDr-RibCXR Data.zip under data/vindr-ribcxr/Data.zip"
        )
    if args.output is None:
        name = (
            "s0_calibration.json"
            if args.calibration_only
            else "k384_pilot_overlap.json"
            if args.source.is_dir()
            else "k384_overlap.json"
        )
        args.output = output_root / name
    return args


def main() -> None:
    args = parse_args()
    cv2.setNumThreads(1)
    roster, split_sha = load_s0(args.s0_split)
    with ImageSource(args.s0_zip) as source:
        reference, inverted, cropped = references(source, roster, args.workers)
    calibration = calibrate(reference, inverted, cropped)
    report = {
        "schema": 1,
        "frozen_s0_split_sha256": split_sha,
        "s0_partition_counts": dict(Counter(part for part, _, _ in roster)),
        "calibration": calibration,
        "limitations": [
            "Candidates require original-image confirmation. An absent strong candidate does not rule out overlap.",
            "Patient or study identity is unverified.",
            "Square normalization does not reject differing source aspect ratios; heavy crop, reflection and rotation remain limitations.",
            "Quantitative estimates from internal controls do not establish full-cohort specificity.",
        ],
    }
    if not args.calibration_only:
        metadata = load_kaggle_metadata(args.annotations, args.csv_384_dir)
        with ImageSource(args.source) as source:
            top, coverage, seen = rank_candidates(
                source, metadata, reference, args.workers, args.batch_size, args.top_k
            )
        by_part, cases = build_report(roster, top, calibration, seen)
        report.update(
            {
                "mode": "content_ranking",
                "kaggle_source": args.source.name,
                "coverage": coverage,
                "review_priority_counts_by_s0_partition": by_part,
                "s0_ranked_candidates": cases,
            }
        )
    else:
        report["mode"] = "calibration_only"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(args.output)


if __name__ == "__main__":
    main()
