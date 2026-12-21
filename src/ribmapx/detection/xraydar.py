"""Lock X-Raydar image membership and project its reader boxes into FRAC-03 labels."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

from ribmapx.drr.renderer import canonical_digest

DATASET = "dnamodel/xraydar-multimodal"
REVISION = "ef4ba6ff8cbaca02d835b51a10380e31ba3250fa"
ANNOTATION_SHA = "2b7e09d306320b63c9b8cb43d22e49343b8a1a6520addef5a6ddba84e0f071fd"
SOURCE = "X-Raydar"
GROUPING = "exam_id_and_exact_image_sha256_patient_identity_unavailable"
BOX_FORMAT = "xyxy_pixels_max_exclusive"
POLICY = "xraydar_fracture_v1"
SEED = 42
READER_IOU = 0.30
MAX_IMAGE_BYTES = 64 * 1024**2
DEVELOPMENT = ("train", "val")
HUB = "https://huggingface.co"
FILES = f"{HUB}/datasets/{DATASET}/resolve/{REVISION}"
IMAGE_TREE = f"{HUB}/api/datasets/{DATASET}/tree/{REVISION}/images?limit=1000"


def _label(value: str) -> bool:
    return value.strip().lower().replace("_", " ") == "rib fracture"


def _iou(a: tuple, b: tuple) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h)


def _format_box(box: tuple, support: int) -> dict:
    return {"bbox_xyxy": list(box), "reader_count": support}


def _localized_ribs(exam: dict) -> tuple[str, list[dict], list[dict]]:
    by_reader: dict[str, set[tuple]] = {}
    for entry in exam["bounding_boxes"]:
        if not _label(entry["label"]):
            continue
        coords = tuple(entry[k] for k in ("x_min", "y_min", "x_max", "y_max"))
        if (
            not all(type(x) in (int, float) and math.isfinite(x) for x in coords)
            or not (0 <= coords[0] < coords[2] and 0 <= coords[1] < coords[3])
            or not isinstance(entry["annotator"], str)
            or not entry["annotator"]
        ):
            raise ValueError("Invalid X-Raydar fracture box or reader")
        by_reader.setdefault(entry["annotator"], set()).add(coords)
    if not any(map(_label, exam["consensus_labels"])):
        return ("withheld" if by_reader else "confirmed_negative"), [], []
    if len(by_reader) == 1:
        (boxes,) = by_reader.values()
        return "single_reader", [_format_box(box, 1) for box in sorted(boxes)], []
    if len(by_reader) != 2:
        return "withheld", [], []

    left, right = map(sorted, by_reader.values())
    pairs = sorted((-_iou(a, b), a, b) for a in left for b in right)
    used_left, used_right, boxes = set(), set(), []
    for score, a, b in pairs:
        if -score < READER_IOU:
            break
        if a in used_left or b in used_right:
            continue
        used_left.add(a)
        used_right.add(b)
        merged = tuple(round((x + y) / 2, 3) for x, y in zip(a, b, strict=True))
        boxes.append(_format_box(merged, 2))
    if not boxes:
        return "withheld", [], []
    ignored = (set(left) - used_left) | (set(right) - used_right)
    return "paired_readers", boxes, [_format_box(box, 1) for box in sorted(ignored)]


def build_plan(annotations: bytes, tree: list[dict]) -> dict:
    """Build and freeze the split before fetching any PNG, using only label metadata."""
    if hashlib.sha256(annotations).hexdigest() != ANNOTATION_SHA:
        raise ValueError("X-Raydar annotation SHA-256 mismatch")
    remote = {}
    digests = set()
    for row in tree:
        name, size, digest = row["path"], row["size"], row["lfs"]["oid"]
        if (
            not re.fullmatch(r"images/[0-9]+\.png", name)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or type(size) is not int
            or not 0 < size <= MAX_IMAGE_BYTES
            or name in remote
            or digest in digests
        ):
            raise ValueError("Invalid or duplicate X-Raydar image metadata")
        remote[name] = (size, digest)
        digests.add(digest)

    strata: dict[str, list[dict]] = {
        k: [] for k in ("confirmed_negative", "single_reader", "paired_readers")
    }
    seen, withheld = set(), 0
    for line in annotations.splitlines():
        exam = json.loads(line)
        name = exam["image_file"]
        if (
            name != f"images/{exam['xray_id']}.png"
            or name not in remote
            or name in seen
        ):
            raise ValueError("X-Raydar exam-to-image identity mismatch")
        seen.add(name)
        stratum, boxes, ignored = _localized_ribs(exam)
        if stratum == "withheld":
            withheld += 1
            continue
        size, digest = remote[name]
        strata[stratum].append(
            {
                "image_relpath": name,
                "image_sha256": digest,
                "image_bytes": size,
                "label_group": stratum,
                "image_status": (
                    "positive_with_ignore"
                    if ignored
                    else "positive_clean"
                    if boxes
                    else "confirmed_negative"
                ),
                "boxes": boxes,
                "ignore_boxes": ignored,
            }
        )
    if seen != set(remote):
        raise ValueError("X-Raydar annotation and image rosters differ")
    partitions: dict[str, list[dict]] = {k: [] for k in (*DEVELOPMENT, "test")}
    for rows in strata.values():
        rows.sort(
            key=lambda row: hashlib.sha256(
                f"{SEED}:{row['image_relpath']}".encode()
            ).digest()
        )
        ntest = (len(rows) + 2) // 5
        nval = (len(rows) - ntest + 2) // 5
        partitions["test"].extend(
            {k: row[k] for k in ("image_relpath", "image_sha256", "label_group")}
            for row in rows[:ntest]
        )
        partitions["val"].extend(rows[ntest : ntest + nval])
        partitions["train"].extend(rows[ntest + nval :])
    return {
        "schema_version": 2,
        "source": SOURCE,
        "dataset": DATASET,
        "revision": REVISION,
        "annotation_sha256": ANNOTATION_SHA,
        "seed": SEED,
        "grouping": GROUPING,
        "policy": POLICY,
        "reader_iou": READER_IOU,
        "class_names": ["rib_fracture"],
        "bbox_format": BOX_FORMAT,
        "withheld": withheld,
        "partitions": partitions,
    }


def fetch_plan() -> dict:
    return build_plan(
        _fetch(f"{FILES}/annotations.jsonl", 8 * 1024**2),
        json.loads(_fetch(IMAGE_TREE, 4 * 1024**2)),
    )


def _fetch(url: str, limit: int) -> bytes:
    import requests

    phase = "image" if url.endswith(".png") else "metadata"
    for attempt, delay in enumerate((2, 5, 10, None), 1):
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                raw = bytearray()
                for chunk in response.iter_content(256 * 1024):
                    raw.extend(chunk)
                    if len(raw) > limit:
                        raise ValueError(f"X-Raydar {phase} exceeds its byte limit")
                return bytes(raw)
        except requests.RequestException as exc:
            code = exc.response.status_code if exc.response is not None else None
            transient = (
                isinstance(
                    exc,
                    (
                        requests.ConnectionError,
                        requests.Timeout,
                        requests.exceptions.ChunkedEncodingError,
                    ),
                )
                and not isinstance(exc, requests.exceptions.SSLError)
            ) or code in {408, 429, 500, 502, 503, 504}
            detail = f"HTTP {code}" if code is not None else type(exc).__name__
            if not transient or delay is None:
                raise ValueError(
                    f"X-Raydar {phase} download failed ({detail})"
                ) from None
            print(
                f"X-Raydar {phase} retry {attempt}/4 ({detail})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError("Invalid X-Raydar retry policy")


def _download(root: Path, row: dict) -> None:
    name, length, digest = (
        row[k] for k in ("image_relpath", "image_bytes", "image_sha256")
    )
    if (
        not re.fullmatch(r"images/[0-9]+\.png", name)
        or not 0 < length <= MAX_IMAGE_BYTES
    ):
        raise ValueError("Invalid X-Raydar download entry")
    raw = _fetch(f"{FILES}/{name}", length)
    if len(raw) != length or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("X-Raydar downloaded PNG does not match the pinned source")
    (root / name).write_bytes(raw)


@contextmanager
def stage_development(plan: dict) -> Iterator[Path]:
    """Stage only train and validation PNGs on job-local scratch."""
    scratch = os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR")
    resolved = Path(scratch or gettempdir()).resolve()
    if resolved.is_relative_to(Path("/datastore")):
        raise ValueError("X-Raydar staging requires scratch outside /datastore")
    rows = [row for split in DEVELOPMENT for row in plan["partitions"][split]]
    print(f"Staging {len(rows)} X-Raydar PNGs", file=sys.stderr, flush=True)
    with TemporaryDirectory(prefix="ribmapx-xraydar-", dir=resolved) as temp:
        root = Path(temp)
        (root / "images").mkdir()
        with ThreadPoolExecutor(max_workers=8) as pool:
            for done, _ in enumerate(
                pool.map(lambda row: _download(root, row), rows), 1
            ):
                if done % 50 == 0 or done == len(rows):
                    print(
                        f"X-Raydar staged {done}/{len(rows)} PNGs",
                        file=sys.stderr,
                        flush=True,
                    )
        yield root


def validate_plan(plan: dict, expected: str) -> str:
    digest = canonical_digest(plan)
    if (
        digest != expected
        or plan.get("dataset") != DATASET
        or plan.get("revision") != REVISION
        or plan.get("source") != SOURCE
        or plan.get("policy") != POLICY
        or plan.get("grouping") != GROUPING
        or plan.get("seed") != SEED
    ):
        raise ValueError("X-Raydar plan does not match the approved source and split")
    return digest
