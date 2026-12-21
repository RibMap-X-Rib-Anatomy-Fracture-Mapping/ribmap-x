"""Verify the approved X-Raydar development cohort and FRAC-02 v2 exports."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image

from ribmapx.detection.data import Box, Sample
from ribmapx.detection.xraydar import BOX_FORMAT, GROUPING, SOURCE, validate_plan
from ribmapx.drr.dataset import validate_drr_manifest
from ribmapx.drr.renderer import canonical_digest
from ribmapx.preprocessing.fracture_data import official_split
from ribmapx.preprocessing.vindr import MAX_PIXELS

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/detection/frac03.yaml"
APPROVAL = CONFIG.with_name("approval.json")
PROTOCOL = ROOT / "docs/RibMap-X_experiment_protocol.md"
CONFIG_SHA = "a058bc8e2f3085184eef1976a4b89f5f91df11588072e1ab9d03eb65c633056a"
S1 = "1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b"
CT_CORE = "a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b"
CAMERA = "b1c5a7bc029d69f156d9a4b1d0a2613e9d27f43d88b7a2d1d08356b2911452a6"
SPLITS = ("train", "val")


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unique(items: list[tuple]) -> dict:
    result = dict(items)
    require(len(result) == len(items), "Duplicate release key")
    return result


def _reject(value: str) -> None:
    raise ValueError("Nonfinite release value")


def read_json(path: Path, expected: str | None = None) -> dict:
    require(
        path.is_file() and path.stat().st_size <= 128 * 1024**2,
        "Missing or oversized manifest",
    )
    raw = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, "File SHA-256 mismatch")
    data = json.loads(raw, object_pairs_hook=_unique, parse_constant=_reject)
    require(isinstance(data, dict), "Expected JSON object")
    return data


def load_config() -> dict:
    raw = CONFIG.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == CONFIG_SHA, "FRAC-03 design drift")
    return yaml.safe_load(raw)


def _sha(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def _number(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def approval(condition: str) -> dict:
    require(condition in {"F0", "F1"}, "Unknown detection condition")
    gate = read_json(APPROVAL)
    real = gate["real"]
    ref = gate["protocol_amendment"]
    require(
        isinstance(ref, str)
        and bool(ref.strip())
        and f"## {ref} — DET-F0" in PROTOCOL.read_text(encoding="utf-8").splitlines()
        and gate["protocol_sha256"] == file_sha(PROTOCOL)
        and gate["config_sha256"] == CONFIG_SHA
        and real["status"] == "APPROVED"
        and real["source"] == SOURCE
        and _sha(real["plan_sha256"])
        and _sha(real["release_sha256"]),
        "BLOCKED: an approved X-Raydar DET-F0 protocol and plan are required",
    )
    if condition == "F1":
        drr = gate["drr"]
        require(
            f"## {ref} — DET-F1" in PROTOCOL.read_text(encoding="utf-8").splitlines()
            and drr["status"] == "APPROVED"
            and drr["independent_review_complete"] is True
            and _number(drr["threshold_mm"])
            and drr["threshold_mm"] >= 0
            and _sha(drr["reviewed_release_sha256"]),
            "BLOCKED: DET-F1 requires a locked train cutoff and an independently reviewed DRR release",
        )
    return gate


@dataclass
class Cohort:
    samples: dict[str, list[Sample]]
    provenance: dict


def release_path(root: Path, name: str) -> Path:
    name = name.replace("\\", "/")
    rel = Path(name)
    require(
        not rel.is_absolute() and ":" not in name and ".." not in rel.parts,
        "Unsafe path",
    )
    path = (root / rel).resolve()
    require(path.is_relative_to(root.resolve()), "External file")
    return path


def _path(root: Path, name: str, digest: str) -> Path:
    path = release_path(root, name)
    require(
        path.is_file(),
        "Missing or external file",
    )
    require(
        _sha(digest) and file_sha(path) == digest,
        "Released image or mask SHA-256 mismatch",
    )
    return path


def _box(row: dict, h: int, w: int) -> Box:
    coords = row["bbox_xyxy"]
    require(
        isinstance(coords, list) and len(coords) == 4 and all(map(_number, coords)),
        "Invalid box",
    )
    x, y, right, bottom = coords
    require(
        0 <= x < right <= w and 0 <= y < bottom <= h, "Out-of-bounds or degenerate box"
    )
    return float(x), float(y), float(right), float(bottom)


def _sample(root: Path, row: dict, *, drr: bool, projected: bool = False) -> Sample:
    h, w = row["shape_hw"]
    require(
        type(h) is int and type(w) is int and min(h, w) > 0 and h * w <= MAX_PIXELS,
        "Invalid dimensions",
    )
    if not drr:
        require(
            min(h, w) > 384 and Path(row["image_relpath"]).suffix == ".png",
            "Expected a native-resolution X-Raydar PNG",
        )
    boxes = tuple(_box(b, h, w) for b in row["boxes"])
    ignored = tuple(_box(b, h, w) for b in row["ignore_boxes"])
    status = row["image_status"]
    positive, with_ignore, negative = (
        ("projected_positive", "projected_with_ignore", "annotation_negative")
        if projected
        else ("positive_clean", "positive_with_ignore", "confirmed_negative")
    )
    if boxes:
        require(
            status == (with_ignore if ignored else positive),
            "Inconsistent positive sample status",
        )
    else:
        require(
            not ignored and status == negative, "Inconsistent negative sample status"
        )
    path = _path(root, row["image_relpath"], row["image_sha256"])
    return Sample(path, row["image_sha256"], (h, w), boxes, ignored)


def _cohort(samples: dict[str, list[Sample]], provenance: dict) -> Cohort:
    hashes = [sample.sha256 for part in samples.values() for sample in part]
    require(len(hashes) == len(set(hashes)), "Duplicate image content")
    counts = {}
    for split in SPLITS:
        part = samples[split]
        positives = sum(bool(s.boxes) for s in part)
        require(positives > 0, "Empty or no positive release partition")
        require(
            positives < len(part)
            or (split == "train" and provenance["source"] == "DRR"),
            "Confirmed negatives required",
        )
        counts[split] = {
            "images": len(part),
            "positives": positives,
            "boxes": sum(len(s.boxes) for s in part),
            "ignored": sum(len(s.ignored) for s in part),
        }
    return Cohort(samples, {**provenance, "counts": counts})


def read_real_release(
    release: Path, expected: str, file_digest: str | None = None
) -> dict:
    doc = read_json(release, file_digest)
    plan = doc["plan"]
    require(doc["plan_sha256"] == expected, "X-Raydar release plan SHA-256 mismatch")
    validate_plan(plan, expected)
    partitions = plan["partitions"]
    entries = [row for rows in partitions.values() for row in rows]
    names = {row["image_relpath"] for row in entries}
    hashes = {row["image_sha256"] for row in entries}
    dev_names = {row["image_relpath"] for sp in SPLITS for row in partitions[sp]}
    require(
        set(partitions) == {*SPLITS, "test"}
        and len(names) == len(hashes) == len(entries)
        and set(doc["image_shapes"]) == dev_names,
        "X-Raydar release has duplicate content or invalid development membership",
    )
    return doc


def load_real(
    release: Path, root: Path, expected: str, file_digest: str | None = None
) -> Cohort:
    """Load only approved train/validation PNGs, never the reserved partition."""
    doc = read_real_release(release, expected, file_digest)
    plan = doc["plan"]
    partitions = plan["partitions"]
    return _cohort(
        {
            sp: [
                _sample(
                    root,
                    {**row, "shape_hw": doc["image_shapes"][row["image_relpath"]]},
                    drr=False,
                )
                for row in partitions[sp]
            ]
            for sp in SPLITS
        },
        {
            "source": SOURCE,
            "revision": plan["revision"],
            "split_sha256": canonical_digest(
                {
                    key: [row["image_relpath"] for row in rows]
                    for key, rows in partitions.items()
                }
            ),
            "plan_sha256": expected,
            "release_sha256": file_sha(release),
            "grouping": GROUPING,
            "withheld": plan["withheld"],
            "reserved_test": len(partitions["test"]),
        },
    )


def finalize_real(
    plan: dict, root: Path, output: Path, expected: str, file_digest: str | None = None
) -> dict:
    """Check native PNGs and publish a reproducible, immutable real-data manifest."""
    digest = validate_plan(plan, expected)
    if output.exists():
        return load_real(output, root, expected, file_digest).provenance

    shapes = {}
    for split in SPLITS:
        for row in plan["partitions"][split]:
            name = row["image_relpath"]
            with Image.open(release_path(root, name), formats=["PNG"]) as image:
                w, h = image.size
                require(
                    min(h, w) > 384 and h * w <= MAX_PIXELS and not image.is_animated,
                    "Expected a native-resolution, single-frame X-Raydar PNG",
                )
                image.verify()
            shapes[name] = [h, w]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / "xraydar.json"
        doc = {"plan": plan, "plan_sha256": digest, "image_shapes": shapes}
        candidate.write_text(
            json.dumps(doc, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        candidate.chmod(0o600)
        cohort = load_real(candidate, root, expected, file_digest)
        try:
            os.link(candidate, output)
        except FileExistsError:
            return load_real(output, root, expected, file_digest).provenance
    return cohort.provenance


def load_drr(release: Path, root: Path, gate: dict | None) -> Cohort:
    """Load reviewed DRR labels, or the explicitly selected geometric release."""
    projected = gate is None
    expected = file_sha(release) if gate is None else gate["reviewed_release_sha256"]
    threshold = 0 if gate is None else gate["threshold_mm"]
    doc = read_json(release, expected)
    require(
        doc.pop("sha256") == canonical_digest(doc)
        and doc["schema_version"] == 2
        and doc["class_names"] == ["rib_fracture"]
        and doc["bbox_format"] == BOX_FORMAT
        and set(doc["partitions"]) == set(SPLITS),
        "Expected FRAC-02 detector.json v2",
    )
    p = doc["provenance"]
    label_source = "projection_only" if projected else "reader_review"
    require(
        p.get("label_source", "reader_review") == label_source,
        "DRR release label source does not match the selected training mode",
    )
    split = read_json(ROOT / "configs/splits/ribseg_ct_v1.json")
    manifest = read_json(root / "drr_manifest.json")
    validate_drr_manifest(manifest, split_manifest=split)
    require(
        p["s1_sha256"] == manifest["sha256"] == S1
        and p["camera_sha256"] == CAMERA
        and p["core_partitions_sha256"] == CT_CORE
        and p["s1_ct_split_sha256"] == manifest["ct_split_sha256"]
        and p["ct_split_sha256"] in {split["sha256"], manifest["ct_split_sha256"]}
        and _number(p["threshold_mm"])
        and p["threshold_mm"] == threshold
        and _sha(p["frac01_sha256"])
        and bool(p["verified_by"].strip())
        and bool(
            re.fullmatch(r"[^/\\:#\r\n]+#sha256=[0-9a-f]{64}", p["verification_ref"])
        ),
        "DRR provenance or cutoff mismatch",
    )
    pa = {
        s["ct_id"]: s
        for s in manifest["samples"]
        if s["view_id"] == "pa_00" and s["qa_status"] == "valid"
    }
    seen = set()
    samples = {sp: [] for sp in SPLITS}
    for sp in SPLITS:
        for row in doc["partitions"][sp]:
            cid = row["ct_id"]
            require(
                cid in pa
                and cid not in seen
                and official_split(cid) == row["official_split"] == sp,
                "Duplicate, test or misplaced RibFrac case",
            )
            seen.add(cid)
            source = pa[cid]
            require(
                row["s1_split"] == source["split"]
                and all(
                    row[key] == source[key]
                    for key in (
                        "sample_id",
                        "image_relpath",
                        "mask_relpath",
                        "image_sha256",
                        "mask_sha256",
                        "shape_hw",
                    )
                ),
                "S1 PA linkage mismatch",
            )
            ids = set()
            for box in row["boxes"] + row["ignore_boxes"]:
                ix = box["instance_id"]
                require(
                    type(ix) is int
                    and ix > 0
                    and ix not in ids
                    and type(box["label_code"]) is int
                    and box["label_code"] in {-1, 1, 2, 3, 4},
                    "Invalid DRR instance",
                )
                ids.add(ix)
            _path(root, row["mask_relpath"], row["mask_sha256"])
            samples[sp].append(_sample(root, row, drr=True, projected=projected))
    membership = {
        sp: [r["ct_id"] for r in rows] for sp, rows in doc["partitions"].items()
    }
    return _cohort(
        samples,
        {
            "source": "DRR",
            "split_sha256": canonical_digest(membership),
            "release_sha256": expected,
            "s1_sha256": S1,
            "camera_sha256": CAMERA,
            "core_partitions_sha256": CT_CORE,
            "threshold_mm": p["threshold_mm"],
            **({"label_source": label_source} if projected else {}),
        },
    )
