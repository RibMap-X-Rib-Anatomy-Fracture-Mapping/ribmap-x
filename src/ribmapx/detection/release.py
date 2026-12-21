"""Fail closed on the reviewed FRAC-01 roster and FRAC-02 v2 export.

The pinned FRAC-01 bundle is historical audit evidence, not an authorization.
A separate, version-controlled protocol amendment must approve actual releases.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from ribmapx.detection.data import Box, Sample
from ribmapx.drr.dataset import validate_drr_manifest
from ribmapx.drr.renderer import canonical_digest
from ribmapx.preprocessing.fracture_data import official_split
from ribmapx.preprocessing.vindr import MAX_PIXELS

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/detection/frac03.yaml"
APPROVAL = CONFIG.with_name("approval.json")
PROTOCOL = ROOT / "docs/RibMap-X_experiment_protocol.md"
CONFIG_SHA = "a058bc8e2f3085184eef1976a4b89f5f91df11588072e1ab9d03eb65c633056a"
SPLIT_FILE = "6b71ccf634e51fcf49a891cbac0dcfabd675575390e3295f1542adbe9f5d6947"
LABELS_FILE = "2ddbe80684328fdb7d6e8fc56795281109f217ee0f2a3b0547eb7776e6086a33"
PARTITIONS = "a823cbf0ab8969947957e88a22b9dae1a977018fd32b81318e27c096badc7af8"
S1 = "1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b"
CT_CORE = "a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b"
CAMERA = "b1c5a7bc029d69f156d9a4b1d0a2613e9d27f43d88b7a2d1d08356b2911452a6"
BOX_FORMAT = "xyxy_pixels_max_exclusive"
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
        and all(
            real[k] is True
            for k in ("dua_verified", "overlap_cleared", "reader_review_complete")
        )
        and _sha(real["reviewed_release_sha256"]),
        "BLOCKED: FRAC-01 review and a protocol amendment approving DET-F0 are required",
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
            min(h, w) > 384
            and Path(row["image_relpath"]).suffix.lower() in {".dcm", ".dicom"},
            "Only original DICOM is eligible. The 384 mirror is audit-only",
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


def _roster(bundle: Path) -> tuple[dict, dict]:
    split = read_json(bundle / "split.json", SPLIT_FILE)
    labels = read_json(bundle / "labels.json", LABELS_FILE)
    parts = split["partitions"]
    require(
        split["version"] == "frac01_v1"
        and split["seed"] == 42
        and split["partitions_sha256"] == canonical_digest(parts) == PARTITIONS,
        "Not the frozen FRAC-01 roster",
    )
    protected = set(split["official_test"]["image_ids"]) | set(parts["test"])
    ids = parts["train"] + parts["val"]
    require(
        len(set(ids)) == len(ids) and not protected.intersection(ids), "Holdout leakage"
    )
    return parts, labels["images"]


def review_template(bundle: Path, output: Path) -> None:
    """Off-Git review queue. No test rows, inferred coordinates or default negatives."""
    parts, labels = _roster(bundle)
    rows = {}
    for split in SPLITS:
        for key in parts[split]:
            label = labels[key]
            rows[key] = {
                "split": split,
                "label_group": label["label_group"],
                "component_ids": [c["component_id"] for c in label["iou_components"]],
                "image_status": "unreviewed",
                "image_relpath": None,
                "image_sha256": None,
                "shape_hw": None,
                "boxes": [],
                "ignore_boxes": [],
            }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            {
                "schema_version": 1,
                "source": "VinDr-CXR",
                "class_names": ["rib_fracture"],
                "partitions_sha256": PARTITIONS,
                "bbox_format": BOX_FORMAT,
                "review_ref": None,
                "images": rows,
            },
            stream,
            indent=2,
        )


def reviewed_real_rows(
    bundle: Path, release: Path, expected: str
) -> tuple[dict[str, list[tuple[str, dict]]], int]:
    """Validate the signed-off roster before resolving or fetching image files."""
    parts, labels = _roster(bundle)
    doc = read_json(release, expected)
    require(
        doc["schema_version"] == 1
        and doc["source"] == "VinDr-CXR"
        and doc["class_names"] == ["rib_fracture"]
        and doc["bbox_format"] == BOX_FORMAT
        and doc["partitions_sha256"] == PARTITIONS
        and isinstance(doc["review_ref"], str)
        and bool(doc["review_ref"].strip()),
        "Missing original-coordinate review",
    )
    reviews = doc["images"]
    require(
        set(reviews) == set(parts["train"] + parts["val"]),
        "Missing or non-development image",
    )
    rows: dict[str, list[tuple[str, dict]]] = {sp: [] for sp in SPLITS}
    for sp in SPLITS:
        for key in parts[sp]:
            label, row = labels[key], reviews[key]
            require(
                row["split"] == sp
                and label["source_split"] == "train"
                and row["label_group"] == label["label_group"]
                and not label["malformed_rows"],
                "Real split or label mismatch",
            )
            if row["image_status"] == "withheld":
                continue
            require(Path(row["image_relpath"]).stem == key, "DICOM identity mismatch")
            ids = [b["component_id"] for b in row["boxes"] + row["ignore_boxes"]]
            expected_ids = [c["component_id"] for c in label["iou_components"]]
            require(
                sorted(ids) == sorted(expected_ids) and len(set(ids)) == len(ids),
                "Unaccounted or repeated reader component",
            )
            if expected_ids:
                require(
                    bool(row["boxes"]),
                    "Never turn an uncertain positive into a negative",
                )
            else:
                require(
                    label["label_group"]
                    in {"consensus_no_finding", "hard_negative_other_findings"}
                    and row["image_status"] == "confirmed_negative",
                    "Unreviewed negative",
                )
            rows[sp].append((key, row))
    return rows, len(reviews) - sum(map(len, rows.values()))


def load_real(bundle: Path, release: Path, root: Path, expected: str) -> Cohort:
    rows, withheld = reviewed_real_rows(bundle, release, expected)
    return _cohort(
        {
            sp: [_sample(root, row, drr=False) for _, row in part]
            for sp, part in rows.items()
        },
        {
            "source": "VinDr-CXR",
            "split_sha256": PARTITIONS,
            "split_file_sha256": SPLIT_FILE,
            "labels_sha256": LABELS_FILE,
            "release_sha256": expected,
            "grouping": "image_id_only_patient_identity_unavailable",
            "withheld": withheld,
        },
    )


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
