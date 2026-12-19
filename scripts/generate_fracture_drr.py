"""Project approved RibFrac instances into existing S1 PA images; never render a new DRR."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ribmapx.drr.dataset import validate_drr_manifest
from ribmapx.drr.fracture_inputs import load_case
from ribmapx.drr.fracture_projection import project_instances
from ribmapx.drr.renderer import (
    RENDERER_VERSION,
    _canonical_digest,
    load_drr_camera_config,
)
from ribmapx.drr.ribseg_data import internal_ct_id
from ribmapx.preprocessing.fracture_data import _official_split


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def overlay(image_path, lesions, path):
    # Display only: preserve MONOCHROME2 polarity. Detector records point to the original PNG.
    with Image.open(image_path) as src:
        canvas = Image.fromarray((np.asarray(src) >> 8).astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for lesion in lesions:
        if lesion["bbox_xyxy"] is None:
            continue
        x0, y0, x1, y1 = lesion["bbox_xyxy"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="orange")
        draw.text((x0, max(0, y0 - 12)), str(lesion["instance_id"]), fill="cyan")
    canvas.save(path)


def apply_review(template, submitted):
    """A review is valid only for the exact projected evidence seen by its reader."""
    entry = submitted.pop(template["review_key"], template)
    if any(entry.get(k) != template[k] for k in ("ct_id", "sample_id", "instance_id")):
        raise ValueError("Review identity does not match its review_key")
    decision = entry["decision"]
    if decision not in {
        "unreviewed",
        "visible_aligned",
        "not_visible_aligned",
        "ambiguous",
        "misaligned",
    }:
        raise ValueError(f"Unknown review decision: {decision!r}")
    if decision != "unreviewed" and not nonblank(entry.get("reviewer")):
        raise ValueError("Review decision requires an identified reviewer")
    return {k: entry[k] for k in ("review_key", "decision", "reviewer")}


def generate(frac_path, drr_path, reviews_path, out, threshold_mm, camera, split):
    if not math.isfinite(threshold_mm) or threshold_mm <= 0:
        raise ValueError("threshold-mm must be finite and positive")
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose a new directory")
    frac_bytes = frac_path.read_bytes()
    frac = json.loads(frac_bytes)
    if not all(nonblank(frac.get(k)) for k in ("verification_ref", "verified_by")):
        raise ValueError("FRAC-01 verification_ref and verified_by are required")
    rows = frac["cases"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("No FRAC-01 cases supplied")
    s1 = json.loads(drr_path.read_bytes())
    validate_drr_manifest(s1, split_manifest=split)
    if (
        s1["camera_config_sha256"] != camera.sha256()
        or s1["renderer_version"] != RENDERER_VERSION
    ):
        raise ValueError("S1 renderer/camera differs from locked PA protocol")
    records = {r["ct_id"]: r for r in s1["samples"] if r["view_id"] == "pa_00"}
    if len(records) != sum(r["view_id"] == "pa_00" for r in s1["samples"]):
        raise ValueError("Non-unique S1 PA record for CT")
    reviews = [] if reviews_path is None else json.loads(reviews_path.read_bytes())
    submitted = {r["review_key"]: r for r in reviews}
    if len(reviews) != len(submitted):
        raise ValueError("Duplicate review_key")
    provenance = {
        "frac01_manifest": str(frac_path.resolve()),
        "frac01_sha256": hashlib.sha256(frac_bytes).hexdigest(),
        "verification_ref": frac["verification_ref"],
        "verified_by": frac["verified_by"],
        "s1_manifest": str(drr_path.resolve()),
        "s1_sha256": s1["sha256"],
        "ct_split_sha256": split["sha256"],
        "camera_sha256": camera.sha256(),
        "threshold_mm": threshold_mm,
        "bbox_format": "xyxy_pixels_max_exclusive",
    }
    seen = set()
    cases, templates = [], []
    detector = {"train": [], "val": []}
    counts = Counter(
        dict.fromkeys(
            (
                "cases",
                "instances",
                "candidates",
                "lost",
                "overlapping_instances",
                "rib_ids_assigned",
                "detector_images",
                "detector_boxes",
            ),
            0,
        )
    )
    decisions = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after ALL cases and review keys have passed. Failed runs leave no usable partial labels.
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        root = Path(stage) / "result"
        (root / "masks").mkdir(parents=True)
        (root / "overlays").mkdir()
        for row in rows:
            cid, sp = row["ct_id"], row["split"]
            official = _official_split(cid)
            if row.get("official_split") != official:
                raise ValueError(f"{cid}: expected official RibFrac split {official!r}")
            if (
                cid in seen
                or row.get("status") != "verified"
                or split["case_to_split"].get(cid) != sp
                or sp not in detector
                or official not in {"train", "val"}
            ):
                raise ValueError(
                    f"Duplicate, unverified or split-ineligible FRAC-01 case: {cid}"
                )
            seen.add(cid)
            rec = records.get(cid)
            sid = f"{internal_ct_id(cid)}_pa_00"
            angles = {
                "yaw": camera.yaw_deg,
                "pitch": camera.pitch_deg,
                "roll": camera.roll_deg,
            }
            if (
                not rec
                or rec["qa_status"] != "valid"
                or rec["split"] != sp
                or rec["sample_id"] != sid
                or rec.get("camera_angles_deg") != angles
            ):
                raise ValueError(f"Missing or incompatible QA-valid S1 pa_00 for {cid}")
            ids, ribs, spacing, image = load_case(
                row, rec, camera, frac_path.parent, drr_path.parent
            )
            geometry, lesions = project_instances(
                ids, ribs, spacing, camera, threshold_mm=threshold_mm
            )
            del ids, ribs
            for key, value in geometry.items():
                if (
                    key not in rec["effective_geometry"]
                    or rec["effective_geometry"][key] != value
                ):
                    raise ValueError(f"S1 geometry mismatch: {cid} {key}")
            source = {
                k: row[k]
                for k in (
                    "ct_path",
                    "ct_sha256",
                    "ribseg_path",
                    "ribseg_sha256",
                    "fracture_path",
                    "fracture_sha256",
                    "instance_ids",
                )
            }
            # Include the exact raster, not just its box: a threshold/shape/source change invalidates review.
            for lesion in lesions:
                iid = lesion["instance_id"]
                mask = lesion.pop("mask")
                mask_file = f"masks/{sid}_{iid}.png"
                Image.fromarray(mask).save(root / mask_file)
                lesion["mask_path"] = mask_file
                mask_sha = hashlib.sha256((root / mask_file).read_bytes()).hexdigest()
                lesion["mask_sha256"] = mask_sha
                review_key = _canonical_digest(
                    [
                        provenance["frac01_sha256"],
                        s1["sha256"],
                        sid,
                        threshold_mm,
                        lesion,
                    ]
                )
                template = {
                    "review_key": review_key,
                    "ct_id": cid,
                    "sample_id": sid,
                    "instance_id": iid,
                    "decision": "unreviewed",
                    "reviewer": "",
                }
                templates.append(template)
                lesion["review"] = apply_review(template, submitted)
                decisions[lesion["review"]["decision"]] += 1
                counts["lost" if lesion["bbox_xyxy"] is None else "candidates"] += 1
                counts["overlapping_instances"] += int(
                    lesion["threshold_qa"]["overlap_pixels"] > 0
                )
                counts["rib_ids_assigned"] += int(lesion["rib_id"] is not None)
            overlay_file = f"overlays/{sid}.png"
            overlay(image, lesions, root / overlay_file)
            # Do not train on an incomplete image as though unresolved lesions were background.
            complete = bool(lesions) and all(
                l["bbox_xyxy"] is not None
                and l["review"]["decision"]
                in {"visible_aligned", "not_visible_aligned"}
                for l in lesions
            )
            labels = (
                [
                    {k: l[k] for k in ("instance_id", "bbox_xyxy", "rib_id")}
                    for l in lesions
                    if l["review"]["decision"] == "visible_aligned"
                ]
                if complete
                else []
            )
            if labels:
                detector[official].append(
                    {
                        "ct_id": cid,
                        "s1_split": sp,
                        "sample_id": sid,
                        "image_path": str(image),
                        "image_sha256": rec["image_sha256"],
                        "boxes": labels,
                    }
                )
            counts.update(
                cases=1,
                instances=len(lesions),
                detector_images=int(bool(labels)),
                detector_boxes=len(labels),
            )
            cases.append(
                {
                    "ct_id": cid,
                    "official_split": official,
                    "s1_split": sp,
                    "sample_id": sid,
                    "source": source,
                    "geometry": geometry,
                    "image_relpath": rec["image_relpath"],
                    "image_sha256": rec["image_sha256"],
                    "overlay_path": overlay_file,
                    "detector_exported": bool(labels),
                    "lesions": lesions,
                }
            )
        if submitted:
            raise ValueError(
                "Unknown or stale review_key(s); use template from this projection"
            )
        dump(root / "manifest.json", {"provenance": provenance, "cases": cases})
        dump(root / "review_template.json", templates)
        dump(root / "detector.json", detector)
        dump(root / "qa.json", {**counts, "review_decisions": dict(decisions)})
        root.rename(out)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frac01", type=Path, required=True, help="Verified FRAC-01 case export JSON"
    )
    parser.add_argument(
        "--s1-manifest",
        type=Path,
        required=True,
        help="Original S1 drr_manifest.json beside images/",
    )
    parser.add_argument(
        "--threshold-mm",
        type=float,
        required=True,
        help="Explicit lesion chord-length cutoff in mm",
    )
    parser.add_argument(
        "--reviews", type=Path, help="Completed copy of review_template.json"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    camera = load_drr_camera_config(ROOT / "configs/drr/pa_calibrated_v1.yaml")
    split = json.loads((ROOT / "configs/splits/ribseg_ct_v1.json").read_bytes())
    counts = generate(
        args.frac01,
        args.s1_manifest,
        args.reviews,
        args.output,
        args.threshold_mm,
        camera,
        split,
    )
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
