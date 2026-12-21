"""Project approved RibFrac instances into existing S1 PA images; never render a new DRR."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from ribmapx.drr.dataset import validate_drr_manifest
from ribmapx.drr.fracture_inputs import load_case
from ribmapx.drr.fracture_overlay import write_overlay
from ribmapx.drr.fracture_projection import (
    matches_effective_geometry,
    project_instances,
)
from ribmapx.drr.renderer import RENDERER_VERSION, canonical_digest
from ribmapx.drr.ribseg_data import internal_ct_id
from ribmapx.preprocessing.fracture_data import official_split


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def _detector_record(
    rec, lesions, annotation_status, official, image_review, *, projected_labels=False
):
    """Never turn an unlocated or misregistered lesion into negative supervision."""
    boxes, ignored = [], []
    if not lesions:
        if annotation_status != "negative":
            raise ValueError("Empty instance set requires audited negative annotation")
        if not projected_labels and image_review["decision"] != "confirmed_negative":
            return None
        status = "annotation_negative" if projected_labels else "confirmed_negative"
    else:
        if annotation_status != "positive":
            raise ValueError("Fracture instances require a positive CT annotation")
        for lesion in lesions:
            bbox = lesion["bbox_xyxy"]
            if projected_labels:
                decision = "projected" if bbox is not None else "ambiguous"
            else:
                decision = lesion["review"]["decision"]
            if decision == "not_visible_aligned":
                continue
            if decision in {"unreviewed", "misaligned"}:
                return None
            if decision == "visible_aligned" and bbox is None:
                raise ValueError("A visible_aligned lesion requires a projected BBox")
            if decision == "ambiguous":
                bbox = lesion["ignore_bbox_xyxy"]
                if bbox is None:
                    return None
            box = {
                k: lesion[k]
                for k in ("instance_id", "label_code", "rib_id", "rib_scope")
            }
            (boxes if decision in {"visible_aligned", "projected"} else ignored).append(
                {**box, "bbox_xyxy": bbox}
            )
        if not boxes:
            return None  # An annotated positive CT is never a confirmed negative.
        if projected_labels:
            status = "projected_with_ignore" if ignored else "projected_positive"
        else:
            status = "positive_with_ignore" if ignored else "positive_clean"
    return {
        **{
            k: rec[k]
            for k in (
                "ct_id",
                "sample_id",
                "image_relpath",
                "mask_relpath",
                "shape_hw",
                "image_sha256",
                "mask_sha256",
            )
        },
        "official_split": official,
        "s1_split": rec["split"],
        "image_status": status,
        "boxes": boxes,
        "ignore_boxes": ignored,
    }


def _review_template(rec, lesion, overlay_file, overlay_sha, provenance):
    """An audited empty mask requires an image-level read, not a dummy lesion."""
    if lesion is None:
        context = {
            "annotation_status": "negative",
            "image_relpath": rec["image_relpath"],
            "image_sha256": rec["image_sha256"],
            "shape_hw": rec["shape_hw"],
            "overlay_path": overlay_file,
            "overlay_sha256": overlay_sha,
        }
    else:
        context = {
            k: lesion[k]
            for k in (
                "bbox_xyxy",
                "ignore_bbox_xyxy",
                "label_code",
                "rib_id",
                "rib_scope",
            )
        }
        context.update(
            (k, lesion["threshold_qa"][k])
            for k in (
                "loss_reason",
                "overlap_pixels",
                "any_hit_pixels",
                "s1_pixels",
                "selected_pixels",
            )
        )
    return {
        "review_key": canonical_digest(
            [provenance, rec["sample_id"], overlay_sha, lesion]
        ),
        "ct_id": rec["ct_id"],
        "sample_id": rec["sample_id"],
        "instance_id": None if lesion is None else lesion["instance_id"],
        "context": context,
        "decision": "unreviewed",
        "reviewer": "",
        "notes": "",
    }


def apply_review(template, submitted):
    """A review is valid only for the exact projected evidence seen by its reader."""
    if submitted is None:
        entry = template
    else:
        entry = submitted.pop(template["review_key"], None)
        if entry is None:
            raise ValueError(
                "Missing or stale review_key; copy the entire review template"
            )
    if any(
        k not in entry or entry[k] != template[k]
        for k in ("ct_id", "sample_id", "instance_id", "context")
    ):
        raise ValueError("Review identity does not match its review_key")
    decision = entry.get("decision")
    allowed = {"unreviewed", "ambiguous", "misaligned"}
    if template["instance_id"] is None:
        allowed.add("confirmed_negative")
    else:
        allowed.update(("visible_aligned", "not_visible_aligned"))
    if not isinstance(decision, str) or decision not in allowed:
        raise ValueError(f"Unknown review decision: {decision!r}")
    if decision != "unreviewed" and not nonblank(entry.get("reviewer")):
        raise ValueError("Review decision requires an identified reviewer")
    if not isinstance(entry.get("notes", ""), str):
        raise TypeError("Review notes must be text")
    if decision == "visible_aligned" and template["context"]["bbox_xyxy"] is None:
        raise ValueError("A visible_aligned lesion requires a projected BBox")
    return {
        k: entry.get(k, "") for k in ("review_key", "decision", "reviewer", "notes")
    }


def generate_fracture_dataset(
    frac_path: Path,
    drr_path: Path,
    reviews_path: Path | None,
    out: Path,
    threshold_mm: float,
    camera,
    split: dict,
    *,
    min_rib_fraction: float = 0.5,
    projected_labels: bool = False,
):
    if not math.isfinite(threshold_mm) or threshold_mm < 0:
        raise ValueError("threshold-mm must be finite and nonnegative")
    if projected_labels and (reviews_path is not None or threshold_mm != 0):
        raise ValueError(
            "Projected labels require threshold-mm=0 without reader decisions"
        )
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose a new directory")
    frac_bytes = frac_path.read_bytes()
    frac = json.loads(frac_bytes)
    if not all(nonblank(frac.get(k)) for k in ("verification_ref", "verified_by")):
        raise ValueError("FRAC-01 verification_ref and verified_by are required")
    if not re.fullmatch(r"[^/\\:#\r\n]+#sha256=[0-9a-f]{64}", frac["verification_ref"]):
        raise ValueError(
            "Expected a portable verification_ref: audit filename#sha256=digest"
        )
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
    submitted = None
    if reviews_path is not None:
        reviews = json.loads(reviews_path.read_bytes())
        if not isinstance(reviews, list) or not all(
            isinstance(r, dict) and nonblank(r.get("review_key")) for r in reviews
        ):
            raise ValueError("Reviews must be a list of entries with review_key")
        submitted = {r["review_key"]: r for r in reviews}
        if len(reviews) != len(submitted):
            raise ValueError("Duplicate review_key")
    provenance = {
        "frac01_sha256": hashlib.sha256(frac_bytes).hexdigest(),
        "verification_ref": frac["verification_ref"],
        "verified_by": frac["verified_by"],
        "s1_sha256": s1["sha256"],
        "ct_split_sha256": split["sha256"],
        "s1_ct_split_sha256": s1["ct_split_sha256"],
        "core_partitions_sha256": canonical_digest(
            {
                "seed": split["seed"],
                "val_fraction": split["val_fraction"],
                "partitions": split["partitions"],
                "excluded_ids": sorted(split["excluded"]),
            }
        ),
        "camera_sha256": camera.sha256(),
        "threshold_mm": threshold_mm,
        "min_rib_fraction": min_rib_fraction,
        "bbox_format": "xyxy_pixels_max_exclusive",
    }
    if projected_labels:
        provenance["label_source"] = "projection_only"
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
                "detector_ignore_boxes",
            ),
            0,
        )
    )
    decisions = Counter()
    strata = {
        k: Counter()
        for k in (
            "official_x_s1_split",
            "detector_official_x_s1_split",
            "rib_evidence_status",
            "loss_reason",
            "label_code",
            "image_status",
        )
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after ALL cases and review keys have passed. Failed runs leave no usable partial labels.
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        root = Path(stage) / "result"
        (root / "masks").mkdir(parents=True)
        (root / "overlays").mkdir()
        for number, row in enumerate(rows, 1):
            cid, sp = row["ct_id"], row["split"]
            official = official_split(cid)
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
                ids,
                ribs,
                spacing,
                camera,
                threshold_mm=threshold_mm,
                min_rib_fraction=min_rib_fraction,
            )
            del ids, ribs
            if not matches_effective_geometry(geometry, rec["effective_geometry"]):
                raise ValueError(f"S1 geometry mismatch: {cid}")
            strata["official_x_s1_split"][f"{official}/{sp}"] += 1
            codes = row["instance_label_codes"]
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
                    "instance_label_codes",
                    "annotation_status",
                )
            }
            for role in ("ct", "ribseg", "fracture"):
                key = f"{role}_member"
                if key in row:
                    source[key] = row[key]
            # Include the exact raster, not just its box: a threshold/shape/source change invalidates review.
            for lesion in lesions:
                iid = lesion["instance_id"]
                lesion["label_code"] = codes[str(iid)]
                qa = lesion["threshold_qa"]
                strata["label_code"][str(lesion["label_code"])] += 1
                strata["rib_evidence_status"][lesion["rib_evidence"]["status"]] += 1
                strata["loss_reason"][qa["loss_reason"] or "none"] += 1
                mask = lesion.pop("mask")
                if not projected_labels:
                    mask_file = f"masks/{sid}_{iid}.png"
                    Image.fromarray(mask).save(root / mask_file)
                    lesion["mask_path"] = mask_file
                    mask_sha = hashlib.sha256(
                        (root / mask_file).read_bytes()
                    ).hexdigest()
                    lesion["mask_sha256"] = mask_sha
                counts["lost" if lesion["bbox_xyxy"] is None else "candidates"] += 1
                counts["overlapping_instances"] += int(
                    lesion["threshold_qa"]["overlap_pixels"] > 0
                )
                counts["rib_ids_assigned"] += int(lesion["rib_id"] is not None)
            overlay_file = overlay_sha = image_review = None
            if not projected_labels:
                overlay_file = f"overlays/{sid}.png"
                overlay_sha = write_overlay(image, lesions, root, root / overlay_file)
                for lesion in lesions or (None,):
                    template = _review_template(
                        rec, lesion, overlay_file, overlay_sha, provenance
                    )
                    templates.append(template)
                    review = apply_review(template, submitted)
                    decisions[review["decision"]] += 1
                    if lesion is None:
                        image_review = review
                    else:
                        lesion["review"] = review
            record = _detector_record(
                rec,
                lesions,
                row["annotation_status"],
                official,
                image_review,
                projected_labels=projected_labels,
            )
            if record is not None:
                mask_path = (drr_path.parent / rec["mask_relpath"]).resolve()
                if not mask_path.is_relative_to(drr_path.parent.resolve()):
                    raise ValueError("S1 rib mask escapes dataset root")
                with mask_path.open("rb") as stream:
                    if (
                        hashlib.file_digest(stream, "sha256").hexdigest()
                        != rec["mask_sha256"]
                    ):
                        raise ValueError(f"S1 rib mask checksum mismatch for {cid}")
                detector[official].append(record)
                strata["detector_official_x_s1_split"][f"{official}/{sp}"] += 1
            strata["image_status"][
                record["image_status"] if record else "withheld"
            ] += 1
            counts.update(
                cases=1,
                instances=len(lesions),
                detector_images=int(record is not None),
                detector_boxes=len(record["boxes"]) if record else 0,
                detector_ignore_boxes=len(record["ignore_boxes"]) if record else 0,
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
                    "overlay_sha256": overlay_sha,
                    "detector_exported": record is not None,
                    "image_review": image_review,
                    "lesions": lesions,
                }
            )
            if projected_labels and (
                number == 1 or number % 25 == 0 or number == len(rows)
            ):
                print(
                    f"RibFrac projected {number}/{len(rows)} CTs",
                    file=sys.stderr,
                    flush=True,
                )
        if submitted:
            raise ValueError(
                "Unknown or stale review_key(s); use template from this projection"
            )
        dump(root / "manifest.json", {"provenance": provenance, "cases": cases})
        if not projected_labels:
            dump(root / "review_template.json", templates)
        release = {
            "schema_version": 2,
            "class_names": ["rib_fracture"],
            "bbox_format": provenance["bbox_format"],
            "provenance": provenance,
            "partitions": detector,
        }
        name = "detector_projected.json" if projected_labels else "detector.json"
        dump(root / name, {**release, "sha256": canonical_digest(release)})
        dump(
            root / "qa.json", {**counts, **strata, "review_decisions": dict(decisions)}
        )
        root.rename(out)
    return counts
