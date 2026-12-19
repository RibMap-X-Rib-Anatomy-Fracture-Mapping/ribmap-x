"""Prepare selected cases from a fresh FRAC-01 v1 CT audit for FRAC-02 projection."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ribmapx.drr.dataset import safe_relpath
from ribmapx.drr.fracture_inputs import open_volume, validate_annotations
from ribmapx.preprocessing.fracture_data import official_split as ribfrac_partition


def _zip_index(archives: Sequence[Path]) -> dict[str, list[Path]]:
    # Index names only. Do not decompress a cohort or infer a source by basename.
    members: dict[str, list[Path]] = defaultdict(list)
    for archive in archives:
        path = archive.resolve(strict=True)
        with zipfile.ZipFile(path) as source:
            for member in source.infolist():
                if not member.is_dir():
                    members[safe_relpath(member.filename)].append(path)
    return members


def _resolve_volume(
    audited_path: str, root: Path, members: dict[str, list[Path]]
) -> tuple[Path, str | None]:
    relative = safe_relpath(audited_path)
    candidates: list[tuple[Path, str | None]] = [
        (archive, relative) for archive in members.get(relative, ())
    ]
    if root.is_dir():
        file = (root / relative).resolve()
        if not file.is_relative_to(root):
            raise ValueError(f"Audited path outside data root: {audited_path}")
        if file.is_file():
            candidates.append((file, None))
    if len(candidates) != 1:
        raise ValueError(f"Missing or ambiguous audited NIfTI path: {audited_path}")
    return candidates[0]


def prepare(
    audit: Path,
    root: Path,
    s1: Path,
    case_ids: list[str] | None,
    verified_by: str,
    *,
    all_eligible: bool = False,
    official_split: str = "all",
    source_zips: Sequence[Path] = (),
) -> dict[str, Any]:
    """Use the exact audited relative paths within the staged directory and/or ZIPs."""
    raw = audit.read_bytes()
    inventory = json.loads(raw)
    drr = json.loads(s1.read_bytes())
    roster = inventory["split"]
    if (
        inventory["version"] != 1
        or roster["policy"] != "ribfrac_official"
        or inventory["source_sha256"].get("drr_manifest_sha256") != drr["sha256"]
    ):
        raise ValueError("Expected FRAC-01 v1 audited against this S1 manifest")
    requested = set(case_ids or ())
    if (
        not verified_by.strip()
        or bool(requested) == all_eligible
        or len(requested) != len(case_ids or ())
        or official_split not in {"train", "val", "all"}
    ):
        raise ValueError(
            "Specify a verifier, valid split and distinct cases or all-eligible"
        )
    root = root.resolve(strict=True)
    archives = source_zips if root.is_dir() else [root, *source_zips]
    members = _zip_index(archives)
    pa_records = {}
    for record in drr["samples"]:
        if record["view_id"] == "pa_00":
            cid = record["ct_id"]
            if cid in pa_records:
                raise ValueError(f"{cid}: duplicate S1 PA record")
            pa_records[cid] = record
    rows = []
    seen = set()
    for case in inventory["cases"]:
        cid = case["case_id"]
        if not all_eligible and cid not in requested:
            continue
        if cid in seen:
            raise ValueError(f"{cid}: duplicate FRAC-01 inventory row")
        seen.add(cid)
        official = case["official_split"]
        if official != ribfrac_partition(cid):
            raise ValueError(f"{cid}: official split contradicts RibFrac release")
        if (
            official not in {"train", "val"}
            or official_split not in {"all", official}
            or cid not in roster["partitions"][official]
            or case["qa_status"] != "valid"
            or case["ribseg_qa_status"] != "valid"
            or case["label_rib_grid_match"] is not True
            or case["annotation_status"] not in {"positive", "negative"}
            or case["qa_reasons"]
            or case["ribseg_qa_reasons"]
            or case["mask_only_label_ids"]
            or case["csv_only_label_ids"]
            or case["s1_split"] not in {"train", "val"}
            or not any(
                v["view_id"] == "pa_00" and v["qa_status"] == "valid"
                for v in case["drr_views"]
            )
        ):
            if all_eligible:
                continue
            raise ValueError(
                f"{cid}: not eligible in full CT/anatomy/PA audit for this split"
            )
        if any(
            cid in ids
            for partition, ids in roster["partitions"].items()
            if partition != official
        ):
            raise ValueError(f"{cid}: conflicting official partition assignments")
        rec = pa_records.get(cid)
        if not rec or rec["qa_status"] != "valid" or rec["split"] != case["s1_split"]:
            raise ValueError(f"{cid}: audit contradicts S1 PA record")
        instances = case["instances"]
        row = {
            "ct_id": cid,
            "official_split": official,
            "split": case["s1_split"],
            "status": "verified",
            "annotation_status": case["annotation_status"],
            "instance_ids": [i["label_id"] for i in instances],
            "instance_label_codes": {
                str(i["label_id"]): i["label_code"] for i in instances
            },
        }
        validate_annotations(row)
        for role, name, s1_digest in (
            ("image", "ct", rec["ct_sha256"]),
            ("rib-seg", "ribseg", rec["seg_sha256"]),
            ("label", "fracture", None),
        ):
            path, member = _resolve_volume(case["paths"][role], root, members)
            with open_volume(path, member) as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if name != "fracture" and digest != s1_digest:
                raise ValueError(f"{cid}: {name} SHA-256 mismatch with S1 PA record")
            row[f"{name}_sha256"] = digest
            row[f"{name}_path"] = str(path)
            if member is not None:
                row[f"{name}_member"] = member
        rows.append(row)
    missing = requested - seen
    if missing:
        raise ValueError(f"Cases missing from FRAC-01 inventory: {sorted(missing)}")
    if not rows:
        raise ValueError("No eligible FRAC-01 cases in the selected partition")
    return {
        "verification_ref": f"{audit.name}#sha256={hashlib.sha256(raw).hexdigest()}",
        "verified_by": verified_by,
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "root", "s1-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--source-zip",
        type=Path,
        action="append",
        default=[],
        help="Additional local ZIP containing exact audited relative paths (repeatable)",
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--case", action="append", help="Repeat for each audited case"
    )
    selection.add_argument("--all-eligible", action="store_true")
    parser.add_argument(
        "--official-split", choices=("train", "val", "all"), default="all"
    )
    parser.add_argument(
        "--verified-by",
        required=True,
        help="Source verifier or technical verification process, not a visibility review",
    )
    args = parser.parse_args()
    doc = prepare(
        args.audit,
        args.root,
        args.s1_manifest,
        args.case,
        args.verified_by,
        all_eligible=args.all_eligible,
        official_split=args.official_split,
        source_zips=args.source_zip,
    )
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(doc, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
