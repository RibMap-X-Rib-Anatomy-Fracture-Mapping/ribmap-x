"""Prepare selected cases from a fresh FRAC-01 v1 CT audit for FRAC-02 projection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def prepare(audit: Path, root: Path, s1: Path, case_ids: list[str], verified_by: str):
    """The operator must supply the same staged volumes that produced the audit."""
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
    if not verified_by.strip() or not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("Specify a verifier and distinct case IDs")
    root = root.resolve(strict=True)
    rows = []
    requested = set(case_ids)
    for case in inventory["cases"]:
        cid = case["case_id"]
        if cid not in requested:
            continue
        requested.remove(cid)
        official = case["official_split"]
        if (
            official not in {"train", "val"}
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
            raise ValueError(f"{cid}: not eligible in full CT/anatomy/PA audit")
        row = {
            "ct_id": cid,
            "official_split": official,
            "split": case["s1_split"],
            "status": "verified",
            "instance_ids": [i["label_id"] for i in case["instances"]],
        }
        for role, name in (
            ("image", "ct"),
            ("rib-seg", "ribseg"),
            ("label", "fracture"),
        ):
            path = (root / case["paths"][role]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f"{cid}: audited path outside data root")
            row[f"{name}_path"] = str(path)
            with path.open("rb") as stream:
                row[f"{name}_sha256"] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
        rows.append(row)
    if requested:
        raise ValueError(f"Cases missing from FRAC-01 inventory: {sorted(requested)}")
    return {
        "verification_ref": f"{audit.resolve()}#sha256={hashlib.sha256(raw).hexdigest()}",
        "verified_by": verified_by,
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "root", "s1-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--case", action="append", required=True, help="Repeat for each audited case"
    )
    parser.add_argument(
        "--verified-by",
        required=True,
        help="Source verifier or technical verification process, not a visibility review",
    )
    args = parser.parse_args()
    doc = prepare(args.audit, args.root, args.s1_manifest, args.case, args.verified_by)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(doc, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
