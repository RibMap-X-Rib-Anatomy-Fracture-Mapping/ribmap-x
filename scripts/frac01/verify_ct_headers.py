"""Compare staged 352-byte RibFrac NIfTI headers with both mask grids."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ribmapx.preprocessing.fracture_data import _grid_from_image


def check_header(raw: bytes, geometry: dict) -> dict:
    if len(raw) != 352 or raw[344:348] != b"n+1\x00":
        raise ValueError("Expected a 352-byte single-file NIfTI-1 header")
    grid = _grid_from_image(nib.Nifti1Image.from_bytes(raw))
    errors = {}
    for role in ("label", "rib-seg"):
        reference = geometry[role]
        if list(grid.shape_lps) != reference["shape_lps"]:
            raise ValueError(f"{role} shape mismatch")
        delta = np.abs(grid.affine_lps - np.asarray(reference["affine_lps_mm"]))
        if delta.shape != (4, 4) or not np.isfinite(delta).all() or delta.max() > 1e-3:
            raise ValueError(f"{role} affine mismatch")
        errors[role] = float(delta.max())
    return {
        "header_sha256": hashlib.sha256(raw).hexdigest(),
        "geometry": grid.metadata(),
        "max_affine_delta_mm": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headers", type=Path, default=Path("outputs/ct_headers"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("outputs/frac01_review/ct_manifest.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/frac01_v1/ct_geometry.json")
    )
    args = parser.parse_args()
    source = args.manifest.read_bytes()
    records = {}
    for case in json.loads(source)["cases"]:
        if case["official_split"] == "test":
            continue
        key = case["case_id"]
        unexpected_ribseg_reasons = set(case["ribseg_qa_reasons"]) - {
            "s1_ribseg_excluded"
        }
        if (
            key in records
            or set(case["qa_reasons"]) - {"missing_image"}
            or unexpected_ribseg_reasons
        ):
            raise ValueError(f"Duplicate or failed mask QA: {key}")
        s1_split = case.get("s1_split")
        if s1_split not in {"train", "val", "excluded"}:
            raise ValueError(f"{key}: missing or unexpected s1_split={s1_split!r}")
        valid_pa = any(
            v["qa_status"] == "valid" and v["view_id"] == "pa_00"
            for v in case["drr_views"]
        )
        if s1_split == "excluded" and valid_pa:
            raise ValueError(f"{key}: S1-excluded case cannot have a valid PA DRR")
        raw = (args.headers / f"{key}-image.nii.gz.header").read_bytes()
        try:
            records[key] = check_header(raw, case["geometry"])
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        records[key].update(
            official_split=case["official_split"],
            s1_split=s1_split,
            ribseg_qa_status=case.get("ribseg_qa_status"),
            annotation_status=case.get("annotation_status"),
            instances=len(case["instances"]),
            valid_pa=valid_pa,
        )
    if set(records) != {f"RibFrac{i}" for i in range(1, 501)}:
        raise ValueError("Incomplete released RibFrac roster")
    summary = {
        "released_ct_count": len(records),
        "ribseg_s1_included_count": sum(
            r["s1_split"] != "excluded" for r in records.values()
        ),
        "ribseg_s1_excluded_count": sum(
            r["s1_split"] == "excluded" for r in records.values()
        ),
        "valid_pa_count": sum(r["valid_pa"] for r in records.values()),
        "valid_pa_by_s1_split": {
            part: sum(r["valid_pa"] and r["s1_split"] == part for r in records.values())
            for part in ("train", "val")
        },
        "valid_pa_ribfrac_val_by_s1_split": {
            part: sum(
                r["valid_pa"] and r["official_split"] == "val" and r["s1_split"] == part
                for r in records.values()
            )
            for part in ("train", "val")
        },
    }
    result = {
        "scope": "NIfTI header comparison only. CT voxel data and renderer hashes unverified.",
        "training_status": "BLOCKED",
        "manifest_sha256": hashlib.sha256(source).hexdigest(),
        "summary": summary,
        "cases": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(
        (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    )
    print(
        "Verified grids",
        len(records),
        "PA",
        sum(r["valid_pa"] for r in records.values()),
        "maximum delta",
        max(max(r["max_affine_delta_mm"].values()) for r in records.values()),
    )


if __name__ == "__main__":
    main()
