"""Project RibFrac instances into the existing S1 PA images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from ribmapx.drr import generate_fracture_dataset, load_drr_camera_config
from ribmapx.drr.dataset import validate_drr_manifest
from ribmapx.drr.renderer import DRRCameraConfig
from ribmapx.drr.ribfrac_staging import eligible_records, stage_sources
from ribmapx.preprocessing.fracture_data import audit_ct
from scripts.prepare_frac02_inputs import prepare


def generate_from_raw(
    raw_root: Path,
    s1: Path,
    split_path: Path,
    output: Path,
    camera: DRRCameraConfig,
    split: dict,
    min_rib_fraction: float,
    *,
    expected_cases: set[str] | None = None,
) -> dict:
    from ribmapx.detection.release import load_drr

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}; choose a new directory"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="projected-drr-", dir=output.parent) as temp:
        work = Path(temp)
        audit = work / "ct_manifest.json"
        inventory = audit_ct(
            raw_root,
            s1_split_path=split_path,
            drr_manifest_path=s1,
            train_val_only=True,
        )
        audit.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
        cases = work / "projection_inputs.json"
        verified = prepare(
            audit, raw_root, s1, None, "automatic_sha256", all_eligible=True
        )
        retained = {row["ct_id"] for row in verified["cases"]}
        if expected_cases is not None and retained != expected_cases:
            raise ValueError(
                f"Automatic RibFrac audit retained {len(retained)}/{len(expected_cases)} "
                "locked S1 cases; refusing to publish a partial cohort"
            )
        cases.write_text(json.dumps(verified, indent=2) + "\n", encoding="utf-8")
        print(
            f"Projecting labels for {len(verified['cases'])} verified RibFrac CTs",
            file=sys.stderr,
        )
        staged = work / "release"
        counts = generate_fracture_dataset(
            cases,
            s1,
            None,
            staged,
            0,
            camera,
            split,
            min_rib_fraction=min_rib_fraction,
            projected_labels=True,
        )
        load_drr(staged / "detector_projected.json", s1.parent, None)
        audit.rename(staged / audit.name)
        cases.rename(staged / cases.name)
        staged.rename(output)
        return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--frac01", type=Path, help="Verified FRAC-01 case export JSON"
    )
    sources.add_argument(
        "--raw-root",
        type=Path,
        help="Extracted RibFrac CTs, fracture labels and RibSeg masks",
    )
    sources.add_argument(
        "--fetch-ribfrac",
        action="store_true",
        help="Stage all locked source CTs and masks on node scratch",
    )
    parser.add_argument(
        "--ribseg-archive",
        type=Path,
        help="Reuse a local RibSeg v2 ZIP with --fetch-ribfrac",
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
        "--projected-labels",
        action="store_true",
        help="Export geometric training boxes without image-by-image review (threshold 0)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "--min-rib-fraction",
        type=float,
        default=0.5,
        help="Minimum 3D lesion fraction on a single rib (strictly greater than cutoff)",
    )
    args = parser.parse_args()
    camera = load_drr_camera_config(ROOT / "configs/drr/pa_calibrated_v1.yaml")
    split_path = ROOT / "configs/splits/ribseg_ct_v1.json"
    split = json.loads(split_path.read_bytes())
    if args.ribseg_archive and not args.fetch_ribfrac:
        parser.error("--ribseg-archive requires --fetch-ribfrac")
    if args.fetch_ribfrac:
        from ribmapx.detection.release import S1

        if (
            not args.projected_labels
            or args.reviews is not None
            or args.threshold_mm != 0
        ):
            parser.error(
                "--fetch-ribfrac requires --projected-labels and --threshold-mm 0"
            )
        manifest = json.loads(args.s1_manifest.read_bytes())
        validate_drr_manifest(manifest, split_manifest=split)
        if manifest["sha256"] != S1:
            parser.error("Expected the locked S1 PA manifest before staging RibFrac")
        records = eligible_records(manifest)
        with stage_sources(records, args.ribseg_archive) as raw:
            counts = generate_from_raw(
                raw,
                args.s1_manifest,
                split_path,
                args.output,
                camera,
                split,
                args.min_rib_fraction,
                expected_cases=set(records),
            )
        print(json.dumps(counts, sort_keys=True))
        return
    if args.raw_root is not None:
        if (
            not args.projected_labels
            or args.reviews is not None
            or args.threshold_mm != 0
        ):
            parser.error("--raw-root requires --projected-labels and --threshold-mm 0")
        counts = generate_from_raw(
            args.raw_root,
            args.s1_manifest,
            split_path,
            args.output,
            camera,
            split,
            args.min_rib_fraction,
        )
        print(json.dumps(counts, sort_keys=True))
        return
    counts = generate_fracture_dataset(
        args.frac01,
        args.s1_manifest,
        args.reviews,
        args.output,
        args.threshold_mm,
        camera,
        split,
        min_rib_fraction=args.min_rib_fraction,
        projected_labels=args.projected_labels,
    )
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
