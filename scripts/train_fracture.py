"""FRAC-03. Smoke is synthetic. Real runs require the reviewed repository gate."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.detection.model import coco_weights
from ribmapx.detection.pipeline import run_pipeline
from ribmapx.detection.real_staging import stage_training_data
from ribmapx.detection.release import ROOT, approval, load_config, review_template


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["F0", "F1"], default="F0")
    parser.add_argument("--sequence", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--end-epoch", type=int, help="Pause at this many epochs per stage"
    )
    parser.add_argument("--bundle", type=Path, help="FRAC-01 v1 directory")
    parser.add_argument("--real-release", type=Path)
    parser.add_argument("--real-root", type=Path)
    parser.add_argument("--drr-release", type=Path, help="Reviewed detector.json v2")
    parser.add_argument(
        "--projected-drr",
        action="store_true",
        help="Exploratory F1 with geometric boxes",
    )
    parser.add_argument(
        "--drr-root", type=Path, help="S1 folder containing drr_manifest.json"
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--smoke-test", action="store_true", help="Offline 128 px smoke"
    )
    actions.add_argument(
        "--full-smoke", action="store_true", help="Synthetic, full size, COCO weights"
    )
    actions.add_argument(
        "--check-gate", action="store_true", help="Check authorization only"
    )
    actions.add_argument("--cache-weights", action="store_true")
    actions.add_argument("--review-template", action="store_true")
    actions.add_argument(
        "--stage-physionet",
        action="store_true",
        help="Train using DICOMs staged on the Slurm node",
    )
    actions.add_argument(
        "--stage-kaggle",
        action="store_true",
        help="Train using Kaggle DICOMs staged on the Slurm node",
    )
    args = parser.parse_args()
    try:
        if args.projected_drr and args.condition != "F1":
            parser.error("--projected-drr requires --condition F1")
        approved_condition = "F0" if args.projected_drr else args.condition
        if args.check_gate:
            approval(approved_condition)
            print(
                "Protocol gate approved. Dataset integrity is checked separately at startup."
            )
            return
        if args.cache_weights:
            coco_weights(load_config()["model"]["weights_sha256"])
            print("COCO_V1 SHA-256 verified")
            return
        if args.review_template:
            if not args.bundle:
                parser.error("Specify --bundle")
            review_template(
                args.bundle, ROOT / "outputs/frac03/real_review_template.json"
            )
            return
        root = nullcontext(args.real_root)
        if args.stage_physionet or args.stage_kaggle:
            if not args.bundle or not args.real_release or args.real_root:
                parser.error(
                    "Remote staging requires --bundle and --real-release without --real-root"
                )
            if args.condition == "F1" and (
                not args.drr_root
                or not (args.drr_root / "drr_manifest.json").is_file()
                or not args.drr_release
                or not args.drr_release.is_file()
            ):
                parser.error(
                    "F1 requires DRR_ROOT with its manifest and the selected DRR release"
                )
            load_config()
            source = "kaggle" if args.stage_kaggle else "physionet"
            root = stage_training_data(
                approved_condition, args.bundle, args.real_release, source
            )
        with root as real_root:
            summary = run_pipeline(
                args.condition,
                args.sequence,
                device=args.device,
                workers=args.workers,
                resume=args.resume,
                end_epoch=args.end_epoch,
                smoke="offline"
                if args.smoke_test
                else "full"
                if args.full_smoke
                else None,
                bundle=args.bundle,
                real_release=args.real_release,
                real_root=real_root,
                drr_release=args.drr_release,
                drr_root=args.drr_root,
                projected_drr=args.projected_drr,
            )
        print(json.dumps(summary, indent=2))
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
