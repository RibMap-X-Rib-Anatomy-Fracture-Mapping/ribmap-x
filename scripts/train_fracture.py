"""Train FRAC-03 on the locked X-Raydar cohort or synthetic smoke data."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.detection.model import coco_weights
from ribmapx.detection.pipeline import run_pipeline
from ribmapx.detection.release import (
    approval,
    finalize_real,
    load_config,
    read_real_release,
)
from ribmapx.detection.xraydar import fetch_plan, stage_development, validate_plan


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
    parser.add_argument(
        "--real-release", type=Path, help="Existing or to-be-created X-Raydar manifest"
    )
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
    actions.add_argument(
        "--stage-xraydar",
        action="store_true",
        help="Stage the approved X-Raydar train/val PNGs on job scratch",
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
        root = nullcontext(args.real_root)
        create_release = False
        if args.stage_xraydar or args.real_root is not None:
            if not args.real_release or (args.stage_xraydar and args.real_root):
                parser.error(
                    "Use --real-release with one of --stage-xraydar or --real-root"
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
            gate = approval(approved_condition)["real"]
            expected, digest = gate["plan_sha256"], gate["release_sha256"]
            create_release = not args.real_release.is_file()
            if create_release:
                plan = fetch_plan()
                validate_plan(plan, expected)
            else:
                plan = read_real_release(args.real_release, expected, digest)["plan"]
            if args.stage_xraydar:
                root = stage_development(plan)
        with root as real_root:
            if create_release:
                result = finalize_real(
                    plan, real_root, args.real_release, expected, digest
                )
                print(
                    f"X-Raydar release SHA-256: {result['release_sha256']}",
                    file=sys.stderr,
                )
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
                real_release=args.real_release,
                real_root=real_root,
                drr_release=args.drr_release,
                drr_root=args.drr_root,
                projected_drr=args.projected_drr,
            )
        print(json.dumps(summary, indent=2))
    except (ValueError, KeyError, FileExistsError) as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.error(f"FRAC-03 file operation failed ({type(exc).__name__})")


if __name__ == "__main__":
    main()
