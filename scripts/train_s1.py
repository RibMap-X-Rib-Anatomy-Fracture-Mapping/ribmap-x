"""Train protocol-v1.1 SEG-S1; generated artifacts stay in the chosen run directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.segmentation.s1 import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="S1: ImageNet -> PA DRR pretraining -> VinDr fine-tuning (seed 42)",
    )
    parser.add_argument("--config", default="configs/segmentation/s1.yaml")
    parser.add_argument(
        "--run-dir", required=True, help="Unique local artifact directory"
    )
    parser.add_argument(
        "--stage", choices=("all", "pretrain", "finetune"), default="all"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--resume", action="store_true", help="Resume only this same run directory"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Offline synthetic 64x64 run; not scientific results",
    )
    parser.add_argument(
        "--end-epoch",
        type=int,
        help="Single-stage absolute exclusive pause boundary; never changes protocol maxima",
    )
    parser.add_argument("--drr-root", help="Extracted drr_pa_v1 dataset directory")
    parser.add_argument("--drr-manifest", help="Frozen DRR manifest JSON")
    parser.add_argument("--images", help="VinDr images directory or Data.zip")
    parser.add_argument(
        "--annotations", help="VinDr annotations directory or Annotations.zip"
    )
    parser.add_argument(
        "--real-manifest", help="Existing frozen S0 real split JSON (never regenerated)"
    )
    parser.add_argument(
        "--groups",
        help="Optional verified image-to-patient/case JSON used by frozen split",
    )
    return parser.parse_args()


def main() -> int:
    arguments = vars(parse_args())
    config_path = arguments.pop("config")
    try:
        summary = run_pipeline(config_path, **arguments)
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        print(f"S1 failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
