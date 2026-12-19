"""Project approved RibFrac instances into existing S1 PA images; never render a new DRR."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ribmapx.drr import generate_fracture_dataset, load_drr_camera_config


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
    parser.add_argument(
        "--min-rib-fraction",
        type=float,
        default=0.5,
        help="Minimum 3D lesion fraction on a single rib (strictly greater than cutoff)",
    )
    args = parser.parse_args()
    camera = load_drr_camera_config(ROOT / "configs/drr/pa_calibrated_v1.yaml")
    split = json.loads((ROOT / "configs/splits/ribseg_ct_v1.json").read_bytes())
    counts = generate_fracture_dataset(
        args.frac01,
        args.s1_manifest,
        args.reviews,
        args.output,
        args.threshold_mm,
        camera,
        split,
        min_rib_fraction=args.min_rib_fraction,
    )
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
