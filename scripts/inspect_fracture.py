"""Audit VinDr-CXR feasibility and optionally inventory RibFrac CT data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure src/ is discoverable when invoked directly as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ribmapx.detection.audit import (
    DEFAULT_IOU_THRESHOLDS,
    run_cxr_audit,
    write_feasibility_reports,
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the FRAC-01 CXR audit CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ct-root",
        type=Path,
        help="Extracted RibFrac directory with optional S1 manifests.",
    )
    parser.add_argument(
        "--annotations-train",
        default="data/vindr-cxr/annotations/annotations_train.csv",
        help="Path to VinDr-CXR annotations_train.csv.",
    )
    parser.add_argument(
        "--image-labels-train",
        default=None,
        help="Optional path to VinDr-CXR image_labels_train.csv.",
    )
    parser.add_argument(
        "--annotations-test",
        default=None,
        help="Optional path to VinDr-CXR annotations_test.csv (rad_id optional).",
    )
    parser.add_argument(
        "--image-labels-test",
        default=None,
        help="Optional path to VinDr-CXR image_labels_test.csv.",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help="Optional VinDr-CXR image directory or ZIP for overlap/sample QA.",
    )
    parser.add_argument(
        "--vindr-ribcxr-images",
        default=None,
        help="Optional VinDr-RibCXR image directory or Data.zip for S0 overlap audit.",
    )
    parser.add_argument(
        "--vindr-ribcxr-split",
        default="data/splits/vindr_ribcxr_real_v1.json",
        help="Path to frozen VinDr-RibCXR S0 split manifest JSON.",
    )
    parser.add_argument(
        "--id-mapping-json",
        default=None,
        help="Optional JSON mapping VinDr-CXR image_id -> VinDr-RibCXR ID(s).",
    )
    parser.add_argument(
        "--iou-thresholds",
        nargs="+",
        type=float,
        default=list(DEFAULT_IOU_THRESHOLDS),
        help="IoU thresholds for multi-reader 'Rib fracture' clustering.",
    )
    parser.add_argument(
        "--min-positive-images",
        type=int,
        default=None,
        help=(
            "Optional protocol-approved minimum positive 'Rib fracture' image threshold. "
            "Leave unset unless an explicit protocol amendment ratifies a threshold."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for candidate split generation (default: 42).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="Number of positive CXR images for bounded pixel QA metadata (0..10).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/frac_01_audit",
        help="Output directory for feasibility_report.json and feasibility_summary.md.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help=(
            "Emit a BLOCKED feasibility report instead of failing when "
            "--annotations-train is not staged on disk."
        ),
    )
    parser.add_argument(
        "--quarantine-invalid-boxes",
        action="store_true",
        help="Report invalid boxes and exclude affected images from candidate splits.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the FRAC-01 CXR feasibility audit CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not 0 <= args.samples <= 10:
        parser.error("--samples must be between 0 and 10")
    if args.min_positive_images is not None and args.min_positive_images < 1:
        parser.error("--min-positive-images must be >= 1 when provided")

    ann_train_path = Path(args.annotations_train)
    if not ann_train_path.is_file() and not args.allow_missing:
        print(
            f"Error: annotations_train.csv not found at {ann_train_path}. "
            "Pass --allow-missing to emit a BLOCKED feasibility report.",
            file=sys.stderr,
        )
        return 2

    report = run_cxr_audit(
        strict_boxes=not args.quarantine_invalid_boxes,
        annotations_train_path=ann_train_path,
        image_labels_train_path=(
            Path(args.image_labels_train) if args.image_labels_train else None
        ),
        annotations_test_path=(
            Path(args.annotations_test) if args.annotations_test else None
        ),
        image_labels_test_path=(
            Path(args.image_labels_test) if args.image_labels_test else None
        ),
        images_dir=Path(args.images_dir) if args.images_dir else None,
        vindr_ribcxr_images=(
            Path(args.vindr_ribcxr_images) if args.vindr_ribcxr_images else None
        ),
        vindr_ribcxr_split_path=(
            Path(args.vindr_ribcxr_split) if args.vindr_ribcxr_split else None
        ),
        id_mapping_json_path=(
            Path(args.id_mapping_json) if args.id_mapping_json else None
        ),
        iou_thresholds=args.iou_thresholds,
        min_positive_images=args.min_positive_images,
        seed=args.seed,
        samples=args.samples,
    )
    output = Path(args.output_dir)
    if args.ct_root:
        from ribmapx.preprocessing.fracture_data import audit_ct

        inventory = audit_ct(args.ct_root)
        output.mkdir(parents=True, exist_ok=True)
        for name, data in (
            ("ct_manifest", inventory),
            ("ct_split", inventory["split"]),
        ):
            (output / f"{name}.json").write_text(
                json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        report["ct_inventory"] = {
            "cases": len(inventory["cases"]),
            "valid_by_partition": {
                k: len(v) for k, v in inventory["split"]["partitions"].items()
            },
            "split_sha256": inventory["split"]["sha256"],
        }
    json_path, md_path = write_feasibility_reports(report, output)
    summary = {
        "ct_inventory": report.get("ct_inventory"),
        "feasibility_verdict": report["feasibility_verdict"],
        "eligible_positive_rib_fracture_images": report[
            "eligible_positive_rib_fracture_images"
        ],
        "s0_overlap_status": report["s0_overlap_audit"]["verification_status"],
        "blocking_reasons": report["blocking_reasons"],
        "report_json": str(json_path),
        "summary_md": str(md_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
