"""Evaluation script for RibMap-X SEG-S0 baseline.

Loads a model checkpoint, runs inference on the designated split,
computes metrics conforming to docs/RibMap-X_experiment_protocol.md v1.0,
and exports comprehensive per-image, per-rib, and macro reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

# Ensure src/ is accessible
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ribmapx.evaluation.metrics import (
    DatasetEvaluationResult,
    evaluate_dataset,
    export_results_to_csv,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("evaluate_s0")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RibMap-X SEG-S0 Segmentation Checkpoint on VinDr-RibCXR."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/segmentation/s0.yaml",
        help="Path to segmentation YAML configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint weights (.pt / .pth). If omitted, can evaluate precomputed predictions.",
    )
    parser.add_argument(
        "--predictions-dir",
        type=str,
        default=None,
        help="Path to directory containing precomputed .npy / .npz predictions for offline evaluation.",
    )
    parser.add_argument(
        "--ground-truth-dir",
        type=str,
        default=None,
        help="Path to directory containing ground truth masks.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["val", "test", "synthetic"],
        default="val",
        help="Dataset split to evaluate ('val' during tuning, 'test' only for one final locked benchmark).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evaluation/s0",
        help="Directory where evaluation metrics JSON/CSV will be exported.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Sigmoid threshold for converting logits to binary masks (fixed at 0.50 per protocol).",
    )
    parser.add_argument(
        "--skip-surface-distances",
        action="store_true",
        help="Skip HD95 and ASSD computation for rapid debugging.",
    )
    return parser.parse_args()


def export_metrics(result: DatasetEvaluationResult, output_dir: Path) -> None:
    """Save evaluation results to JSON and print summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "evaluation_summary.json"
    full_path = output_dir / "evaluation_full.json"

    data = result.to_dict()

    # Save full results with all per-image details
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    # Save compact summary without per-image details
    summary_data = {k: v for k, v in data.items() if k != "images"}
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    # Export CSV tables for convenient analysis & reporting
    per_rib_csv, per_image_csv = export_results_to_csv(result, output_dir)

    logger.info("Evaluation metrics exported:")
    logger.info(f"  - Summary JSON: {summary_path}")
    logger.info(f"  - Full JSON: {full_path}")
    logger.info(f"  - Per-rib CSV: {per_rib_csv}")
    logger.info(f"  - Per-image CSV: {per_image_csv}")

    # Print nicely formatted summary table
    print("\n" + "=" * 65)
    print("           RIBMAP-X SEG-S0 EVALUATION SUMMARY")
    print("=" * 65)
    print(f" Evaluated Images:           {result.num_images}")
    print(f" Total Valid Rib Instances:  {result.total_valid_ribs}")
    print("-" * 65)
    print(" PRIMARY ENDPOINT:")
    print(f"   * Dataset Macro Dice:     {result.dataset_macro_dice:.4f}")
    print("-" * 65)
    print(" SECONDARY METRICS:")
    print(f"   * Dataset Macro IoU:      {result.dataset_macro_iou:.4f}")
    print(f"   * Macro Precision:        {result.dataset_macro_precision:.4f}")
    print(f"   * Macro Recall:           {result.dataset_macro_recall:.4f}")
    hd95_str = (
        f"{result.dataset_mean_hd95:.2f} px"
        if result.dataset_mean_hd95 is not None
        else "N/A"
    )
    assd_str = (
        f"{result.dataset_mean_assd:.2f} px"
        if result.dataset_mean_assd is not None
        else "N/A"
    )
    print(f"   * Mean HD95:              {hd95_str}")
    print(f"   * Mean ASSD:              {assd_str}")
    print(f"   * Undefined HD95 Count:   {result.total_undefined_hd95_count}")
    print("-" * 65)
    print(" ANATOMY IDENTIFICATION (IoU >= 0.50):")
    print(f"   * Rib ID Recall:          {result.rib_identification_recall:.4f}")
    print(f"   * Localization Recall:    {result.rib_localization_recall:.4f}")
    print(f"   * Wrong-Side Confusions:  {result.wrong_side_count}")
    print(f"   * Wrong-Index Confusions: {result.wrong_index_count}")
    print("=" * 65 + "\n")


def generate_synthetic_evaluation_data(
    n_images: int = 5,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Generate synthetic ground truth and predictions for smoke-testing the pipeline."""
    preds: list[np.ndarray] = []
    gts: list[np.ndarray] = []
    ids: list[str] = []

    for i in range(n_images):
        gt = np.zeros((20, 512, 512), dtype=np.uint8)
        pred = np.zeros((20, 512, 512), dtype=np.uint8)

        # Populate a few ribs (e.g. R1 to R5)
        for r_idx in range(5):
            top = 50 + r_idx * 40
            left = 60 + r_idx * 10
            gt[r_idx, top : top + 25, left : left + 120] = 1
            # Add slight variation to prediction
            shift = i % 3
            pred[r_idx, top + shift : top + 25 + shift, left : left + 120] = 1

        preds.append(pred)
        gts.append(gt)
        ids.append(f"synthetic_{i:03d}")

    return preds, gts, ids


def main() -> int:
    args = parse_args()
    logger.info("Initializing RibMap-X S0 Evaluation...")
    logger.info(f"Split: {args.split}")
    logger.info(f"Config: {args.config}")

    if args.split == "test":
        logger.warning(
            "CAUTION: 'test' split selected. Protocol v1.0 specifies that the 49 holdout test images "
            "are strictly reserved for final benchmark evaluation and MUST NOT be used for model selection!"
        )

    # If evaluating offline from directories containing .npy / .npz masks
    if args.predictions_dir is not None:
        pred_dir = Path(args.predictions_dir)
        gt_dir = Path(args.ground_truth_dir) if args.ground_truth_dir else pred_dir
        logger.info(f"Loading predictions from: {pred_dir}")
        logger.info(f"Loading ground truths from: {gt_dir}")

        pred_files = sorted(list(pred_dir.glob("*.npy")) + list(pred_dir.glob("*.npz")))
        if not pred_files:
            logger.error(f"No .npy or .npz files found in {pred_dir}")
            return 1

        preds: list[np.ndarray] = []
        gts: list[np.ndarray] = []
        ids: list[str] = []

        for p_file in pred_files:
            img_id = p_file.stem
            gt_file = gt_dir / f"{img_id}.npy"
            if not gt_file.exists():
                gt_file = gt_dir / f"{img_id}.npz"
            if not gt_file.exists():
                logger.warning(f"Ground truth not found for {img_id}, skipping.")
                continue

            p_data = np.load(p_file)
            p_arr = (
                p_data["arr_0"] if isinstance(p_data, np.lib.npyio.NpzFile) else p_data
            )
            g_data = np.load(gt_file)
            g_arr = (
                g_data["arr_0"] if isinstance(g_data, np.lib.npyio.NpzFile) else g_data
            )

            # Ensure (20, H, W) shape even if arrays contain batch dimension (1, 20, H, W)
            if p_arr.ndim == 4 and p_arr.shape[0] == 1:
                p_arr = p_arr.squeeze(0)
            if g_arr.ndim == 4 and g_arr.shape[0] == 1:
                g_arr = g_arr.squeeze(0)

            if p_arr.min() < 0.0 or p_arr.max() > 1.0:
                p_arr = 1.0 / (1.0 + np.exp(-p_arr))
            p_bool = (p_arr >= args.threshold).astype(np.uint8)

            preds.append(p_bool)
            gts.append(g_arr.astype(np.uint8))
            ids.append(img_id)

        logger.info(f"Loaded {len(preds)} matched evaluation samples.")
        res = evaluate_dataset(
            predictions=preds,
            ground_truths=gts,
            image_ids=ids,
            compute_surface_distances=not args.skip_surface_distances,
            iou_threshold=args.threshold,
        )
        export_metrics(res, Path(args.output_dir))
        return 0

    # If running with synthetic mock data (e.g. smoke test or CI test)
    if args.split == "synthetic" or args.checkpoint is None:
        logger.info(
            "Running evaluation in synthetic validation mode (no checkpoint provided)..."
        )
        preds, gts, ids = generate_synthetic_evaluation_data(n_images=5)
        res = evaluate_dataset(
            predictions=preds,
            ground_truths=gts,
            image_ids=ids,
            compute_surface_distances=not args.skip_surface_distances,
            iou_threshold=args.threshold,
        )
        export_metrics(res, Path(args.output_dir))
        return 0

    # In full training integration (Task 2 & 4), model inference runs here
    logger.info(f"Evaluating checkpoint: {args.checkpoint}")
    # Placeholder for full dataloader & model inference integration when Task 1 & 2 are ready
    return 0


if __name__ == "__main__":
    sys.exit(main())
