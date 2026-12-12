"""Evaluation script for RibMap-X SEG-S0 baseline.

Loads a model checkpoint, runs inference on the designated split,
computes metrics conforming to docs/RibMap-X_experiment_protocol.md v1.0,
and exports comprehensive per-image, per-rib, and macro reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

# Ensure src/ is accessible
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ribmapx.evaluation.metrics import (
    DatasetEvaluationResult,
    evaluate_dataset,
    export_results_to_csv,
)
from ribmapx.preprocessing.vindr import (
    Source,
    VinDrDataset,
    collate_vindr,
    load_annotations,
    load_config,
)
from ribmapx.segmentation.model import build_model

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("evaluate_s0")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
        "--images", type=str, default=None, help="Data.zip or image directory."
    )
    parser.add_argument(
        "--annotations",
        type=str,
        default=None,
        help="Annotations.zip or annotation directory.",
    )
    parser.add_argument(
        "--train-json",
        type=str,
        default="Annotations/train/Vindr_RibCXR_train_mask.json",
        help="Relative train annotation path used to validate the frozen manifest.",
    )
    parser.add_argument(
        "--holdout-json",
        type=str,
        default="Annotations/test/Vindr_RibCXR_val_mask.json",
        help="Relative official holdout annotation path.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Frozen split manifest (defaults to the path in the config).",
    )
    parser.add_argument(
        "--groups",
        type=str,
        default=None,
        help="Optional verified image-to-patient/case grouping JSON.",
    )
    parser.add_argument(
        "--confirm-final-holdout",
        action="store_true",
        help="Required with --split test to explicitly authorize final holdout evaluation.",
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
    return parser.parse_args(argv)


def export_metrics(
    result: DatasetEvaluationResult,
    output_dir: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save evaluation results to JSON and print summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "evaluation_summary.json"
    full_path = output_dir / "evaluation_full.json"

    data = result.to_dict()
    if metadata:
        data["metadata"] = metadata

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


def _resolve_sources(
    images_arg: str | None,
    annotations_arg: str | None,
    local_root: str,
) -> tuple[Path, Path]:
    """Resolve image and annotation archives using the same local layout as training."""
    project_root = Path(__file__).resolve().parents[1]
    configured_root = Path(local_root)
    if not configured_root.is_absolute():
        configured_root = project_root / configured_root

    image_candidates = [
        project_root / "data" / "Data.zip",
        configured_root / "Data.zip",
        configured_root / "data.zip",
        configured_root,
        project_root / "Data.zip",
    ]
    annotation_candidates = [
        project_root / "data" / "Annotations.zip",
        configured_root / "Annotations.zip",
        configured_root / "annotations.zip",
        configured_root,
        project_root / "Annotations.zip",
    ]
    images = (
        Path(images_arg).resolve()
        if images_arg
        else next((p.resolve() for p in image_candidates if p.exists()), None)
    )
    annotations = (
        Path(annotations_arg).resolve()
        if annotations_arg
        else next((p.resolve() for p in annotation_candidates if p.exists()), None)
    )
    if images is None or annotations is None:
        raise FileNotFoundError(
            "VinDr sources were not found. Pass --images and --annotations explicitly."
        )
    return images, annotations


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger.info("Initializing RibMap-X S0 Evaluation...")
    logger.info(f"Split: {args.split}")
    logger.info(f"Config: {args.config}")

    if args.split == "test" and not args.confirm_final_holdout:
        raise SystemExit(
            "The official holdout is reserved for one final evaluation. "
            "Pass --confirm-final-holdout only when running the locked final benchmark."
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
    if args.split == "synthetic":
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

    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required for real VinDr evaluation.")

    # Real checkpoint inference on VinDr-RibCXR split ('val' or final 'test').
    import torch
    from torch.utils.data import DataLoader

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        return 1

    config = load_config(args.config)
    configured_threshold = float(config["evaluation"]["threshold"])
    if not math.isclose(args.threshold, configured_threshold, abs_tol=1e-9):
        raise ValueError(
            f"Evaluation threshold {args.threshold} differs from locked config "
            f"threshold {configured_threshold}"
        )

    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    logger.info(f"Evaluating checkpoint: {ckpt_path} (SHA-256: {ckpt_sha256[:16]}...)")

    images_path, annotations_path = _resolve_sources(
        args.images, args.annotations, config["data"]["local_root"]
    )
    img_source = Source(images_path)
    ann_source = Source(annotations_path)
    train_raw, train_ann_sha = load_annotations(ann_source, args.train_json)
    holdout_raw, holdout_ann_sha = load_annotations(ann_source, args.holdout_json)
    hashes = {
        "train": train_ann_sha,
        "holdout": holdout_ann_sha,
    }
    manifest_path = Path(
        args.manifest or config["data"]["internal_validation"]["frozen_split_manifest"]
    )
    if not manifest_path.is_absolute():
        manifest_path = Path(__file__).resolve().parents[1] / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_sha256 = str(manifest["sha256"])
    groups = (
        json.loads(Path(args.groups).read_text(encoding="utf-8"))
        if args.groups
        else None
    )

    ds = VinDrDataset(
        img_source,
        train_raw,
        holdout_raw,
        manifest,
        hashes,
        config,
        args.split,
        groups=groups,
        allow_holdout=args.split == "test",
    )
    if args.split == "test":
        expected_count = int(config["data"]["official_holdout_count"])
        if len(ds) != expected_count:
            raise ValueError(
                f"Final holdout must contain {expected_count} images; found {len(ds)}"
            )
        started_at = datetime.now(UTC).isoformat(timespec="seconds")
        logger.warning(
            "FINAL_HOLDOUT_EVALUATION_STARTED timestamp_utc=%s split_sha256=%s "
            "checkpoint_sha256=%s. This test split is reserved for one final run.",
            started_at,
            split_sha256,
            ckpt_sha256,
        )
    loader = DataLoader(
        ds,
        batch_size=int(config.get("evaluation", {}).get("batch_size", 4)),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_vindr,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, pretrained=False)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), dict):
        raise TypeError("Expected a full-state trainer checkpoint with a 'model' key")
    state_dict = ckpt["model"]
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    preds: list[np.ndarray] = []
    gts: list[np.ndarray] = []
    ids: list[str] = []
    original_shapes: list[tuple[int, int]] = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            logits = model(images)
            probs = torch.sigmoid(logits)
            pred_bin = (probs >= args.threshold).to(torch.uint8).cpu().numpy()
            gt_np = np.nan_to_num(batch["masks"].numpy(), nan=0.0).astype(np.uint8)
            meta_list = batch.get("metadata", [])
            for idx in range(pred_bin.shape[0]):
                preds.append(pred_bin[idx])
                gts.append(gt_np[idx])
                shape = (
                    meta_list[idx].get("original_shape")
                    if idx < len(meta_list)
                    else None
                )
                if shape is None or len(shape) != 2:
                    raise ValueError("Dataset batch is missing original_shape metadata")
                original_shapes.append((int(shape[0]), int(shape[1])))
                img_id = (
                    meta_list[idx].get("image_id", f"{args.split}_{len(ids):03d}")
                    if idx < len(meta_list)
                    else f"{args.split}_{len(ids):03d}"
                )
                ids.append(str(img_id))

    logger.info(f"Completed inference on {len(preds)} images (split={args.split}).")
    if args.split == "test" and len(preds) != int(
        config["data"]["official_holdout_count"]
    ):
        raise ValueError("Inference did not produce all official holdout images")
    res = evaluate_dataset(
        predictions=preds,
        ground_truths=gts,
        image_ids=ids,
        original_shapes=original_shapes,
        compute_surface_distances=not args.skip_surface_distances,
        iou_threshold=0.50,
    )
    eval_metadata = {
        "split": args.split,
        "config": str(args.config),
        "threshold": float(args.threshold),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "split_sha256": split_sha256,
        "num_images": len(preds),
        "evaluation_started_at_utc": started_at if args.split == "test" else None,
        "surface_distance_units": "original_image_pixels",
    }
    export_metrics(res, Path(args.output_dir), metadata=eval_metadata)
    return 0


if __name__ == "__main__":
    sys.exit(main())
