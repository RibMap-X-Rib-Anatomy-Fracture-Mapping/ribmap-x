"""CLI entrypoint for paired S0 vs S1 holdout ablation evaluation."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ribmapx.evaluation.ablation import evaluate_ablation, export_ablation_report
from ribmapx.evaluation.metrics import (
    DatasetEvaluationResult,
    ImageEvaluationResult,
    evaluate_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired S0 vs S1 holdout ablation evaluation (2,000 bootstrap resamples)."
    )
    parser.add_argument(
        "--s0-eval-json",
        type=str,
        default=None,
        help="Path to S0 evaluation_full.json.",
    )
    parser.add_argument(
        "--s1-eval-json",
        type=str,
        default=None,
        help="Path to S1 evaluation_full.json.",
    )
    parser.add_argument(
        "--patient-ids-json",
        type=str,
        default=None,
        help="Optional JSON mapping image_id -> patient_id for patient-level bootstrap.",
    )
    parser.add_argument(
        "--num-resamples",
        type=int,
        default=2000,
        help="Bootstrap resamples (default: 2000).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Locked random seed (default: 42)."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Sigmoid threshold (locked: 0.50).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evaluation/ablation",
        help="Directory for ablation report outputs.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run offline synthetic 49-image paired smoke test (no holdout data touched).",
    )
    return parser.parse_args()


def _validate_eval_metadata(
    s0_meta: dict[str, object],
    s1_meta: dict[str, object],
    expected_threshold: float,
) -> None:
    """Fail closed unless both results prove locked 49-image holdout provenance."""
    required = {
        "split",
        "threshold",
        "split_sha256",
        "checkpoint_sha256",
        "num_images",
    }
    for label, meta in (("S0", s0_meta), ("S1", s1_meta)):
        if not isinstance(meta, dict):
            raise TypeError(f"{label} evaluation metadata must be a JSON object")
        missing = sorted(required - meta.keys())
        if missing:
            raise ValueError(
                f"{label} evaluation metadata is missing: {', '.join(missing)}"
            )
        if meta["split"] != "test":
            raise ValueError(f"{label} evaluation split must be 'test'")
        try:
            actual_threshold = float(meta["threshold"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} evaluation threshold must be numeric") from exc
        if not math.isfinite(actual_threshold) or not math.isclose(
            actual_threshold, expected_threshold, abs_tol=1e-6
        ):
            raise ValueError(
                f"{label} evaluation threshold {actual_threshold} != expected {expected_threshold}"
            )
        try:
            image_count = int(meta["num_images"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} num_images must be an integer") from exc
        if image_count != 49:
            raise ValueError(f"{label} evaluation must contain 49 holdout images")
        for key in ("split_sha256", "checkpoint_sha256"):
            value = meta[key]
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(
                    f"{label} {key} must be a 64-character lowercase SHA-256"
                )
    s0_split = s0_meta.get("split_sha256")
    s1_split = s1_meta.get("split_sha256")
    if s0_split != s1_split:
        raise ValueError(
            f"Split SHA-256 mismatch between S0 ({s0_split}) and S1 ({s1_split})"
        )
    s0_ckpt = s0_meta.get("checkpoint_sha256")
    s1_ckpt = s1_meta.get("checkpoint_sha256")
    if s0_ckpt == s1_ckpt:
        raise ValueError(
            f"S0 and S1 checkpoint SHA-256 must be distinct (got {s0_ckpt})"
        )


def _load_eval_result_from_json(path: Path) -> DatasetEvaluationResult:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    images = [
        ImageEvaluationResult(
            image_id=str(item["image_id"]),
            valid_rib_count=int(item["valid_rib_count"]),
            macro_dice=float(item["macro_dice"]),
            macro_iou=float(item["macro_iou"]),
            macro_precision=float(item["macro_precision"]),
            macro_recall=float(item["macro_recall"]),
            mean_hd95=float(item["mean_hd95"])
            if item.get("mean_hd95") is not None
            else None,
            mean_assd=float(item["mean_assd"])
            if item.get("mean_assd") is not None
            else None,
            undefined_hd95_count=int(item.get("undefined_hd95_count", 0)),
            false_positive_ribs_count=int(item.get("false_positive_ribs_count", 0)),
        )
        for item in data["images"]
    ]
    return DatasetEvaluationResult(
        num_images=int(data["num_images"]),
        total_valid_ribs=int(data.get("total_valid_ribs", 0)),
        dataset_macro_dice=float(data["dataset_macro_dice"]),
        dataset_macro_iou=float(data["dataset_macro_iou"]),
        dataset_macro_precision=float(data["dataset_macro_precision"]),
        dataset_macro_recall=float(data["dataset_macro_recall"]),
        dataset_mean_hd95=(
            float(data["dataset_mean_hd95"])
            if data.get("dataset_mean_hd95") is not None
            else None
        ),
        dataset_mean_assd=(
            float(data["dataset_mean_assd"])
            if data.get("dataset_mean_assd") is not None
            else None
        ),
        total_undefined_hd95_count=int(data.get("total_undefined_hd95_count", 0)),
        per_rib_macro_dice=dict(data.get("per_rib_macro_dice", {})),
        per_rib_macro_iou=dict(data.get("per_rib_macro_iou", {})),
        rib_identification_recall=float(data["rib_identification_recall"]),
        rib_localization_recall=float(data.get("rib_localization_recall", 0.0)),
        wrong_side_count=int(data.get("wrong_side_count", 0)),
        wrong_index_count=int(data.get("wrong_index_count", 0)),
        images=images,
    )


def _run_synthetic_smoke(
    seed: int,
) -> tuple[DatasetEvaluationResult, DatasetEvaluationResult, list[str]]:
    rng = np.random.default_rng(seed)
    n_images = 49
    h, w, c = 64, 64, 20
    gt_masks = np.zeros((n_images, c, h, w), dtype=np.float32)
    valid_channels = np.ones((n_images, c), dtype=bool)
    s0_preds = np.zeros((n_images, c, h, w), dtype=np.float32)
    s1_preds = np.zeros((n_images, c, h, w), dtype=np.float32)
    image_ids = [f"synth_holdout_{i:03d}" for i in range(n_images)]
    patient_ids = [f"patient_{i // 2:02d}" for i in range(n_images)]

    for i in range(n_images):
        for ch in range(c):
            y0 = 4 + (ch % 10) * 5
            gt_masks[i, ch, y0 : y0 + 3, 10:54] = 1.0
            s0_preds[i, ch, y0 : y0 + 3, 12:52] = 0.8
            s1_preds[i, ch, y0 : y0 + 3, 10:53] = 0.85
            if rng.random() < 0.05:
                valid_channels[i, ch] = False

    s0_res = evaluate_dataset(
        predictions=list(s0_preds),
        ground_truths=list(gt_masks),
        image_ids=image_ids,
        compute_surface_distances=False,
    )
    s1_res = evaluate_dataset(
        predictions=list(s1_preds),
        ground_truths=list(gt_masks),
        image_ids=image_ids,
        compute_surface_distances=False,
    )
    return s0_res, s1_res, patient_ids


def main() -> None:
    args = parse_args()
    patient_ids: list[str] | None = None

    if args.synthetic_smoke:
        s0_res, s1_res, patient_ids = _run_synthetic_smoke(args.seed)
    elif args.s0_eval_json and args.s1_eval_json:
        s0_path = Path(args.s0_eval_json)
        s1_path = Path(args.s1_eval_json)
        s0_res = _load_eval_result_from_json(s0_path)
        s1_res = _load_eval_result_from_json(s1_path)
        with open(s0_path, encoding="utf-8") as f:
            s0_meta = json.load(f).get("metadata", {})
        with open(s1_path, encoding="utf-8") as f:
            s1_meta = json.load(f).get("metadata", {})
        _validate_eval_metadata(s0_meta, s1_meta, args.threshold)
        if args.patient_ids_json:
            with open(args.patient_ids_json, encoding="utf-8") as f:
                pid_map = json.load(f)
            patient_ids = [str(pid_map[r.image_id]) for r in s0_res.images]
    else:
        raise SystemExit(
            "Provide --synthetic-smoke or both --s0-eval-json and --s1-eval-json."
        )

    report = evaluate_ablation(
        s0_res,
        s1_res,
        patient_ids=patient_ids,
        num_resamples=args.num_resamples,
        seed=args.seed,
        threshold=args.threshold,
    )
    outputs = export_ablation_report(report, args.output_dir)
    print(
        json.dumps(
            {"status": "ok", "outputs": {k: str(v) for k, v in outputs.items()}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
