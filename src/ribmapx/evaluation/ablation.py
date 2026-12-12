"""Paired S0 vs S1 holdout ablation evaluation for RibMap-X.

Implements:
- Strict parity checks between S0 and S1 evaluation results (image IDs, threshold=0.50)
- Paired bootstrap resampling (2,000 resamples, patient-level when patient IDs are
  available, otherwise image-level) for 95% confidence intervals of delta metrics
- Failure-case and top-delta identification
- Single-seed provenance & statistical caveat reporting (Protocol v1.1, seed=42)
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ribmapx.evaluation.metrics import DatasetEvaluationResult

SINGLE_SEED_CAVEAT = (
    "Single seed (42) only per Protocol v1.1; mean +/- SD across seeds is not "
    "computed and no claim of multi-seed training stability is made."
)


@dataclass(frozen=True)
class BootstrapResult:
    """Result of a paired bootstrap test for delta = S1 - S0."""

    metric: str
    observed_delta: float
    ci_low: float
    ci_high: float
    num_resamples: int
    level: str  # "patient" or "image"
    num_units: int
    seed: int
    p_value_two_sided: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_bootstrap_delta(
    scores_s0: np.ndarray | list[float],
    scores_s1: np.ndarray | list[float],
    group_ids: list[str] | None = None,
    *,
    metric_name: str = "macro_dice",
    num_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Compute paired bootstrap 95% CI for delta = mean(S1) - mean(S0).

    If ``group_ids`` (e.g., patient IDs) is provided, resampling is performed at
    the cluster/patient level with replacement, preserving all images belonging
    to each sampled patient. Otherwise, resampling is performed at the image level.
    """
    s0 = np.asarray(scores_s0, dtype=np.float64)
    s1 = np.asarray(scores_s1, dtype=np.float64)

    if s0.ndim != 1 or s1.ndim != 1 or len(s0) != len(s1):
        raise ValueError(
            f"scores_s0 and scores_s1 must be 1D arrays of equal length, got {s0.shape} and {s1.shape}"
        )
    if len(s0) == 0:
        raise ValueError("Cannot run paired bootstrap on empty score arrays.")
    if num_resamples < 1:
        raise ValueError(f"num_resamples must be >= 1, got {num_resamples}")

    valid_mask = np.isfinite(s0) & np.isfinite(s1)
    s0 = s0[valid_mask]
    s1 = s1[valid_mask]
    if len(s0) == 0:
        raise ValueError("No finite paired scores available for bootstrap.")

    diffs = s1 - s0
    observed_delta = float(np.mean(diffs))
    rng = np.random.default_rng(seed)

    if group_ids is not None:
        if len(group_ids) != len(valid_mask):
            raise ValueError("group_ids length must match scores length.")
        filtered_groups = [g for g, keep in zip(group_ids, valid_mask) if keep]
        unique_groups: list[str] = []
        group_to_indices: dict[str, list[int]] = {}
        for idx, gid in enumerate(filtered_groups):
            if gid not in group_to_indices:
                unique_groups.append(gid)
                group_to_indices[gid] = []
            group_to_indices[gid].append(idx)

        cluster_arrays = [
            np.asarray(group_to_indices[g], dtype=np.int64) for g in unique_groups
        ]
        n_units = len(cluster_arrays)
        level = "patient"
        boot_deltas = np.empty(num_resamples, dtype=np.float64)
        for b in range(num_resamples):
            sampled_clusters = rng.integers(0, n_units, size=n_units)
            sampled_idx = np.concatenate([cluster_arrays[c] for c in sampled_clusters])
            boot_deltas[b] = float(np.mean(diffs[sampled_idx]))
    else:
        n_units = len(diffs)
        level = "image"
        boot_deltas = np.empty(num_resamples, dtype=np.float64)
        for b in range(num_resamples):
            sampled_idx = rng.integers(0, n_units, size=n_units)
            boot_deltas[b] = float(np.mean(diffs[sampled_idx]))

    ci_low = float(np.percentile(boot_deltas, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_deltas, 100.0 * (1.0 - alpha / 2.0)))

    # Two-sided bootstrap p-value around 0
    p_le_zero = float(np.mean(boot_deltas <= 0.0))
    p_ge_zero = float(np.mean(boot_deltas >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))

    return BootstrapResult(
        metric=metric_name,
        observed_delta=observed_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        num_resamples=num_resamples,
        level=level,
        num_units=n_units,
        seed=seed,
        p_value_two_sided=p_two_sided,
    )


def _extract_paired_records(
    s0_result: DatasetEvaluationResult,
    s1_result: DatasetEvaluationResult,
) -> list[dict[str, Any]]:
    """Verify strict parity between S0 and S1 results and return paired per-image records."""
    if len(s0_result.images) != len(s1_result.images):
        raise ValueError(
            f"Image count mismatch: S0 has {len(s0_result.images)}, S1 has {len(s1_result.images)}"
        )

    s0_ids = [r.image_id for r in s0_result.images]
    s1_ids = [r.image_id for r in s1_result.images]
    if s0_ids != s1_ids:
        raise ValueError(
            "Image IDs or ordering mismatch between S0 and S1 evaluation results."
        )

    records: list[dict[str, Any]] = []
    for r0, r1 in zip(s0_result.images, s1_result.images):
        records.append(
            {
                "image_id": r0.image_id,
                "s0_macro_dice": float(r0.macro_dice),
                "s1_macro_dice": float(r1.macro_dice),
                "delta_macro_dice": float(r1.macro_dice - r0.macro_dice),
                "s0_macro_iou": float(r0.macro_iou),
                "s1_macro_iou": float(r1.macro_iou),
                "delta_macro_iou": float(r1.macro_iou - r0.macro_iou),
                "s0_macro_precision": float(r0.macro_precision),
                "s1_macro_precision": float(r1.macro_precision),
                "s0_macro_recall": float(r0.macro_recall),
                "s1_macro_recall": float(r1.macro_recall),
                "valid_rib_count": int(r0.valid_rib_count),
            }
        )
    return records


def identify_failure_cases(
    paired_records: list[dict[str, Any]],
    *,
    top_k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Identify worst S1 cases, largest regressions, and largest improvements."""
    worst_s1 = sorted(paired_records, key=lambda x: x["s1_macro_dice"])[:top_k]
    largest_regressions = sorted(paired_records, key=lambda x: x["delta_macro_dice"])[
        :top_k
    ]
    largest_improvements = sorted(
        paired_records, key=lambda x: x["delta_macro_dice"], reverse=True
    )[:top_k]
    return {
        "worst_s1_cases": worst_s1,
        "largest_regressions": largest_regressions,
        "largest_improvements": largest_improvements,
    }


def evaluate_ablation(
    s0_result: DatasetEvaluationResult,
    s1_result: DatasetEvaluationResult,
    *,
    patient_ids: list[str] | None = None,
    num_resamples: int = 2000,
    seed: int = 42,
    threshold: float = 0.50,
    gpu_cost: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full paired S0 vs S1 ablation analysis and return structured report."""
    if not np.isclose(threshold, 0.50):
        raise ValueError(f"Protocol v1.1 requires threshold=0.50, got {threshold}")

    paired_records = _extract_paired_records(s0_result, s1_result)
    s0_dice = [r["s0_macro_dice"] for r in paired_records]
    s1_dice = [r["s1_macro_dice"] for r in paired_records]
    s0_iou = [r["s0_macro_iou"] for r in paired_records]
    s1_iou = [r["s1_macro_iou"] for r in paired_records]

    boot_dice = paired_bootstrap_delta(
        s0_dice,
        s1_dice,
        group_ids=patient_ids,
        metric_name="macro_dice",
        num_resamples=num_resamples,
        seed=seed,
    )
    boot_iou = paired_bootstrap_delta(
        s0_iou,
        s1_iou,
        group_ids=patient_ids,
        metric_name="macro_iou",
        num_resamples=num_resamples,
        seed=seed,
    )

    failure_cases = identify_failure_cases(paired_records, top_k=5)

    summary = {
        "protocol_version": "1.1",
        "seed": seed,
        "threshold": threshold,
        "num_images": len(paired_records),
        "single_seed_caveat": SINGLE_SEED_CAVEAT,
        "s0_macro": {
            "macro_dice": float(s0_result.dataset_macro_dice),
            "macro_iou": float(s0_result.dataset_macro_iou),
            "macro_precision": float(s0_result.dataset_macro_precision),
            "macro_recall": float(s0_result.dataset_macro_recall),
            "macro_hd95": float(s0_result.dataset_mean_hd95)
            if s0_result.dataset_mean_hd95 is not None
            else float("nan"),
            "macro_assd": float(s0_result.dataset_mean_assd)
            if s0_result.dataset_mean_assd is not None
            else float("nan"),
            "rib_id_recall": float(s0_result.rib_identification_recall),
        },
        "s1_macro": {
            "macro_dice": float(s1_result.dataset_macro_dice),
            "macro_iou": float(s1_result.dataset_macro_iou),
            "macro_precision": float(s1_result.dataset_macro_precision),
            "macro_recall": float(s1_result.dataset_macro_recall),
            "macro_hd95": float(s1_result.dataset_mean_hd95)
            if s1_result.dataset_mean_hd95 is not None
            else float("nan"),
            "macro_assd": float(s1_result.dataset_mean_assd)
            if s1_result.dataset_mean_assd is not None
            else float("nan"),
            "rib_id_recall": float(s1_result.rib_identification_recall),
        },
        "delta_macro": {
            "delta_macro_dice": float(
                s1_result.dataset_macro_dice - s0_result.dataset_macro_dice
            ),
            "delta_macro_iou": float(
                s1_result.dataset_macro_iou - s0_result.dataset_macro_iou
            ),
            "delta_macro_precision": float(
                s1_result.dataset_macro_precision - s0_result.dataset_macro_precision
            ),
            "delta_macro_recall": float(
                s1_result.dataset_macro_recall - s0_result.dataset_macro_recall
            ),
            "delta_macro_hd95": (
                float(s1_result.dataset_mean_hd95 - s0_result.dataset_mean_hd95)
                if s1_result.dataset_mean_hd95 is not None
                and s0_result.dataset_mean_hd95 is not None
                else float("nan")
            ),
            "delta_macro_assd": (
                float(s1_result.dataset_mean_assd - s0_result.dataset_mean_assd)
                if s1_result.dataset_mean_assd is not None
                and s0_result.dataset_mean_assd is not None
                else float("nan")
            ),
            "delta_rib_id_recall": float(
                s1_result.rib_identification_recall
                - s0_result.rib_identification_recall
            ),
        },
        "bootstrap": {
            "macro_dice": boot_dice.to_dict(),
            "macro_iou": boot_iou.to_dict(),
        },
        "failure_cases": failure_cases,
        "gpu_cost": gpu_cost or {},
        "paired_per_image": paired_records,
    }
    return summary


def export_ablation_report(
    report: dict[str, Any], output_dir: Path | str
) -> dict[str, Path]:
    """Export ablation JSON, paired per-image CSV, and Markdown summary."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "ablation_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    csv_path = out / "paired_per_image.csv"
    rows = report.get("paired_per_image", [])
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    md_path = out / "ablation_summary.md"
    boot_dice = report["bootstrap"]["macro_dice"]
    s0_m = report["s0_macro"]
    s1_m = report["s1_macro"]
    d_m = report["delta_macro"]
    lines = [
        "# RibMap-X S0 vs S1 Holdout Ablation Summary",
        "",
        f"- **Protocol:** v{report['protocol_version']} | **Seed:** {report['seed']} | **Threshold:** {report['threshold']:.2f}",
        f"- **Evaluated Images:** {report['num_images']}",
        f"- **Bootstrap:** {boot_dice['num_resamples']} resamples ({boot_dice['level']}-level, {boot_dice['num_units']} units)",
        "",
        f"> **Caveat:** {report['single_seed_caveat']}",
        "",
        "## Macro Metrics",
        "",
        "| Metric | SEG-S0 | SEG-S1 | Delta (S1 - S0) |",
        "|---|---|---|---|",
        f"| Macro Dice | {s0_m['macro_dice']:.4f} | {s1_m['macro_dice']:.4f} | {d_m['delta_macro_dice']:+.4f} |",
        f"| Macro IoU | {s0_m['macro_iou']:.4f} | {s1_m['macro_iou']:.4f} | {d_m['delta_macro_iou']:+.4f} |",
        f"| Precision | {s0_m['macro_precision']:.4f} | {s1_m['macro_precision']:.4f} | {d_m['delta_macro_precision']:+.4f} |",
        f"| Recall | {s0_m['macro_recall']:.4f} | {s1_m['macro_recall']:.4f} | {d_m['delta_macro_recall']:+.4f} |",
        f"| HD95 | {s0_m['macro_hd95']:.4f} | {s1_m['macro_hd95']:.4f} | {d_m['delta_macro_hd95']:+.4f} |",
        f"| ASSD | {s0_m['macro_assd']:.4f} | {s1_m['macro_assd']:.4f} | {d_m['delta_macro_assd']:+.4f} |",
        f"| Rib ID Recall | {s0_m['rib_id_recall']:.4f} | {s1_m['rib_id_recall']:.4f} | {d_m['delta_rib_id_recall']:+.4f} |",
        "",
        "## Paired Bootstrap 95% CI",
        "",
        (
            f"- **Delta Macro Dice:** `{boot_dice['observed_delta']:+.4f}` "
            f"(95% CI: `[{boot_dice['ci_low']:+.4f}, {boot_dice['ci_high']:+.4f}]`, "
            f"p={boot_dice['p_value_two_sided']:.4f})"
        ),
        "",
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return {"json": json_path, "csv": csv_path, "markdown": md_path}
