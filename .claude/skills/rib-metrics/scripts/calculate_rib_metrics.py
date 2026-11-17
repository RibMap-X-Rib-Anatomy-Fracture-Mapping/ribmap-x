"""Medical Image Segmentation Evaluation Suite for RibMap-X.

Calculates Macro Dice, IoU, 95% Hausdorff Distance (HD95), and
Average Symmetric Surface Distance (ASSD) across 20 independent rib channels.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

RIB_NAMES = [
    "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10",
    "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10",
]


def extract_surface_points(binary_mask: np.ndarray) -> np.ndarray:
    """Extracts 1-pixel wide boundary contour of a 2D binary mask."""
    # A pixel is on boundary if it is 1 and has at least one 0 in 4-neighborhood
    pad = np.pad(binary_mask, 1, mode="constant", constant_values=0)
    boundary = (
        binary_mask
        & (
            (pad[:-2, 1:-1] == 0)
            | (pad[2:, 1:-1] == 0)
            | (pad[1:-1, :-2] == 0)
            | (pad[1:-1, 2:] == 0)
        )
    )
    return boundary


def compute_surface_distances(
    pred_mask: np.ndarray,
    target_mask: np.ndarray,
    spacing: Tuple[float, float] = (1.0, 1.0),
) -> Tuple[Optional[float], Optional[float]]:
    """Calculates HD95 and ASSD between two 2D binary masks.

    Returns:
        (hd95, assd) in millimeters. If both empty: (0.0, 0.0). If one empty: (None, None) or penalty.
    """
    pred_empty = not np.any(pred_mask)
    target_empty = not np.any(target_mask)

    if pred_empty and target_empty:
        return 0.0, 0.0
    if pred_empty or target_empty:
        # One is empty, infinite boundary distance
        return None, None

    # Compute Euclidean distance transforms from target and prediction
    # edt gives distance to nearest 0, so invert mask to find distance to surface
    dt_target = distance_transform_edt(~target_mask, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_mask, sampling=spacing)

    # Extract boundary points
    surf_pred = extract_surface_points(pred_mask)
    surf_target = extract_surface_points(target_mask)

    # Distances from pred surface to target
    d_pred_to_target = dt_target[surf_pred]
    # Distances from target surface to pred
    d_target_to_pred = dt_pred[surf_target]

    if len(d_pred_to_target) == 0 or len(d_target_to_pred) == 0:
        return None, None

    # HD95
    p95_pred = np.percentile(d_pred_to_target, 95)
    p95_target = np.percentile(d_target_to_pred, 95)
    hd95 = float(max(p95_pred, p95_target))

    # ASSD
    assd = float(
        (np.sum(d_pred_to_target) + np.sum(d_target_to_pred))
        / (len(d_pred_to_target) + len(d_target_to_pred))
    )
    return hd95, assd


def compute_overlap_metrics(
    pred_mask: np.ndarray,
    target_mask: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[float, float]:
    """Computes Dice and IoU for binary masks."""
    intersection = np.sum(pred_mask & target_mask)
    total = np.sum(pred_mask) + np.sum(target_mask)

    if total == 0:
        return 1.0, 1.0

    dice = float((2.0 * intersection + eps) / (total + eps))
    union = np.sum(pred_mask | target_mask)
    iou = float((intersection + eps) / (union + eps))
    return dice, iou


def evaluate_rib_predictions(
    preds_logits_or_probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    spacing: Tuple[float, float] = (1.0, 1.0),
    valid_channel_mask: Optional[List[bool]] = None,
) -> Dict[str, float]:
    """Evaluates 20-channel predictions against ground truth targets.

    Args:
        preds_logits_or_probs: (20, H, W) tensor (logits or probabilities in [0, 1]).
        targets: (20, H, W) binary ground truth tensor.
        threshold: Binarization threshold.
        spacing: (dy, dx) pixel spacing in mm.
        valid_channel_mask: Optional list of 20 booleans indicating which ribs are annotated.

    Returns:
        Dict containing macro_dice, macro_iou, macro_hd95, macro_assd, and per-rib metrics.
    """
    if preds_logits_or_probs.ndim == 3:
        probs = preds_logits_or_probs
        if probs.min() < 0.0 or probs.max() > 1.0:
            probs = torch.sigmoid(probs)
    else:
        raise ValueError("Expected shape (20, H, W)")

    preds_bin = (probs >= threshold).cpu().numpy().astype(bool)
    targets_np = targets.cpu().numpy().astype(bool)

    dice_scores = []
    iou_scores = []
    hd95_scores = []
    assd_scores = []
    per_rib_results = {}

    for i, rib_name in enumerate(RIB_NAMES):
        if valid_channel_mask is not None and not valid_channel_mask[i]:
            continue

        p_mask = preds_bin[i]
        t_mask = targets_np[i]

        d, iou = compute_overlap_metrics(p_mask, t_mask)
        hd95, assd = compute_surface_distances(p_mask, t_mask, spacing=spacing)

        dice_scores.append(d)
        iou_scores.append(iou)
        if hd95 is not None:
            hd95_scores.append(hd95)
        if assd is not None:
            assd_scores.append(assd)

        per_rib_results[f"{rib_name}_dice"] = d
        per_rib_results[f"{rib_name}_iou"] = iou
        if hd95 is not None:
            per_rib_results[f"{rib_name}_hd95"] = hd95
        if assd is not None:
            per_rib_results[f"{rib_name}_assd"] = assd

    summary = {
        "macro_dice": float(np.mean(dice_scores)) if dice_scores else 0.0,
        "macro_iou": float(np.mean(iou_scores)) if iou_scores else 0.0,
        "macro_hd95": float(np.mean(hd95_scores)) if hd95_scores else float("nan"),
        "macro_assd": float(np.mean(assd_scores)) if assd_scores else float("nan"),
    }
    summary.update(per_rib_results)
    return summary
