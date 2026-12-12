"""Medical image segmentation and anatomy identification evaluation metrics.

Strictly follows docs/RibMap-X_experiment_protocol.md v1.0 and configs/segmentation/s0.yaml.
Supports 20 anatomical rib channels: R1-R10 (patient right) and L1-L10 (patient left).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import label as nd_label
from scipy.spatial import cKDTree

DEFAULT_RIB_LABELS: list[str] = [
    "R1",
    "R2",
    "R3",
    "R4",
    "R5",
    "R6",
    "R7",
    "R8",
    "R9",
    "R10",
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
    "L6",
    "L7",
    "L8",
    "L9",
    "L10",
]

NUM_RIBS: int = 20


def binarize_mask(arr: np.ndarray, threshold: float = 0.50) -> np.ndarray:
    """Safely binarize any mask/prediction (bool, integer, probabilities [0, 1], or raw logits).

    Prevents subtle bugs where negative logits or sub-threshold probabilities are cast to True by astype(bool).
    """
    if arr.dtype == bool:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        # Auto-detect logits if values extend beyond [0, 1]
        if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
            arr = 1.0 / (1.0 + np.exp(-arr))
        return arr >= threshold
    return arr > 0


@dataclass
class PerRibMetrics:
    """Evaluation metrics for a single rib channel."""

    rib_label: str
    is_valid_gt: bool
    is_pred_positive: bool
    dice: float | None = None
    iou: float | None = None
    precision: float | None = None
    recall: float | None = None
    hd95: float | None = None
    assd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert dataclass to a JSON-serializable dictionary."""
        d = asdict(self)
        for k in ("hd95", "assd"):
            val = d.get(k)
            if val is not None and math.isnan(val):
                d[k] = None
        return d


@dataclass
class ImageEvaluationResult:
    """Aggregated evaluation metrics for a single chest radiograph."""

    image_id: str
    valid_rib_count: int
    macro_dice: float
    macro_iou: float
    macro_precision: float
    macro_recall: float
    mean_hd95: float | None
    mean_assd: float | None
    undefined_hd95_count: int
    false_positive_ribs_count: int
    per_rib: dict[str, PerRibMetrics] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "image_id": self.image_id,
            "valid_rib_count": self.valid_rib_count,
            "macro_dice": self.macro_dice,
            "macro_iou": self.macro_iou,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "mean_hd95": None
            if self.mean_hd95 is None or math.isnan(self.mean_hd95)
            else self.mean_hd95,
            "mean_assd": None
            if self.mean_assd is None or math.isnan(self.mean_assd)
            else self.mean_assd,
            "undefined_hd95_count": self.undefined_hd95_count,
            "false_positive_ribs_count": self.false_positive_ribs_count,
            "per_rib": {k: v.to_dict() for k, v in self.per_rib.items()},
        }


@dataclass
class DatasetEvaluationResult:
    """Global evaluation metrics summarized across the entire evaluation dataset."""

    num_images: int
    total_valid_ribs: int
    dataset_macro_dice: float
    dataset_macro_iou: float
    dataset_macro_precision: float
    dataset_macro_recall: float
    dataset_mean_hd95: float | None
    dataset_mean_assd: float | None
    total_undefined_hd95_count: int
    per_rib_macro_dice: dict[str, float]
    per_rib_macro_iou: dict[str, float]
    rib_identification_recall: float
    rib_localization_recall: float
    wrong_side_count: int
    wrong_index_count: int
    images: list[ImageEvaluationResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert dataset results to dictionary."""
        return {
            "num_images": self.num_images,
            "total_valid_ribs": self.total_valid_ribs,
            "dataset_macro_dice": self.dataset_macro_dice,
            "dataset_macro_iou": self.dataset_macro_iou,
            "dataset_macro_precision": self.dataset_macro_precision,
            "dataset_macro_recall": self.dataset_macro_recall,
            "dataset_mean_hd95": (
                None
                if self.dataset_mean_hd95 is None or math.isnan(self.dataset_mean_hd95)
                else self.dataset_mean_hd95
            ),
            "dataset_mean_assd": (
                None
                if self.dataset_mean_assd is None or math.isnan(self.dataset_mean_assd)
                else self.dataset_mean_assd
            ),
            "total_undefined_hd95_count": self.total_undefined_hd95_count,
            "per_rib_macro_dice": self.per_rib_macro_dice,
            "per_rib_macro_iou": self.per_rib_macro_iou,
            "rib_identification_recall": self.rib_identification_recall,
            "rib_localization_recall": self.rib_localization_recall,
            "wrong_side_count": self.wrong_side_count,
            "wrong_index_count": self.wrong_index_count,
            "images": [img.to_dict() for img in self.images],
        }


def compute_confusion_matrix(
    pred: np.ndarray, gt: np.ndarray, threshold: float = 0.50
) -> tuple[int, int, int, int]:
    """Calculate true positives, false positives, false negatives, and true negatives."""
    p_bool = binarize_mask(pred, threshold=threshold)
    g_bool = binarize_mask(gt, threshold=0.50)

    tp = int(np.logical_and(p_bool, g_bool).sum())
    fp = int(np.logical_and(p_bool, ~g_bool).sum())
    fn = int(np.logical_and(~p_bool, g_bool).sum())
    tn = int(np.logical_and(~p_bool, ~g_bool).sum())
    return tp, fp, fn, tn


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Calculate Dice Similarity Coefficient (DSC).

    Per protocol:
    - If GT has positive pixels and pred is empty: returns 0.0.
    - If both GT and pred are empty: returns 0.0 (never assign 1.0 to two empty masks).
    - Formula: 2 * TP / (2 * TP + FP + FN).
    """
    tp, fp, fn, _ = compute_confusion_matrix(pred, gt)
    denominator = 2 * tp + fp + fn
    if denominator == 0:
        return 0.0
    return float(2.0 * tp / denominator)


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Calculate Intersection over Union (Jaccard Index).

    Formula: TP / (TP + FP + FN).
    Returns 0.0 if denominator is 0.
    """
    tp, fp, fn, _ = compute_confusion_matrix(pred, gt)
    denominator = tp + fp + fn
    if denominator == 0:
        return 0.0
    return float(tp / denominator)


def compute_precision_recall(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Calculate pixel-level Precision (PPV) and Recall (Sensitivity)."""
    tp, fp, fn, _ = compute_confusion_matrix(pred, gt)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return precision, recall


def extract_mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract boundary pixels of a 2D binary mask using 4-connectivity.

    Returns boolean mask of identical shape where True indicates a boundary pixel.
    """
    m_bool = mask.astype(bool)
    if not m_bool.any():
        return np.zeros_like(m_bool)

    # Pad with False to handle boundaries touching image borders
    padded = np.pad(m_bool, pad_width=1, mode="constant", constant_values=False)
    # 4-connected interior: pixel must be True and all 4 cardinal neighbors must be True
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return m_bool & (~interior)


def compute_hd95_assd(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Compute 95th-percentile Hausdorff Distance (HD95) and Average Symmetric Surface Distance (ASSD).

    Per protocol:
    - Must be evaluated on restored original image dimensions.
    - If either mask is empty, distance is undefined and returns (nan, nan).
    """
    pred_boundary = extract_mask_boundary(pred)
    gt_boundary = extract_mask_boundary(gt)

    pred_pts = np.argwhere(pred_boundary)
    gt_pts = np.argwhere(gt_boundary)

    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return float("nan"), float("nan")

    # Distances from pred boundary points to closest GT boundary point
    tree_gt = cKDTree(gt_pts)
    d_pred_to_gt, _ = tree_gt.query(pred_pts)

    # Distances from GT boundary points to closest pred boundary point
    tree_pred = cKDTree(pred_pts)
    d_gt_to_pred, _ = tree_pred.query(gt_pts)

    # HD95: max of 95th percentile in both directions
    p95_pred = np.percentile(d_pred_to_gt, 95)
    p95_gt = np.percentile(d_gt_to_pred, 95)
    hd95 = float(max(p95_pred, p95_gt))

    # ASSD: weighted average of shortest distances
    total_dist = float(np.sum(d_pred_to_gt) + np.sum(d_gt_to_pred))
    total_pts = len(pred_pts) + len(gt_pts)
    assd = float(total_dist / total_pts)

    return hd95, assd


def restore_mask_to_original(
    mask: np.ndarray,
    original_shape: tuple[int, int],
    target_size: tuple[int, int] = (512, 512),
) -> np.ndarray:
    """Restore a 512x512 padded mask back to original image dimensions (H_orig, W_orig).

    Inverts aspect-ratio preserving resize and zero padding specified in configs/segmentation/s0.yaml.
    """
    orig_h, orig_w = original_shape
    tgt_h, tgt_w = target_size

    scale = min(tgt_h / orig_h, tgt_w / orig_w)
    new_h = max(1, min(tgt_h, round(orig_h * scale)))
    new_w = max(1, min(tgt_w, round(orig_w * scale)))

    pad_top = (tgt_h - new_h) // 2
    pad_left = (tgt_w - new_w) // 2

    # Crop out the unpadded region
    if mask.ndim == 2:
        cropped = mask[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
        # Resize to original shape using nearest neighbor interpolation
        img = Image.fromarray(cropped.astype(np.uint8))
        restored = np.array(
            img.resize((orig_w, orig_h), resample=Image.Resampling.NEAREST)
        )
        return (restored > 0).astype(mask.dtype)
    elif mask.ndim == 3:
        # Multi-channel mask (C, H, W)
        c, _, _ = mask.shape
        restored_channels = np.zeros((c, orig_h, orig_w), dtype=mask.dtype)
        for i in range(c):
            cropped = mask[i, pad_top : pad_top + new_h, pad_left : pad_left + new_w]
            img = Image.fromarray(cropped.astype(np.uint8))
            res = np.array(
                img.resize((orig_w, orig_h), resample=Image.Resampling.NEAREST)
            )
            restored_channels[i] = (res > 0).astype(mask.dtype)
        return restored_channels
    else:
        raise ValueError(f"Expected 2D or 3D mask array, got shape {mask.shape}")


def compute_rib_identification(
    predictions: np.ndarray,
    ground_truths: np.ndarray,
    iou_threshold: float = 0.50,
    labels: Sequence[str] = DEFAULT_RIB_LABELS,
) -> dict[str, Any]:
    """Calculate Rib Identification Recall and localization metrics via 1-to-1 greedy matching.

    Per protocol:
    - 1-to-1 greedy matching between candidate predictions and GT ribs requiring IoU >= 0.50.
    - True positive identification requires exact match of anatomical side (R/L) AND rib index (1-10).
    - Tracks wrong-side confusions and wrong-index confusions separately.
    - No prediction may be reused for multiple GT ribs.
    """
    num_channels = len(labels)
    assert predictions.shape[0] == num_channels, (
        f"Expected {num_channels} channels, got {predictions.shape[0]}"
    )
    assert ground_truths.shape[0] == num_channels, (
        f"Expected {num_channels} channels, got {ground_truths.shape[0]}"
    )

    gt_ribs: list[dict[str, Any]] = []
    for c_idx, label in enumerate(labels):
        gt_mask = binarize_mask(ground_truths[c_idx], threshold=0.50)
        if gt_mask.any():
            side = label[0]  # 'R' or 'L'
            idx = int(label[1:])  # 1 to 10
            gt_ribs.append(
                {
                    "channel_idx": c_idx,
                    "label": label,
                    "side": side,
                    "index": idx,
                    "mask": gt_mask,
                }
            )

    pred_ribs: list[dict[str, Any]] = []
    for c_idx, label in enumerate(labels):
        pred_ch = binarize_mask(predictions[c_idx], threshold=iou_threshold)
        if pred_ch.any():
            labeled_arr, num_feats = nd_label(pred_ch)
            side = label[0]
            idx = int(label[1:])
            for feat_idx in range(1, num_feats + 1):
                comp_mask = labeled_arr == feat_idx
                pred_ribs.append(
                    {
                        "channel_idx": c_idx,
                        "label": label,
                        "side": side,
                        "index": idx,
                        "mask": comp_mask,
                    }
                )

    total_valid_gt = len(gt_ribs)
    if total_valid_gt == 0:
        return {
            "rib_identification_recall": 1.0 if len(pred_ribs) == 0 else 0.0,
            "rib_localization_recall": 1.0 if len(pred_ribs) == 0 else 0.0,
            "total_valid_gt": 0,
            "correct_identifications": 0,
            "localization_matches": 0,
            "wrong_side_count": 0,
            "wrong_index_count": 0,
            "unmatched_gt_count": 0,
            "unmatched_pred_count": len(pred_ribs),
        }

    # Compute pairwise IoU between all pred ribs and gt ribs
    candidates: list[tuple[float, int, int]] = []
    for p_i, p_item in enumerate(pred_ribs):
        for g_j, g_item in enumerate(gt_ribs):
            intersection = np.logical_and(p_item["mask"], g_item["mask"]).sum()
            if intersection > 0:
                union = np.logical_or(p_item["mask"], g_item["mask"]).sum()
                iou = float(intersection / union)
                if iou >= iou_threshold:
                    candidates.append((iou, p_i, g_j))

    # Sort candidates greedily by highest IoU
    candidates.sort(key=lambda x: x[0], reverse=True)

    matched_preds: set[int] = set()
    matched_gts: set[int] = set()

    correct_identifications = 0
    localization_matches = 0
    wrong_side_count = 0
    wrong_index_count = 0

    for iou, p_i, g_j in candidates:
        if p_i in matched_preds or g_j in matched_gts:
            continue

        matched_preds.add(p_i)
        matched_gts.add(g_j)
        localization_matches += 1

        p_info = pred_ribs[p_i]
        g_info = gt_ribs[g_j]

        if p_info["side"] == g_info["side"] and p_info["index"] == g_info["index"]:
            correct_identifications += 1
        elif p_info["side"] != g_info["side"]:
            wrong_side_count += 1
        elif p_info["index"] != g_info["index"]:
            wrong_index_count += 1

    id_recall = float(correct_identifications / total_valid_gt)
    loc_recall = float(localization_matches / total_valid_gt)

    return {
        "rib_identification_recall": id_recall,
        "rib_localization_recall": loc_recall,
        "total_valid_gt": total_valid_gt,
        "correct_identifications": correct_identifications,
        "localization_matches": localization_matches,
        "wrong_side_count": wrong_side_count,
        "wrong_index_count": wrong_index_count,
        "unmatched_gt_count": total_valid_gt - len(matched_gts),
        "unmatched_pred_count": len(pred_ribs) - len(matched_preds),
    }


def evaluate_image(
    pred_masks: np.ndarray,
    gt_masks: np.ndarray,
    image_id: str = "image",
    labels: Sequence[str] = DEFAULT_RIB_LABELS,
    original_shape: tuple[int, int] | None = None,
    compute_surface_distances: bool = True,
) -> ImageEvaluationResult:
    """Evaluate 20-channel segmentation for a single chest radiograph.

    Parameters:
    -----------
    pred_masks: (20, H, W) binary array or logits thresholded at 0.50.
    gt_masks: (20, H, W) binary array of ground truth.
    image_id: Identifier of the image.
    labels: List of rib channel names (R1..L10).
    original_shape: (H_orig, W_orig) if masks must be restored before HD95/ASSD.
    compute_surface_distances: Whether to compute HD95 & ASSD.
    """
    assert pred_masks.shape[0] == len(labels), (
        f"Shape mismatch: {pred_masks.shape[0]} vs {len(labels)}"
    )
    assert gt_masks.shape[0] == len(labels), (
        f"Shape mismatch: {gt_masks.shape[0]} vs {len(labels)}"
    )

    # Ensure inputs are safely binarized masks (handles bool, uint8, probs, and raw logits)
    clean_pred = binarize_mask(pred_masks, threshold=0.50)
    clean_gt = binarize_mask(gt_masks, threshold=0.50)

    # If original shape is provided and different from mask dimensions, restore masks for distance metrics
    eval_pred = clean_pred
    eval_gt = clean_gt
    if original_shape is not None and original_shape != (
        pred_masks.shape[1],
        pred_masks.shape[2],
    ):
        target_size = (pred_masks.shape[1], pred_masks.shape[2])
        restored_pred = restore_mask_to_original(
            clean_pred, original_shape, target_size=target_size
        )
        restored_gt = restore_mask_to_original(
            clean_gt, original_shape, target_size=target_size
        )
    else:
        restored_pred = clean_pred
        restored_gt = clean_gt

    per_rib: dict[str, PerRibMetrics] = {}
    valid_dices: list[float] = []
    valid_ious: list[float] = []
    valid_precisions: list[float] = []
    valid_recalls: list[float] = []
    valid_hd95s: list[float] = []
    valid_assds: list[float] = []

    undefined_hd95_count = 0
    false_positive_ribs = 0

    for i, label in enumerate(labels):
        p_ch = eval_pred[i]
        g_ch = eval_gt[i]

        is_valid_gt = bool(g_ch.any())
        is_pred_positive = bool(p_ch.any())

        if not is_valid_gt:
            # Per protocol: If unannotated or absent, record false positive separately and do not include in Macro Dice
            if is_pred_positive:
                false_positive_ribs += 1
            per_rib[label] = PerRibMetrics(
                rib_label=label,
                is_valid_gt=False,
                is_pred_positive=is_pred_positive,
            )
            continue

        # Valid GT rib: compute overlap metrics
        dice = compute_dice(p_ch, g_ch)
        iou = compute_iou(p_ch, g_ch)
        prec, rec = compute_precision_recall(p_ch, g_ch)

        valid_dices.append(dice)
        valid_ious.append(iou)
        valid_precisions.append(prec)
        valid_recalls.append(rec)

        hd95_val: float | None = None
        assd_val: float | None = None

        if compute_surface_distances:
            if not is_pred_positive:
                # Per protocol: undefined if GT exists but prediction is empty
                undefined_hd95_count += 1
                hd95_val = float("nan")
                assd_val = float("nan")
            else:
                hd95_val, assd_val = compute_hd95_assd(restored_pred[i], restored_gt[i])
                if not math.isnan(hd95_val):
                    valid_hd95s.append(hd95_val)
                if not math.isnan(assd_val):
                    valid_assds.append(assd_val)

        per_rib[label] = PerRibMetrics(
            rib_label=label,
            is_valid_gt=True,
            is_pred_positive=is_pred_positive,
            dice=dice,
            iou=iou,
            precision=prec,
            recall=rec,
            hd95=hd95_val,
            assd=assd_val,
        )

    valid_count = len(valid_dices)
    macro_dice = float(np.mean(valid_dices)) if valid_count > 0 else 0.0
    macro_iou = float(np.mean(valid_ious)) if valid_count > 0 else 0.0
    macro_prec = float(np.mean(valid_precisions)) if valid_count > 0 else 0.0
    macro_rec = float(np.mean(valid_recalls)) if valid_count > 0 else 0.0

    mean_hd95 = float(np.mean(valid_hd95s)) if valid_hd95s else None
    mean_assd = float(np.mean(valid_assds)) if valid_assds else None

    return ImageEvaluationResult(
        image_id=image_id,
        valid_rib_count=valid_count,
        macro_dice=macro_dice,
        macro_iou=macro_iou,
        macro_precision=macro_prec,
        macro_recall=macro_rec,
        mean_hd95=mean_hd95,
        mean_assd=mean_assd,
        undefined_hd95_count=undefined_hd95_count,
        false_positive_ribs_count=false_positive_ribs,
        per_rib=per_rib,
    )


def evaluate_dataset(
    predictions: Sequence[np.ndarray],
    ground_truths: Sequence[np.ndarray],
    image_ids: Sequence[str] | None = None,
    original_shapes: Sequence[tuple[int, int]] | None = None,
    labels: Sequence[str] = DEFAULT_RIB_LABELS,
    compute_surface_distances: bool = True,
    iou_threshold: float = 0.50,
) -> DatasetEvaluationResult:
    """Evaluate segmentation and anatomy identification across an entire dataset.

    Primary endpoint: Dataset Macro Dice (unweighted mean of image macro Dice scores).
    """
    n_images = len(predictions)
    assert len(ground_truths) == n_images, (
        "Predictions and ground truths count mismatch"
    )

    if image_ids is None:
        image_ids = [f"image_{i:04d}" for i in range(n_images)]

    image_results: list[ImageEvaluationResult] = []
    total_valid_ribs = 0
    total_undefined_hd95 = 0

    per_rib_dices: dict[str, list[float]] = {label: [] for label in labels}
    per_rib_ious: dict[str, list[float]] = {label: [] for label in labels}

    all_hd95s: list[float] = []
    all_assds: list[float] = []

    # Aggregated identification matching across all images
    total_gt_all = 0
    correct_id_all = 0
    loc_matches_all = 0
    wrong_side_all = 0
    wrong_index_all = 0

    for idx in range(n_images):
        orig_shape = original_shapes[idx] if original_shapes is not None else None
        res = evaluate_image(
            pred_masks=predictions[idx],
            gt_masks=ground_truths[idx],
            image_id=image_ids[idx],
            labels=labels,
            original_shape=orig_shape,
            compute_surface_distances=compute_surface_distances,
        )
        image_results.append(res)
        total_valid_ribs += res.valid_rib_count
        total_undefined_hd95 += res.undefined_hd95_count

        for label, m in res.per_rib.items():
            if m.is_valid_gt and m.dice is not None and m.iou is not None:
                per_rib_dices[label].append(m.dice)
                per_rib_ious[label].append(m.iou)
                if m.hd95 is not None and not math.isnan(m.hd95):
                    all_hd95s.append(m.hd95)
                if m.assd is not None and not math.isnan(m.assd):
                    all_assds.append(m.assd)

        # Rib identification matching for this image
        id_res = compute_rib_identification(
            predictions[idx],
            ground_truths[idx],
            iou_threshold=iou_threshold,
            labels=labels,
        )
        total_gt_all += id_res["total_valid_gt"]
        correct_id_all += id_res["correct_identifications"]
        loc_matches_all += id_res["localization_matches"]
        wrong_side_all += id_res["wrong_side_count"]
        wrong_index_all += id_res["wrong_index_count"]

    # Compute unweighted dataset macro scores (average of image macros)
    dataset_macro_dice = (
        float(np.mean([img.macro_dice for img in image_results]))
        if image_results
        else 0.0
    )
    dataset_macro_iou = (
        float(np.mean([img.macro_iou for img in image_results]))
        if image_results
        else 0.0
    )
    dataset_macro_prec = (
        float(np.mean([img.macro_precision for img in image_results]))
        if image_results
        else 0.0
    )
    dataset_macro_rec = (
        float(np.mean([img.macro_recall for img in image_results]))
        if image_results
        else 0.0
    )

    dataset_mean_hd95 = float(np.mean(all_hd95s)) if all_hd95s else None
    dataset_mean_assd = float(np.mean(all_assds)) if all_assds else None

    # Per-rib averages across images where the rib was present
    summary_per_rib_dice = {
        label: float(np.mean(vals)) if vals else 0.0
        for label, vals in per_rib_dices.items()
    }
    summary_per_rib_iou = {
        label: float(np.mean(vals)) if vals else 0.0
        for label, vals in per_rib_ious.items()
    }

    id_recall = float(correct_id_all / total_gt_all) if total_gt_all > 0 else 0.0
    loc_recall = float(loc_matches_all / total_gt_all) if total_gt_all > 0 else 0.0

    return DatasetEvaluationResult(
        num_images=n_images,
        total_valid_ribs=total_valid_ribs,
        dataset_macro_dice=dataset_macro_dice,
        dataset_macro_iou=dataset_macro_iou,
        dataset_macro_precision=dataset_macro_prec,
        dataset_macro_recall=dataset_macro_rec,
        dataset_mean_hd95=dataset_mean_hd95,
        dataset_mean_assd=dataset_mean_assd,
        total_undefined_hd95_count=total_undefined_hd95,
        per_rib_macro_dice=summary_per_rib_dice,
        per_rib_macro_iou=summary_per_rib_iou,
        rib_identification_recall=id_recall,
        rib_localization_recall=loc_recall,
        wrong_side_count=wrong_side_all,
        wrong_index_count=wrong_index_all,
        images=image_results,
    )


def compute_batch_macro_dice(
    preds: np.ndarray | Any,
    targets: np.ndarray | Any,
    threshold: float = 0.50,
) -> float:
    """Fast batch macro Dice calculation suitable for validation loops in Trainer (Task 2).

    Supports NumPy arrays or PyTorch tensors of shape (B, 20, H, W) or (20, H, W).
    Applies sigmoid activation if inputs are logits, and applies thresholding at 0.50.
    """
    if hasattr(preds, "detach"):
        preds = preds.detach().cpu().numpy()
    if hasattr(targets, "detach"):
        targets = targets.detach().cpu().numpy()

    p_arr = np.asarray(preds)
    t_arr = np.asarray(targets)

    if p_arr.ndim == 3:
        p_arr = p_arr[np.newaxis, ...]
        t_arr = t_arr[np.newaxis, ...]

    if np.issubdtype(p_arr.dtype, np.floating):
        if float(p_arr.min()) < 0.0 or float(p_arr.max()) > 1.0:
            p_arr = 1.0 / (1.0 + np.exp(-p_arr))
        p_bool = p_arr >= threshold
    else:
        p_bool = p_arr.astype(bool)

    t_bool = t_arr.astype(bool)

    batch_size, num_channels, _, _ = p_bool.shape
    sample_macro_dices: list[float] = []

    for b in range(batch_size):
        valid_dices: list[float] = []
        for c in range(num_channels):
            gt_c = t_bool[b, c]
            if not gt_c.any():
                continue
            pred_c = p_bool[b, c]
            tp = int(np.logical_and(pred_c, gt_c).sum())
            fp = int(np.logical_and(pred_c, ~gt_c).sum())
            fn = int(np.logical_and(~pred_c, gt_c).sum())
            denom = 2 * tp + fp + fn
            dice = (2.0 * tp / denom) if denom > 0 else 0.0
            valid_dices.append(dice)

        if valid_dices:
            sample_macro_dices.append(float(np.mean(valid_dices)))
        else:
            sample_macro_dices.append(0.0)

    return float(np.mean(sample_macro_dices)) if sample_macro_dices else 0.0


class ValidationDiceAccumulator:
    """Protocol metric accumulator for Trainer validation loops.

    Computes image-wise macro Dice across verified ground-truth ribs.
    Follows docs/RibMap-X_experiment_protocol.md v1.0.
    """

    def __init__(self) -> None:
        self.image_scores: list[float] = []

    def update(self, logits: Any, batch: Mapping[str, Any]) -> None:
        """Accumulate validation batch predictions and ground-truth targets."""
        if hasattr(logits, "detach"):
            preds = (logits.detach().cpu() >= 0).numpy()
        else:
            preds = binarize_mask(logits, threshold=0.50)

        targets = batch["masks"]
        if hasattr(targets, "detach"):
            targets = targets.detach().cpu().numpy()
        targets_bool = targets > 0

        valid = batch.get("valid_channels")
        if valid is not None:
            if hasattr(valid, "detach"):
                valid = valid.detach().cpu().numpy()
            valid_bool = np.asarray(valid, dtype=bool)
        else:
            valid_bool = np.ones((preds.shape[0], preds.shape[1]), dtype=bool)

        batch_size = preds.shape[0]
        for b in range(batch_size):
            scores: list[float] = []
            verified_channels = np.where(valid_bool[b])[0]
            for c in verified_channels:
                truth = targets_bool[b, c]
                if not truth.any():
                    continue
                pred_c = preds[b, c]
                tp = int(np.logical_and(pred_c, truth).sum())
                denom = int(pred_c.sum() + truth.sum())
                score = (2.0 * tp / denom) if denom > 0 else 0.0
                scores.append(score)
            if scores:
                self.image_scores.append(float(np.mean(scores)))

    def compute(self) -> dict[str, float]:
        """Compute the final validation image-macro Dice across the epoch."""
        if not self.image_scores:
            return {"macro_dice": 0.0}
        return {"macro_dice": float(np.mean(self.image_scores))}


def export_results_to_csv(
    result: DatasetEvaluationResult,
    output_dir: str | Any,
) -> tuple[Any, Any]:
    """Export per-rib summary and per-image results to standard CSV files."""
    import csv
    from pathlib import Path

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_rib_csv = out_dir / "per_rib_summary.csv"
    per_image_csv = out_dir / "per_image_summary.csv"

    with open(per_rib_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Rib_Label", "Macro_Dice", "Macro_IoU"])
        for rib, d_val in result.per_rib_macro_dice.items():
            iou_val = result.per_rib_macro_iou.get(rib, 0.0)
            writer.writerow([rib, f"{d_val:.4f}", f"{iou_val:.4f}"])

    with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Image_ID",
                "Valid_Rib_Count",
                "Macro_Dice",
                "Macro_IoU",
                "Precision",
                "Recall",
                "Mean_HD95",
                "Mean_ASSD",
                "Undefined_HD95_Count",
                "FP_Ribs_Count",
            ]
        )
        for img in result.images:
            hd95_str = f"{img.mean_hd95:.2f}" if img.mean_hd95 is not None else "N/A"
            assd_str = f"{img.mean_assd:.2f}" if img.mean_assd is not None else "N/A"
            writer.writerow(
                [
                    img.image_id,
                    img.valid_rib_count,
                    f"{img.macro_dice:.4f}",
                    f"{img.macro_iou:.4f}",
                    f"{img.macro_precision:.4f}",
                    f"{img.macro_recall:.4f}",
                    hd95_str,
                    assd_str,
                    img.undefined_hd95_count,
                    img.false_positive_ribs_count,
                ]
            )

    return per_rib_csv, per_image_csv
