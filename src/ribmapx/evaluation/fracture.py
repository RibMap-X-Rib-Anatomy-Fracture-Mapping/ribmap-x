"""Lesion-level metrics for one foreground class, in native film coordinates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor
from torchvision.ops import box_iou

from ribmapx.detection.model import ignored_candidates

IOU = np.arange(50, 100, 5) / 100


def _matches(ious: np.ndarray, ambiguous: np.ndarray) -> np.ndarray:
    """Each row is one detection, already in descending score order.

    Nonnegative values index matched GT, -1 is a false positive, -2 ignored.
    A duplicate of a positive remains an FP even if an ignore region overlaps.
    """
    result = np.full((len(ious), len(IOU)), -1, dtype=np.int32)
    result[ambiguous] = -2
    if not ious.size:
        return result
    for j, threshold in enumerate(IOU):
        used = np.zeros(ious.shape[1], dtype=bool)
        for i in np.flatnonzero(ious.max(axis=1) >= threshold):
            available = np.where(used, -1, ious[i])
            target = int(available.argmax())
            if available[target] >= threshold:
                result[i, j] = target
                used[target] = True
            else:
                result[i, j] = -1
    return result


def _average_precision(matches: np.ndarray, n_gt: int) -> float:
    tp = np.cumsum(matches[matches != -2] >= 0)
    recall = tp / n_gt
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.append(envelope, 0)[indices].mean())


def _froc(
    scores: np.ndarray,
    matches: np.ndarray,
    n_gt: int,
    n_images: int,
    budgets: list[float],
) -> tuple[dict, list[dict]]:
    # Restrict to attainable thresholds. Never split equal scores or interpolate
    # through an unattainable budget. Keep sensitivity changes and the endpoint.
    keep = matches != -2
    scores, matches = scores[keep], matches[keep]
    ends = np.flatnonzero(np.diff(scores, append=-1) != 0)
    tp = np.r_[0, np.cumsum(matches >= 0)[ends]]
    fp = np.r_[0, np.cumsum(matches == -1)[ends]]
    rates = fp / n_images
    sensitivity = tp / n_gt
    values = {
        str(b): float(sensitivity[np.searchsorted(rates, b, side="right") - 1])
        for b in budgets
    }
    indices = np.unique(np.r_[0, np.flatnonzero(np.diff(tp)) + 1, len(tp) - 1])
    curve = [
        {
            "threshold": None if i == 0 else float(scores[ends[i - 1]]),
            "fp_per_image": float(rates[i]),
            "sensitivity": float(sensitivity[i]),
        }
        for i in indices
    ]
    return values, curve


def evaluate_detections(
    predictions: Sequence[dict[str, Tensor]],
    targets: Sequence[dict[str, Tensor]],
    evaluation: dict,
) -> dict:
    """Evaluate *all* validation films once, including negatives and empty predictions.

    Each target carries boxes, ignore_boxes (native xyxy) and size_px (sqrt
    letterboxed box area). Every prediction carries post-NMS boxes and scores.
    """
    if not predictions or len(predictions) != len(targets):
        raise ValueError("Expected paired predictions and references")
    rows, scores, sizes = [], [], []
    n_gt = n_negative = n_ignore = 0
    for pred, target in zip(predictions, targets, strict=True):
        boxes, gt = pred["boxes"], target["boxes"]
        ignored = target["ignore_boxes"]
        s, scale = pred["scores"], target["size_px"]
        for b in (boxes, gt, ignored):
            if (
                b.ndim != 2
                or b.shape[1] != 4
                or not torch.isfinite(b).all()
                or (b < 0).any()
                or (b[:, 2:] <= b[:, :2]).any()
            ):
                raise ValueError("Invalid xyxy boxes")
        if (
            s.shape != (len(boxes),)
            or scale.shape != (len(gt),)
            or not torch.isfinite(s).all()
            or ((s < 0) | (s > 1)).any()
            or not torch.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Invalid scores or sizes")
        order = torch.argsort(s, descending=True, stable=True)
        scores.append(s[order].numpy())
        overlap = box_iou(boxes[order], gt).numpy()
        matches = _matches(overlap, ignored_candidates(boxes[order], ignored).numpy())
        matches[matches >= 0] += n_gt
        rows.append(matches)
        sizes.append(scale.numpy())
        n_gt += len(gt)
        n_negative += int(len(gt) == 0)
        n_ignore += len(ignored)
    if not n_gt:
        raise ValueError("Validation AP and FROC require positive reference boxes")
    rank = np.argsort(-np.concatenate(scores), kind="stable")
    scores = np.concatenate(scores)[rank]
    matches = np.concatenate(rows)[rank]
    ap = [_average_precision(col, n_gt) for col in matches.T]
    if evaluation["match_iou"] != 0.5:
        raise ValueError("Expected IoU 0.50 for lesion matching")
    primary = matches[:, 0]
    n_images = len(predictions)
    values, curve = _froc(
        scores, primary, n_gt, n_images, evaluation["froc_fp_per_image"]
    )
    operating = primary[scores >= evaluation["operating_score"]]
    found = operating[operating >= 0]
    tp, fp = len(found), int((operating == -1).sum())
    edges = evaluation["size_edges_px"]
    bins = np.digitize(np.concatenate(sizes), edges)
    by_size = []
    for i in range(len(edges) + 1):
        total, hit = int((bins == i).sum()), int((bins[found] == i).sum())
        by_size.append(
            {
                "min_px": ([0] + edges)[i],
                "max_exclusive_px": (edges + [None])[i],
                "gt": total,
                "tp": hit,
                "recall": hit / total if total else None,
            }
        )
    return {
        "images": n_images,
        "negative_images": n_negative,
        "gt": n_gt,
        "ignore_regions": n_ignore,
        "ignored_predictions": int((operating == -2).sum()),
        "ap50": ap[0],
        "ap75": ap[5],
        "map_50_95": float(np.mean(ap)),
        "score_threshold": evaluation["operating_score"],
        "match_iou": evaluation["match_iou"],
        "tp": tp,
        "fp": fp,
        "fn": n_gt - tp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / n_gt,
        "fp_per_image": fp / n_images,
        "recall_by_size": by_size,
        "froc": values,
        "froc_mean": float(np.mean(list(values.values()))),
        "froc_curve": curve,
    }
