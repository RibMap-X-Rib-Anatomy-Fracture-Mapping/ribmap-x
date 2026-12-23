"""Geometric fracture-to-rib anatomical association in native image coordinates.

Operates on independent 20-channel sigmoid rib masks ordered ``R1..R10, L1..L10``
in the **original radiograph frame ``H x W``**. Anatomical overlap between ribs
is preserved; softmax and argmax across channels are never used.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from torchvision.ops import box_iou

from ribmapx.detection.model import ignored_candidates
from ribmapx.segmentation.model import RIB_LABELS
from ribmapx.uncertainty.abstention import (
    ASSIGNED_STATUS,
    UNDETERMINED_STATUS,
    AbstentionConfig,
    decide_abstention,
    is_box_within_image,
    summarize_abstentions,
)

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class MatcherConfig:
    """Weights and geometric parameters for scoring candidate ribs."""

    mask_threshold: float = 0.50
    weight_overlap: float = 0.50
    weight_distance: float = 0.30
    weight_seg_confidence: float = 0.15
    weight_det_confidence: float = 0.05
    distance_scale_diag_fraction: float = 0.05
    max_candidate_distance_diag_fraction: float = 0.12
    top_k: int = 5

    def __post_init__(self) -> None:
        if not math.isfinite(self.mask_threshold) or not (
            0.0 < self.mask_threshold < 1.0
        ):
            raise ValueError(
                f"mask_threshold must be finite and in (0, 1), got {self.mask_threshold!r}"
            )
        weights = (
            self.weight_overlap,
            self.weight_distance,
            self.weight_seg_confidence,
            self.weight_det_confidence,
        )
        if any(not math.isfinite(w) or w < 0.0 for w in weights):
            raise ValueError(f"All scoring weights must be finite and >= 0: {weights}")
        if sum(weights) <= 0.0:
            raise ValueError("At least one scoring weight must be strictly positive")
        if (
            not math.isfinite(self.distance_scale_diag_fraction)
            or self.distance_scale_diag_fraction <= 0.0
        ):
            raise ValueError("distance_scale_diag_fraction must be finite and > 0")
        if (
            not math.isfinite(self.max_candidate_distance_diag_fraction)
            or self.max_candidate_distance_diag_fraction < 0.0
        ):
            raise ValueError(
                "max_candidate_distance_diag_fraction must be finite and >= 0"
            )
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")

    @property
    def total_weight(self) -> float:
        return (
            self.weight_overlap
            + self.weight_distance
            + self.weight_seg_confidence
            + self.weight_det_confidence
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> MatcherConfig:
        """Build a MatcherConfig from a YAML/JSON mapping."""
        return cls(
            mask_threshold=float(data.get("mask_threshold", 0.50)),
            weight_overlap=float(data.get("weight_overlap", 0.50)),
            weight_distance=float(data.get("weight_distance", 0.30)),
            weight_seg_confidence=float(data.get("weight_seg_confidence", 0.15)),
            weight_det_confidence=float(data.get("weight_det_confidence", 0.05)),
            distance_scale_diag_fraction=float(
                data.get("distance_scale_diag_fraction", 0.05)
            ),
            max_candidate_distance_diag_fraction=float(
                data.get("max_candidate_distance_diag_fraction", 0.12)
            ),
            top_k=int(data.get("top_k", 5)),
        )

    def to_dict(self) -> dict[str, float | int]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RibCandidate:
    """Scored anatomical rib candidate for a single fracture bounding box."""

    rib_id: str
    channel_index: int
    side: str
    rib_number: int
    score: float
    overlap_ratio: float
    mask_in_box_ratio: float
    distance_px: float
    normalized_distance: float
    distance_score: float
    seg_confidence: float
    det_confidence: float
    box_intersects_rib: bool
    intersection_pixels: int
    rib_area_pixels: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AssociationResult:
    """Final fracture-to-rib mapping including full candidate provenance."""

    bbox_xyxy: tuple[float, float, float, float]
    det_score: float
    status: str
    rib_id: str | None
    side: str | None
    reason: str
    margin: float | None
    rib_candidates: tuple[RibCandidate, ...] = field(default_factory=tuple)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_assigned(self) -> bool:
        return self.status == ASSIGNED_STATUS and self.rib_id is not None

    @property
    def decision_label(self) -> str:
        """Human-readable label compatible with both ``undetermined`` and ``unassigned``."""
        return self.rib_id if self.rib_id is not None else UNDETERMINED_STATUS

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": list(self.bbox_xyxy),
            "det_score": float(self.det_score),
            "status": self.status,
            "rib_id": self.rib_id,
            "side": self.side,
            "reason": self.reason,
            "margin": self.margin,
            "rib_candidates": [c.to_dict() for c in self.rib_candidates],
            "details": self.details,
        }


def _validate_masks_and_probs(
    rib_masks: np.ndarray,
    *,
    label_order: Sequence[str],
    threshold: float,
    rib_probs: np.ndarray | None = None,
    image_shape_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int]]:
    labels = tuple(label_order)
    if labels != RIB_LABELS:
        raise ValueError(
            f"Expected canonical label order R1..R10, L1..L10; got {labels}"
        )
    masks = np.asarray(rib_masks)
    if masks.ndim != 3 or masks.shape[0] != len(labels):
        raise ValueError(
            f"Expected rib_masks shape ({len(labels)}, H, W), got {masks.shape}"
        )
    h, w = int(masks.shape[1]), int(masks.shape[2])
    if image_shape_hw is not None and (h, w) != tuple(image_shape_hw):
        raise ValueError(
            f"Coordinate mismatch: rib_masks shape {(h, w)} != image_shape_hw {image_shape_hw}"
        )
    if masks.dtype == bool:
        binary = masks
        probs = None
    elif np.issubdtype(masks.dtype, np.floating):
        if not np.isfinite(masks).all():
            raise ValueError("rib_masks contains non-finite values")
        if float(masks.min()) < 0.0 or float(masks.max()) > 1.0:
            raise ValueError(
                "Floating rib_masks must be probabilities in [0, 1]; apply sigmoid first"
            )
        probs = masks.astype(np.float32, copy=False)
        binary = probs >= threshold
    else:
        if not np.isin(masks, [0, 1]).all():
            raise ValueError("Integer rib_masks must be binary {0, 1}")
        binary = masks > 0
        probs = None

    if rib_probs is not None:
        arr = np.asarray(rib_probs, dtype=np.float32)
        if arr.shape != (len(labels), h, w):
            raise ValueError(
                f"Expected rib_probs shape {(len(labels), h, w)}, got {arr.shape}"
            )
        if (
            not np.isfinite(arr).all()
            or float(arr.min()) < 0.0
            or float(arr.max()) > 1.0
        ):
            raise ValueError("rib_probs must be finite probabilities in [0, 1]")
        probs = arr

    return binary, probs, (h, w)


def extract_rib_centerline(mask_2d: np.ndarray) -> np.ndarray:
    """Extract ordered ``(y, x)`` medial points along a binary rib mask.

    Slices along the mask's major axis inside its tight bounding box and takes
    the midpoint of every contiguous run so curved or fragmented ribs stay well
    represented without collapsing overlapping ribs.
    """
    ys, xs = np.nonzero(mask_2d)
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = mask_2d[y0:y1, x0:x1]
    ch, cw = crop.shape
    points: list[tuple[float, float]] = []

    if cw >= ch:
        for dx in range(cw):
            col = crop[:, dx]
            if not col.any():
                continue
            padded = np.concatenate(([False], col, [False]))
            diffs = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diffs == 1)
            ends = np.flatnonzero(diffs == -1) - 1
            for s, e in zip(starts, ends, strict=True):
                points.append((y0 + 0.5 * (s + e), x0 + float(dx)))
    else:
        for dy in range(ch):
            row = crop[dy, :]
            if not row.any():
                continue
            padded = np.concatenate(([False], row, [False]))
            diffs = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diffs == 1)
            ends = np.flatnonzero(diffs == -1) - 1
            for s, e in zip(starts, ends, strict=True):
                points.append((y0 + float(dy), x0 + 0.5 * (s + e)))

    if not points:
        return np.array([[float(ys.mean()), float(xs.mean())]], dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def _prepare_rib_cache(
    binary_masks: np.ndarray,
    probs: np.ndarray | None,
    label_order: Sequence[str],
) -> list[dict[str, Any]]:
    cache: list[dict[str, Any]] = []
    for idx, rib_id in enumerate(label_order):
        mask = binary_masks[idx]
        area = int(mask.sum())
        if area == 0:
            continue
        centerline = extract_rib_centerline(mask)
        rib_mean_prob = float(probs[idx][mask].mean()) if probs is not None else 1.0
        cache.append(
            {
                "channel_index": idx,
                "rib_id": rib_id,
                "side": rib_id[0],
                "rib_number": int(rib_id[1:]),
                "mask": mask,
                "probs": probs[idx] if probs is not None else None,
                "area": area,
                "centerline": centerline,
                "mean_prob": rib_mean_prob,
            }
        )
    return cache


def _score_candidates_for_box(
    bbox_xyxy: Box,
    det_score: float,
    rib_cache: Sequence[Mapping[str, Any]],
    image_shape_hw: tuple[int, int],
    matcher_config: MatcherConfig,
) -> list[RibCandidate]:
    h, w = image_shape_hw
    x0, y0, x1, y1 = bbox_xyxy
    ix0 = max(0, math.floor(x0))
    iy0 = max(0, math.floor(y0))
    ix1 = min(w, math.ceil(x1))
    iy1 = min(h, math.ceil(y1))
    box_area = max(1, (ix1 - ix0) * (iy1 - iy0))
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    image_diag = math.hypot(h, w)
    dist_scale = max(image_diag * matcher_config.distance_scale_diag_fraction, 1.0)
    det_conf = min(max(float(det_score), 0.0), 1.0)
    total_w = matcher_config.total_weight

    scored: list[RibCandidate] = []
    for entry in rib_cache:
        mask: np.ndarray = entry["mask"]
        sub = mask[iy0:iy1, ix0:ix1] if (ix1 > ix0 and iy1 > iy0) else None
        inter = int(sub.sum()) if sub is not None else 0
        intersects = inter > 0

        centerline: np.ndarray = entry["centerline"]
        dy = centerline[:, 0] - cy
        dx = centerline[:, 1] - cx
        distance_px = float(np.sqrt(dx * dx + dy * dy).min())
        norm_dist = distance_px / image_diag if image_diag > 0 else float("inf")

        if (
            not intersects
            and norm_dist > matcher_config.max_candidate_distance_diag_fraction
        ):
            continue

        overlap_ratio = inter / box_area
        mask_in_box_ratio = inter / entry["area"]
        distance_score = math.exp(-distance_px / dist_scale)

        rib_probs: np.ndarray | None = entry["probs"]
        if rib_probs is not None:
            if intersects and sub is not None:
                seg_conf = float(rib_probs[iy0:iy1, ix0:ix1][sub].mean())
            else:
                seg_conf = float(entry["mean_prob"])
        else:
            seg_conf = 1.0

        score = (
            matcher_config.weight_overlap * overlap_ratio
            + matcher_config.weight_distance * distance_score
            + matcher_config.weight_seg_confidence * seg_conf
            + matcher_config.weight_det_confidence * det_conf
        ) / total_w

        scored.append(
            RibCandidate(
                rib_id=entry["rib_id"],
                channel_index=int(entry["channel_index"]),
                side=entry["side"],
                rib_number=int(entry["rib_number"]),
                score=float(score),
                overlap_ratio=float(overlap_ratio),
                mask_in_box_ratio=float(mask_in_box_ratio),
                distance_px=distance_px,
                normalized_distance=float(norm_dist),
                distance_score=float(distance_score),
                seg_confidence=float(seg_conf),
                det_confidence=det_conf,
                box_intersects_rib=intersects,
                intersection_pixels=inter,
                rib_area_pixels=int(entry["area"]),
            )
        )

    scored.sort(key=lambda c: (-c.score, -c.overlap_ratio, c.distance_px, c.rib_id))
    return scored


def _associate_with_cache(
    bbox_xyxy: Sequence[float],
    det_score: float,
    rib_cache: Sequence[Mapping[str, Any]],
    image_shape_hw: tuple[int, int],
    *,
    matcher_config: MatcherConfig,
    abstention_config: AbstentionConfig,
    scope_hint: str | None = None,
    use_abstention: bool = True,
) -> AssociationResult:
    if len(bbox_xyxy) != 4:
        return AssociationResult(
            bbox_xyxy=(0.0, 0.0, 0.0, 0.0),
            det_score=float(det_score) if math.isfinite(det_score) else 0.0,
            status=UNDETERMINED_STATUS,
            rib_id=None,
            side=None,
            reason="geometry_invalid",
            margin=None,
            rib_candidates=(),
            details={
                "image_shape_hw": list(image_shape_hw),
                "bbox_len": len(bbox_xyxy),
            },
        )
    box_tuple: Box = (
        float(bbox_xyxy[0]),
        float(bbox_xyxy[1]),
        float(bbox_xyxy[2]),
        float(bbox_xyxy[3]),
    )
    valid_box, geom_reason = is_box_within_image(
        box_tuple,
        image_shape_hw,
        margin_px=abstention_config.allow_outside_box_margin_px,
    )
    if not valid_box:
        safe_box: Box = (
            box_tuple[0] if math.isfinite(box_tuple[0]) else 0.0,
            box_tuple[1] if math.isfinite(box_tuple[1]) else 0.0,
            box_tuple[2] if math.isfinite(box_tuple[2]) else 0.0,
            box_tuple[3] if math.isfinite(box_tuple[3]) else 0.0,
        )
        return AssociationResult(
            bbox_xyxy=safe_box,
            det_score=float(det_score) if math.isfinite(det_score) else 0.0,
            status=UNDETERMINED_STATUS,
            rib_id=None,
            side=None,
            reason=geom_reason or "geometry_invalid",
            margin=None,
            rib_candidates=(),
            details={"image_shape_hw": list(image_shape_hw)},
        )

    if not math.isfinite(det_score) or not 0.0 <= float(det_score) <= 1.0:
        return AssociationResult(
            bbox_xyxy=box_tuple,
            det_score=0.0,
            status=UNDETERMINED_STATUS,
            rib_id=None,
            side=None,
            reason="invalid_detection_score",
            margin=None,
            rib_candidates=(),
            details={
                "det_score": float(det_score) if math.isfinite(det_score) else None
            },
        )

    candidates = _score_candidates_for_box(
        box_tuple, det_score, rib_cache, image_shape_hw, matcher_config
    )
    kept = tuple(candidates[: matcher_config.top_k])

    if not use_abstention:
        if not candidates:
            return AssociationResult(
                bbox_xyxy=box_tuple,
                det_score=float(det_score),
                status=UNDETERMINED_STATUS,
                rib_id=None,
                side=None,
                reason="no_candidate_within_reach",
                margin=None,
                rib_candidates=kept,
            )
        top1 = candidates[0]
        margin = (
            float(top1.score - candidates[1].score) if len(candidates) > 1 else None
        )
        return AssociationResult(
            bbox_xyxy=box_tuple,
            det_score=float(det_score),
            status=ASSIGNED_STATUS,
            rib_id=top1.rib_id,
            side=top1.side,
            reason="assigned_no_abstention",
            margin=margin,
            rib_candidates=kept,
            details={"top2_rib": candidates[1].rib_id if len(candidates) > 1 else None},
        )

    decision = decide_abstention(
        candidates,
        det_score=float(det_score),
        bbox_xyxy=box_tuple,
        image_shape_hw=image_shape_hw,
        config=abstention_config,
        has_any_mask=bool(rib_cache),
        scope_hint=scope_hint,
    )
    return AssociationResult(
        bbox_xyxy=box_tuple,
        det_score=float(det_score),
        status=decision.status,
        rib_id=decision.rib_id,
        side=decision.rib_id[0] if decision.rib_id is not None else None,
        reason=decision.reason,
        margin=decision.margin,
        rib_candidates=kept,
        details=decision.details,
    )


def associate_box(
    bbox_xyxy: Sequence[float],
    det_score: float,
    rib_masks: np.ndarray,
    *,
    matcher_config: MatcherConfig | None = None,
    abstention_config: AbstentionConfig | None = None,
    rib_probs: np.ndarray | None = None,
    label_order: Sequence[str] = RIB_LABELS,
    image_shape_hw: tuple[int, int] | None = None,
    scope_hint: str | None = None,
    use_abstention: bool = True,
) -> AssociationResult:
    """Associate a single fracture box (native ``[x0, y0, x1, y1)``) with 20 rib channels."""
    m_cfg = matcher_config or MatcherConfig()
    a_cfg = abstention_config or AbstentionConfig()
    binary, probs, hw = _validate_masks_and_probs(
        rib_masks,
        label_order=label_order,
        threshold=m_cfg.mask_threshold,
        rib_probs=rib_probs,
        image_shape_hw=image_shape_hw,
    )
    rib_cache = _prepare_rib_cache(binary, probs, label_order)
    return _associate_with_cache(
        bbox_xyxy,
        det_score,
        rib_cache,
        hw,
        matcher_config=m_cfg,
        abstention_config=a_cfg,
        scope_hint=scope_hint,
        use_abstention=use_abstention,
    )


def prepare_rib_context(
    rib_masks: np.ndarray,
    *,
    matcher_config: MatcherConfig | None = None,
    rib_probs: np.ndarray | None = None,
    label_order: Sequence[str] = RIB_LABELS,
    image_shape_hw: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any]], tuple[int, int]]:
    """Validate 20-channel rib masks and cache per-rib centerlines once per image."""
    m_cfg = matcher_config or MatcherConfig()
    binary, probs, hw = _validate_masks_and_probs(
        rib_masks,
        label_order=label_order,
        threshold=m_cfg.mask_threshold,
        rib_probs=rib_probs,
        image_shape_hw=image_shape_hw,
    )
    return _prepare_rib_cache(binary, probs, label_order), hw


def associate_with_context(
    boxes: np.ndarray | torch.Tensor | Sequence[Sequence[float]],
    scores: np.ndarray | torch.Tensor | Sequence[float],
    rib_cache: Sequence[Mapping[str, Any]],
    image_shape_hw: tuple[int, int],
    *,
    matcher_config: MatcherConfig | None = None,
    abstention_config: AbstentionConfig | None = None,
    scope_hints: Sequence[str | None] | None = None,
    use_abstention: bool = True,
) -> list[AssociationResult]:
    """Associate detections using a precomputed ``prepare_rib_context`` cache."""
    m_cfg = matcher_config or MatcherConfig()
    a_cfg = abstention_config or AbstentionConfig()
    boxes_arr = np.asarray(
        boxes.detach().cpu().numpy() if isinstance(boxes, torch.Tensor) else boxes,
        dtype=np.float32,
    ).reshape(-1, 4)
    scores_arr = np.asarray(
        scores.detach().cpu().numpy() if isinstance(scores, torch.Tensor) else scores,
        dtype=np.float32,
    ).reshape(-1)
    if len(boxes_arr) != len(scores_arr):
        raise ValueError(
            f"Expected same number of boxes and scores, got {len(boxes_arr)} vs {len(scores_arr)}"
        )
    if scope_hints is not None and len(scope_hints) != len(boxes_arr):
        raise ValueError("scope_hints length must match boxes length")

    results: list[AssociationResult] = []
    for i in range(len(boxes_arr)):
        hint = scope_hints[i] if scope_hints is not None else None
        results.append(
            _associate_with_cache(
                boxes_arr[i],
                float(scores_arr[i]),
                rib_cache,
                image_shape_hw,
                matcher_config=m_cfg,
                abstention_config=a_cfg,
                scope_hint=hint,
                use_abstention=use_abstention,
            )
        )
    return results


def associate_detections(
    boxes: np.ndarray | torch.Tensor | Sequence[Sequence[float]],
    scores: np.ndarray | torch.Tensor | Sequence[float],
    rib_masks: np.ndarray,
    *,
    matcher_config: MatcherConfig | None = None,
    abstention_config: AbstentionConfig | None = None,
    rib_probs: np.ndarray | None = None,
    label_order: Sequence[str] = RIB_LABELS,
    image_shape_hw: tuple[int, int] | None = None,
    scope_hints: Sequence[str | None] | None = None,
    use_abstention: bool = True,
) -> list[AssociationResult]:
    """Associate multiple detections on the same radiograph, reusing rib geometry cache."""
    m_cfg = matcher_config or MatcherConfig()
    rib_cache, hw = prepare_rib_context(
        rib_masks,
        matcher_config=m_cfg,
        rib_probs=rib_probs,
        label_order=label_order,
        image_shape_hw=image_shape_hw,
    )
    return associate_with_context(
        boxes,
        scores,
        rib_cache,
        hw,
        matcher_config=m_cfg,
        abstention_config=abstention_config,
        scope_hints=scope_hints,
        use_abstention=use_abstention,
    )


def _match_boxes_greedy(
    pred_boxes: Sequence[Box],
    pred_scores: Sequence[float],
    gt_boxes: Sequence[Box],
    ignore_boxes: Sequence[Box],
    match_iou: float,
) -> tuple[list[int], list[bool]]:
    """Greedy descending-score 1-to-1 matching matching FRAC-03 ignore semantics."""
    order = sorted(range(len(pred_scores)), key=lambda i: (-pred_scores[i], i))
    p_tensor = (
        torch.tensor([pred_boxes[i] for i in order], dtype=torch.float32)
        if order
        else torch.empty((0, 4), dtype=torch.float32)
    )
    g_tensor = (
        torch.tensor(gt_boxes, dtype=torch.float32)
        if gt_boxes
        else torch.empty((0, 4), dtype=torch.float32)
    )
    ign_tensor = (
        torch.tensor(ignore_boxes, dtype=torch.float32)
        if ignore_boxes
        else torch.empty((0, 4), dtype=torch.float32)
    )
    ambiguous = (
        ignored_candidates(p_tensor, ign_tensor).numpy().tolist()
        if len(p_tensor) and len(ign_tensor)
        else [False] * len(p_tensor)
    )
    matches_by_orig = [-1] * len(pred_boxes)
    amb_by_orig = [False] * len(pred_boxes)
    for rank_idx, orig_idx in enumerate(order):
        amb_by_orig[orig_idx] = bool(ambiguous[rank_idx])

    if not len(p_tensor) or not len(g_tensor):
        for rank_idx, orig_idx in enumerate(order):
            if amb_by_orig[orig_idx]:
                matches_by_orig[orig_idx] = -2
        return matches_by_orig, amb_by_orig

    ious = box_iou(p_tensor, g_tensor).numpy()
    used = np.zeros(len(g_tensor), dtype=bool)
    for rank_idx, orig_idx in enumerate(order):
        # Match FRAC-03 fracture._matches semantics: positives take priority over
        # ignore regions, and duplicate hits on an already-matched GT remain FP (-1).
        if ious[rank_idx].max() >= match_iou:
            row = np.where(used, -1.0, ious[rank_idx])
            best_gt = int(row.argmax())
            if row[best_gt] >= match_iou:
                matches_by_orig[orig_idx] = best_gt
                used[best_gt] = True
            else:
                matches_by_orig[orig_idx] = -1
        elif amb_by_orig[orig_idx]:
            matches_by_orig[orig_idx] = -2
    return matches_by_orig, amb_by_orig


def evaluate_association_cohort(
    records: Sequence[Mapping[str, Any]],
    *,
    mode: str = "gt_boxes",
    match_iou: float = 0.50,
) -> dict[str, Any]:
    """Compute transparent association & end-to-end metrics with explicit denominators.

    Each item in ``records`` contains:
      - ``image_id``: str
      - ``gt_boxes``: list of dicts with ``bbox_xyxy``, ``rib_id`` (str|None), ``rib_scope``
      - ``ignore_boxes``: optional list of ``[x0, y0, x1, y1)``
      - ``associations``: list of ``AssociationResult`` (or serialized dicts) aligned with
        ``gt_boxes`` when ``mode == "gt_boxes"``, or with predicted boxes when
        ``mode == "pred_boxes"``.
    """
    if mode not in {"gt_boxes", "pred_boxes"}:
        raise ValueError(
            f"Unsupported mode {mode!r}; expected 'gt_boxes' or 'pred_boxes'"
        )
    if not 0.0 < match_iou <= 1.0:
        raise ValueError("match_iou must be in (0, 1]")

    n_images = len(records)
    total_gt = 0
    eligible_gt = 0
    non_target_gt = 0
    non_target_abstained = 0
    non_target_assigned_wrong = 0

    all_decisions: list[dict[str, Any]] = []
    eligible_assigned = 0
    eligible_correct_rib = 0
    eligible_correct_side = 0
    eligible_wrong_side = 0
    eligible_wrong_index = 0
    eligible_reasons: Counter[str] = Counter()

    # Detection counts (populated in pred_boxes mode)
    det_tp = 0
    det_fp = 0
    det_ignored = 0
    matched_eligible_tp = 0
    matched_eligible_assigned = 0
    matched_eligible_correct_rib = 0
    matched_eligible_correct_side = 0
    matched_eligible_wrong_side = 0
    matched_eligible_wrong_index = 0

    def _unpack_assoc(item: AssociationResult | Mapping[str, Any]) -> dict[str, Any]:
        return item.to_dict() if isinstance(item, AssociationResult) else dict(item)

    for rec in records:
        gt_items = rec.get("gt_boxes", [])
        ignore_items = [tuple(float(v) for v in b) for b in rec.get("ignore_boxes", [])]
        assocs = [_unpack_assoc(a) for a in rec.get("associations", [])]
        all_decisions.extend(assocs)

        total_gt += len(gt_items)
        gt_eligible_flags = [
            (g.get("rib_scope") == "target_20" and g.get("rib_id") in RIB_LABELS)
            for g in gt_items
        ]
        eligible_gt += sum(gt_eligible_flags)
        non_target_gt += len(gt_items) - sum(gt_eligible_flags)

        if mode == "gt_boxes":
            if len(assocs) != len(gt_items):
                raise ValueError(
                    f"gt_boxes mode requires 1:1 alignment for {rec.get('image_id')}: "
                    f"{len(assocs)} associations vs {len(gt_items)} GT boxes"
                )
            for gt, is_elig, assoc in zip(
                gt_items, gt_eligible_flags, assocs, strict=True
            ):
                pred_rib = assoc.get("rib_id")
                is_assigned = (
                    assoc.get("status") == ASSIGNED_STATUS and pred_rib is not None
                )
                if not is_elig:
                    if is_assigned:
                        non_target_assigned_wrong += 1
                    else:
                        non_target_abstained += 1
                    continue
                gt_rib = str(gt["rib_id"])
                eligible_reasons[str(assoc.get("reason", "unknown"))] += 1
                if not is_assigned:
                    continue
                eligible_assigned += 1
                if pred_rib[0] == gt_rib[0]:
                    eligible_correct_side += 1
                else:
                    eligible_wrong_side += 1
                if pred_rib == gt_rib:
                    eligible_correct_rib += 1
                elif pred_rib[0] == gt_rib[0]:
                    eligible_wrong_index += 1
        else:
            pred_boxes = [tuple(float(v) for v in a["bbox_xyxy"]) for a in assocs]
            pred_scores = [float(a["det_score"]) for a in assocs]
            gt_boxes = [tuple(float(v) for v in g["bbox_xyxy"]) for g in gt_items]
            matches, _ = _match_boxes_greedy(
                pred_boxes, pred_scores, gt_boxes, ignore_items, match_iou
            )
            for assoc, gt_idx in zip(assocs, matches, strict=True):
                if gt_idx == -2:
                    det_ignored += 1
                    continue
                if gt_idx == -1:
                    det_fp += 1
                    continue
                det_tp += 1
                is_elig = gt_eligible_flags[gt_idx]
                pred_rib = assoc.get("rib_id")
                is_assigned = (
                    assoc.get("status") == ASSIGNED_STATUS and pred_rib is not None
                )
                if not is_elig:
                    if is_assigned:
                        non_target_assigned_wrong += 1
                    else:
                        non_target_abstained += 1
                    continue
                matched_eligible_tp += 1
                gt_rib = str(gt_items[gt_idx]["rib_id"])
                eligible_reasons[str(assoc.get("reason", "unknown"))] += 1
                if not is_assigned:
                    continue
                matched_eligible_assigned += 1
                if pred_rib[0] == gt_rib[0]:
                    matched_eligible_correct_side += 1
                else:
                    matched_eligible_wrong_side += 1
                if pred_rib == gt_rib:
                    matched_eligible_correct_rib += 1
                elif pred_rib[0] == gt_rib[0]:
                    matched_eligible_wrong_index += 1

    def _safe_div(num: int, den: int) -> float | None:
        return (num / den) if den > 0 else None

    non_target_denom = (
        non_target_gt
        if mode == "gt_boxes"
        else (non_target_abstained + non_target_assigned_wrong)
    )
    result: dict[str, Any] = {
        "mode": mode,
        "images": n_images,
        "total_gt_boxes": total_gt,
        "eligible_rib_gt_boxes": eligible_gt,
        "non_target_gt_boxes": non_target_gt,
        "non_target_rejection_denominator": non_target_denom,
        "non_target_abstained": non_target_abstained,
        "non_target_forced_assignments": non_target_assigned_wrong,
        "non_target_rejection_rate": _safe_div(non_target_abstained, non_target_denom),
        "all_predictions_abstention": summarize_abstentions(all_decisions),
    }

    if mode == "gt_boxes":
        result["association"] = {
            "denominator_eligible_gt": eligible_gt,
            "assigned": eligible_assigned,
            "undetermined": eligible_gt - eligible_assigned,
            "coverage": _safe_div(eligible_assigned, eligible_gt),
            "abstention_rate": _safe_div(eligible_gt - eligible_assigned, eligible_gt),
            "rib_id_correct": eligible_correct_rib,
            "rib_id_accuracy_all": _safe_div(eligible_correct_rib, eligible_gt),
            "rib_id_accuracy_answered": _safe_div(
                eligible_correct_rib, eligible_assigned
            ),
            "laterality_correct": eligible_correct_side,
            "laterality_accuracy_all": _safe_div(eligible_correct_side, eligible_gt),
            "laterality_accuracy_answered": _safe_div(
                eligible_correct_side, eligible_assigned
            ),
            "wrong_side_count": eligible_wrong_side,
            "wrong_index_count": eligible_wrong_index,
            "reasons": dict(sorted(eligible_reasons.items())),
        }
    else:
        result["detection"] = {
            "match_iou": match_iou,
            "tp": det_tp,
            "fp": det_fp,
            "fn": total_gt - det_tp,
            "ignored_predictions": det_ignored,
            "precision": _safe_div(det_tp, det_tp + det_fp),
            "recall": _safe_div(det_tp, total_gt),
            "fp_per_image": _safe_div(det_fp, n_images),
        }
        result["association_conditional_on_tp"] = {
            "denominator_matched_eligible_tp": matched_eligible_tp,
            "assigned": matched_eligible_assigned,
            "undetermined": matched_eligible_tp - matched_eligible_assigned,
            "coverage": _safe_div(matched_eligible_assigned, matched_eligible_tp),
            "rib_id_correct": matched_eligible_correct_rib,
            "rib_id_accuracy_all_tp": _safe_div(
                matched_eligible_correct_rib, matched_eligible_tp
            ),
            "rib_id_accuracy_answered": _safe_div(
                matched_eligible_correct_rib, matched_eligible_assigned
            ),
            "laterality_correct": matched_eligible_correct_side,
            "laterality_accuracy_all_tp": _safe_div(
                matched_eligible_correct_side, matched_eligible_tp
            ),
            "laterality_accuracy_answered": _safe_div(
                matched_eligible_correct_side, matched_eligible_assigned
            ),
            "wrong_side_count": matched_eligible_wrong_side,
            "wrong_index_count": matched_eligible_wrong_index,
            "reasons": dict(sorted(eligible_reasons.items())),
        }
        result["end_to_end"] = {
            "denominator_eligible_gt": eligible_gt,
            "joint_correct_box_and_rib": matched_eligible_correct_rib,
            "joint_accuracy_all_eligible_gt": _safe_div(
                matched_eligible_correct_rib, eligible_gt
            ),
            "joint_correct_box_and_side": matched_eligible_correct_side,
            "joint_side_accuracy_all_eligible_gt": _safe_div(
                matched_eligible_correct_side, eligible_gt
            ),
            "wrong_rib_or_side_on_tp": (
                matched_eligible_assigned - matched_eligible_correct_rib
            ),
        }
    return result
