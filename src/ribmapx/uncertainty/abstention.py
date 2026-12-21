"""Uncertainty and abstention rules for rib-fracture anatomical association.

When evidence is insufficient, overlapping ribs cannot be separated cleanly,
or geometry/scope falls outside the 20-rib target domain (R1-R10, L1-L10),
the system abstains with status ``"undetermined"`` rather than forcing a
potentially wrong rib number.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

UNDETERMINED_STATUS = "undetermined"
ASSIGNED_STATUS = "assigned"


class CandidateLike(Protocol):
    """Minimal protocol required by abstention checks for ranked rib candidates."""

    rib_id: str
    score: float
    overlap_ratio: float
    normalized_distance: float
    seg_confidence: float
    box_intersects_rib: bool


@dataclass(frozen=True)
class AbstentionConfig:
    """Thresholds governing when to abstain from assigning a rib ID."""

    min_det_score: float = 0.0
    min_seg_confidence: float = 0.30
    min_association_score: float = 0.35
    min_overlap_ratio: float = 0.05
    min_score_margin: float = 0.08
    significant_overlap_ratio: float = 0.15
    max_distance_diag_fraction: float = 0.08
    allow_outside_box_margin_px: float = 0.0

    def __post_init__(self) -> None:
        unit_fields = (
            "min_det_score",
            "min_seg_confidence",
            "min_association_score",
            "min_overlap_ratio",
            "min_score_margin",
            "significant_overlap_ratio",
        )
        for name in unit_fields:
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
        if (
            not math.isfinite(self.max_distance_diag_fraction)
            or self.max_distance_diag_fraction < 0.0
        ):
            raise ValueError(
                "max_distance_diag_fraction must be finite and >= 0, "
                f"got {self.max_distance_diag_fraction!r}"
            )
        if (
            not math.isfinite(self.allow_outside_box_margin_px)
            or self.allow_outside_box_margin_px < 0.0
        ):
            raise ValueError(
                "allow_outside_box_margin_px must be finite and >= 0, "
                f"got {self.allow_outside_box_margin_px!r}"
            )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AbstentionConfig:
        """Build an AbstentionConfig from a YAML/JSON mapping."""
        return cls(
            min_det_score=float(data.get("min_det_score", 0.0)),
            min_seg_confidence=float(data.get("min_seg_confidence", 0.30)),
            min_association_score=float(data.get("min_association_score", 0.35)),
            min_overlap_ratio=float(data.get("min_overlap_ratio", 0.05)),
            min_score_margin=float(data.get("min_score_margin", 0.08)),
            significant_overlap_ratio=float(
                data.get("significant_overlap_ratio", 0.15)
            ),
            max_distance_diag_fraction=float(
                data.get("max_distance_diag_fraction", 0.08)
            ),
            allow_outside_box_margin_px=float(
                data.get("allow_outside_box_margin_px", 0.0)
            ),
        )

    def to_dict(self) -> dict[str, float]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AbstentionDecision:
    """Outcome of applying abstention checks to a single fracture box."""

    status: str
    rib_id: str | None
    reason: str
    margin: float | None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_assigned(self) -> bool:
        return self.status == ASSIGNED_STATUS and self.rib_id is not None

    def to_dict(self) -> dict[str, Any]:
        """Serialize decision to a plain dictionary."""
        return {
            "status": self.status,
            "rib_id": self.rib_id,
            "reason": self.reason,
            "margin": self.margin,
            "details": self.details,
        }


def is_box_within_image(
    bbox_xyxy: Sequence[float],
    image_shape_hw: tuple[int, int],
    *,
    margin_px: float = 0.0,
) -> tuple[bool, str | None]:
    """Validate finite half-open ``[x0, y0, x1, y1)`` box inside ``H x W``."""
    if len(bbox_xyxy) != 4:
        return False, "geometry_invalid"
    x0, y0, x1, y1 = (float(v) for v in bbox_xyxy)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return False, "geometry_invalid"
    if x1 <= x0 or y1 <= y0:
        return False, "geometry_invalid"
    h, w = image_shape_hw
    if h <= 0 or w <= 0:
        return False, "geometry_invalid"
    if x0 < -margin_px or y0 < -margin_px or x1 > w + margin_px or y1 > h + margin_px:
        return False, "out_of_bounds"
    return True, None


def decide_abstention(
    candidates: Sequence[CandidateLike],
    *,
    det_score: float,
    bbox_xyxy: Sequence[float],
    image_shape_hw: tuple[int, int],
    config: AbstentionConfig,
    has_any_mask: bool = True,
    scope_hint: str | None = None,
) -> AbstentionDecision:
    """Apply ordered fail-closed abstention checks to ranked rib candidates.

    ``candidates`` must be sorted in descending score order.
    """
    valid_box, geom_reason = is_box_within_image(
        bbox_xyxy, image_shape_hw, margin_px=config.allow_outside_box_margin_px
    )
    if not valid_box:
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason=geom_reason or "geometry_invalid",
            margin=None,
            details={"bbox_xyxy": [float(v) for v in bbox_xyxy]},
        )

    if not math.isfinite(det_score) or not 0.0 <= det_score <= 1.0:
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="invalid_detection_score",
            margin=None,
            details={
                "det_score": float(det_score) if math.isfinite(det_score) else None
            },
        )

    if scope_hint is not None and scope_hint != "target_20":
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="outside_target_20_ribs",
            margin=None,
            details={"scope_hint": scope_hint},
        )

    if not has_any_mask:
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="no_rib_masks",
            margin=None,
        )

    if det_score < config.min_det_score:
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="low_detection_confidence",
            margin=None,
            details={
                "det_score": float(det_score),
                "min_det_score": config.min_det_score,
            },
        )

    if not candidates:
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="no_candidate_within_reach",
            margin=None,
        )

    top1 = candidates[0]
    top2 = candidates[1] if len(candidates) > 1 else None
    margin = float(top1.score - top2.score) if top2 is not None else None

    if not top1.box_intersects_rib and (
        top1.normalized_distance > config.max_distance_diag_fraction
    ):
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="no_candidate_within_reach",
            margin=margin,
            details={
                "top1_rib": top1.rib_id,
                "normalized_distance": float(top1.normalized_distance),
                "max_distance_diag_fraction": config.max_distance_diag_fraction,
            },
        )

    if top1.seg_confidence < config.min_seg_confidence:
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="low_segmentation_confidence",
            margin=margin,
            details={
                "top1_rib": top1.rib_id,
                "seg_confidence": float(top1.seg_confidence),
                "min_seg_confidence": config.min_seg_confidence,
            },
        )

    if top1.overlap_ratio < config.min_overlap_ratio and (
        top1.normalized_distance > config.max_distance_diag_fraction
    ):
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="insufficient_overlap",
            margin=margin,
            details={
                "top1_rib": top1.rib_id,
                "overlap_ratio": float(top1.overlap_ratio),
                "min_overlap_ratio": config.min_overlap_ratio,
            },
        )

    if top1.score < config.min_association_score:
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="low_association_score",
            margin=margin,
            details={
                "top1_rib": top1.rib_id,
                "top1_score": float(top1.score),
                "min_association_score": config.min_association_score,
            },
        )

    if top2 is not None and margin is not None and margin < config.min_score_margin:
        both_overlap = (
            top1.overlap_ratio >= config.significant_overlap_ratio
            and top2.overlap_ratio >= config.significant_overlap_ratio
        )
        reason = "ambiguous_overlap" if both_overlap else "ambiguous_margin"
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason=reason,
            margin=margin,
            details={
                "top1_rib": top1.rib_id,
                "top1_score": float(top1.score),
                "top1_overlap": float(top1.overlap_ratio),
                "top2_rib": top2.rib_id,
                "top2_score": float(top2.score),
                "top2_overlap": float(top2.overlap_ratio),
                "min_score_margin": config.min_score_margin,
            },
        )

    if top1.overlap_ratio < config.min_overlap_ratio:
        return AbstentionDecision(
            status=UNDETERMINED_STATUS,
            rib_id=None,
            reason="insufficient_overlap",
            margin=margin,
            details={
                "top1_rib": top1.rib_id,
                "overlap_ratio": float(top1.overlap_ratio),
                "min_overlap_ratio": config.min_overlap_ratio,
            },
        )

    return AbstentionDecision(
        status=ASSIGNED_STATUS,
        rib_id=top1.rib_id,
        reason="assigned",
        margin=margin,
        details={
            "top1_score": float(top1.score),
            "top2_rib": top2.rib_id if top2 is not None else None,
        },
    )


def summarize_abstentions(
    decisions: Sequence[Mapping[str, Any] | AbstentionDecision | Any],
) -> dict[str, Any]:
    """Aggregate coverage, abstention rate, and reason counts."""
    total = len(decisions)
    reasons: Counter[str] = Counter()
    assigned = 0
    for item in decisions:
        if isinstance(item, Mapping):
            status = str(item["status"])
            reason = str(item["reason"])
        else:
            status = str(item.status)
            reason = str(item.reason)
        reasons[reason] += 1
        if status == ASSIGNED_STATUS:
            assigned += 1
    abstained = total - assigned
    return {
        "total": total,
        "assigned": assigned,
        "undetermined": abstained,
        "coverage": (assigned / total) if total else None,
        "abstention_rate": (abstained / total) if total else None,
        "reasons": dict(sorted(reasons.items())),
    }
