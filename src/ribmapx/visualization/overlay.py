"""Headless overlay rendering for rib masks, fracture boxes, and rib-association labels.

All saved overlays remain local/restricted artifacts outside Git.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ribmapx.association.matcher import AssociationResult
from ribmapx.segmentation.model import RIB_LABELS
from ribmapx.uncertainty.abstention import ASSIGNED_STATUS


def _normalize_grayscale_uint8(image_hw: np.ndarray) -> np.ndarray:
    arr = np.asarray(image_hw, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}")
    lo, hi = np.percentile(arr, (1.0, 99.0))
    if hi > lo:
        scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    else:
        scaled = np.zeros_like(arr, dtype=np.float32)
    return np.round(scaled * 255.0).astype(np.uint8)


def _rib_color(channel_idx: int) -> tuple[int, int, int]:
    """Distinct palettes for patient-right (R: blue/cyan) and patient-left (L: coral/teal)."""
    if channel_idx < 10:
        # R1..R10: cool sky-to-indigo ramp
        t = channel_idx / 9.0
        return (int(40 + 40 * t), int(210 - 110 * t), int(255 - 35 * t))
    # L1..L10: warm gold-to-coral ramp
    t = (channel_idx - 10) / 9.0
    return (255, int(195 - 115 * t), int(65 + 45 * t))


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float, float, float],
    *,
    color: tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 5,
) -> None:
    x0, y0, x1, y1 = xy
    step = dash + gap
    for x in np.arange(x0, x1, step):
        draw.line(
            [(float(x), y0), (float(min(x + dash, x1)), y0)], fill=color, width=width
        )
        draw.line(
            [(float(x), y1), (float(min(x + dash, x1)), y1)], fill=color, width=width
        )
    for y in np.arange(y0, y1, step):
        draw.line(
            [(x0, float(y)), (x0, float(min(y + dash, y1)))], fill=color, width=width
        )
        draw.line(
            [(x1, float(y)), (x1, float(min(y + dash, y1)))], fill=color, width=width
        )


def _unpack_assoc(item: AssociationResult | Mapping[str, Any]) -> dict[str, Any]:
    return item.to_dict() if isinstance(item, AssociationResult) else dict(item)


def render_overlay(
    image_hw: np.ndarray,
    *,
    rib_masks: np.ndarray | None = None,
    associations: Sequence[AssociationResult | Mapping[str, Any]] = (),
    gt_boxes: Sequence[Mapping[str, Any]] = (),
    mask_threshold: float = 0.50,
    mask_alpha: float = 0.18,
    title: str | None = None,
    label_order: Sequence[str] = RIB_LABELS,
) -> Image.Image:
    """Render an RGB overlay image at the exact native ``H x W`` resolution.

    - Overlapping rib masks are blended additively/independently (never argmax).
    - Assigned fracture boxes render in solid emerald; undetermined boxes render
      in dashed magenta with the abstention reason.
    - Optional GT boxes render in thin dashed cyan for QA inspection.
    """
    gray = _normalize_grayscale_uint8(image_hw)
    h, w = gray.shape
    canvas = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)

    if rib_masks is not None:
        masks = np.asarray(rib_masks)
        if masks.shape != (len(label_order), h, w):
            raise ValueError(
                f"Expected rib_masks shape {(len(label_order), h, w)}, got {masks.shape}"
            )
        if np.issubdtype(masks.dtype, np.floating):
            binary = masks >= mask_threshold
        else:
            binary = masks > 0
        # Blend each channel independently to preserve visual overlap.
        for c in range(len(label_order)):
            active = binary[c]
            if not active.any():
                continue
            color = np.asarray(_rib_color(c), dtype=np.float32)
            canvas[active] = (1.0 - mask_alpha) * canvas[active] + mask_alpha * color

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    font_size = max(12, min(42, round(max(h, w) / 90)))
    try:
        font: ImageFont.ImageFont | ImageFont.FreeTypeFont = ImageFont.load_default(
            size=font_size
        )
    except TypeError:
        font = ImageFont.load_default()
    line_w = max(2, min(6, round(max(h, w) / 512)))
    label_h = font_size + 6
    header_h = font_size + 10

    def _text_width(text: str) -> int:
        bbox = draw.textbbox((0, 0), text, font=font)
        return int(bbox[2] - bbox[0])

    # Draw optional GT reference boxes first (thin cyan dashed).
    for gt in gt_boxes:
        x0, y0, x1, y1 = (float(v) for v in gt["bbox_xyxy"])
        _draw_dashed_rect(
            draw, (x0, y0, x1, y1), color=(0, 255, 255), width=max(1, line_w - 1)
        )
        gt_rib = gt.get("rib_id")
        gt_tag = f"GT:{gt_rib}" if gt_rib else "GT:unassigned"
        draw.text(
            (x0 + 2, min(h - label_h, y1 + 2)), gt_tag, fill=(0, 255, 255), font=font
        )

    # Draw predicted/associated boxes.
    n_assigned = 0
    n_undet = 0
    for item in associations:
        assoc = _unpack_assoc(item)
        x0, y0, x1, y1 = (float(v) for v in assoc["bbox_xyxy"])
        score = float(assoc.get("det_score", 0.0))
        is_assigned = assoc.get("status") == ASSIGNED_STATUS and assoc.get("rib_id")
        if is_assigned:
            n_assigned += 1
            color = (40, 235, 110)
            draw.rectangle([(x0, y0), (x1, y1)], outline=color, width=line_w)
            label = f"{assoc['rib_id']} ({score:.2f})"
        else:
            n_undet += 1
            color = (255, 80, 190)
            _draw_dashed_rect(draw, (x0, y0, x1, y1), color=color, width=line_w)
            label = f"undetermined:{assoc.get('reason', '?')} ({score:.2f})"
        tw = _text_width(label)
        ty = max(header_h + 2.0, y0 - label_h - 2.0)
        draw.rectangle(
            [(x0, ty), (min(w, x0 + tw + 8), min(h, ty + label_h))], fill=(15, 15, 20)
        )
        draw.text((x0 + 4, ty + 2), label, fill=color, font=font)

    header = (
        title or f"RibMap-X ({w}x{h}) | assigned={n_assigned} undetermined={n_undet}"
    )
    draw.rectangle([(0, 0), (w, header_h)], fill=(12, 16, 24))
    draw.text((8, 4), header, fill=(240, 245, 255), font=font)
    return img


def save_overlay(
    output_path: str | Path,
    image_hw: np.ndarray,
    **kwargs: Any,
) -> Path:
    """Render and write a PNG overlay to ``output_path``."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    img = render_overlay(image_hw, **kwargs)
    img.save(target, format="PNG")
    return target
