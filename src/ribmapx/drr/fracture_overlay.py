"""Display-only FRAC-02 QA; detector coordinates refer to the original S1 image."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ribmapx.drr.ribseg_data import window_to_u8

_Color = tuple[int, int, int]
_Lesion = Mapping[str, Any]
_COLORS: tuple[_Color, ...] = (
    (255, 183, 65),
    (83, 206, 255),
    (116, 220, 147),
    (176, 155, 255),
    (255, 126, 103),
    (245, 224, 93),
)
_OVERLAP = (255, 0, 195)
_PANEL = (22, 28, 36)


def _describe(lesion: _Lesion) -> tuple[str, str]:
    title = (
        f"ID {lesion['instance_id']}   |   Rib {lesion['rib_id'] or 'unassigned'}"
        f"   |   Label code {lesion['label_code']}"
    )
    box = lesion["bbox_xyxy"]
    if box is not None:
        return title, f"Box: ({box[0]}, {box[1]}) to ({box[2]}, {box[3]}) excl."
    reason = lesion["threshold_qa"]["loss_reason"].replace("_", " ")
    uv = lesion["projected_centroid_uv"]
    center = "unavailable" if uv is None else f"({uv[0]:.1f}, {uv[1]:.1f})"
    return title, f"No box: {reason}   |   Center: {center}"


def _draw_ids(
    view: Image.Image, lesions: Sequence[_Lesion], occupied: Image.Image
) -> None:
    """Prefer adjacent tags; the ledger remains authoritative in crowded regions."""
    draw = ImageDraw.Draw(view)
    font = ImageFont.load_default()
    # A second lesion can sit entirely inside another's bounding rectangle.
    # Reserve actual selected pixels, not the empty space between them.
    for lesion in lesions:
        if lesion["bbox_xyxy"] is None and lesion["ignore_bbox_xyxy"] is not None:
            occupied.paste(1, tuple(lesion["ignore_bbox_xyxy"]))
    for index, lesion in enumerate(lesions):
        box = lesion["bbox_xyxy"] or lesion["ignore_bbox_xyxy"]
        if box is None:
            continue
        x0, y0, x1, y1 = box
        text = f"#{lesion['instance_id']}"
        left, top, right, bottom = font.getbbox(text)
        w, h = right - left + 4, bottom - top + 4
        for x, y in (
            (x0, y0 - h - 1),
            (x0, y1 + 1),
            (x1 + 1, y0),
            (x0 - w - 1, y0),
            (x1 - w, y0 - h - 1),
            (x1 - w, y1 + 1),
            (x1 + 1, y1 - h),
            (x0 - w - 1, y1 - h),
        ):
            if x < 0 or y < 0 or x + w > view.width or y + h > view.height:
                continue
            tag = (x, y, x + w, y + h)
            if occupied.crop(tag).getbbox() is not None:
                continue
            occupied.paste(1, tag)
            draw.rectangle((x, y, x + w - 1, y + h - 1), fill=_PANEL)
            draw.text(
                (x + 2 - left, y + 2 - top),
                text,
                font=font,
                fill=_COLORS[index % len(_COLORS)],
            )
            break


def _draw_extents(view: Image.Image, lesions: Sequence[_Lesion]) -> None:
    draw = ImageDraw.Draw(view)
    for index, lesion in enumerate(lesions):
        color = _COLORS[index % len(_COLORS)]
        if (box := lesion["bbox_xyxy"]) is not None:
            x0, y0, x1, y1 = box
            # Corner brackets distinguish box extents from mask contours without
            # adding solid false edges across the radiograph.
            dx, dy = min(4, (x1 - x0 - 1) // 2), min(4, (y1 - y0 - 1) // 2)
            for x, sx in ((x0, dx), (x1 - 1, -dx)):
                for y, sy in ((y0, dy), (y1 - 1, -dy)):
                    draw.line(((x + sx, y), (x, y), (x, y + sy)), fill=color)
            continue
        if (ignore := lesion["ignore_bbox_xyxy"]) is not None:
            x0, y0, x1, y1 = ignore
            for x in range(x0, x1, 6):
                for y in (y0, y1 - 1):
                    draw.line((x, y, min(x + 2, x1 - 1), y), fill=color)
            for y in range(y0, y1, 6):
                for x in (x0, x1 - 1):
                    draw.line((x, y, x, min(y + 2, y1 - 1)), fill=color)
        if (uv := lesion["projected_centroid_uv"]) is not None:
            # Never snap an out-of-FOV centroid onto a detector edge.
            x, y = (math.floor(v + 0.5) for v in uv)
            if 0 <= x < view.width and 0 <= y < view.height:
                draw.line((x - 3, y, x + 3, y), fill=color)
                draw.line((x, y - 3, x, y + 3), fill=color)


def _draw_masks(
    view: Image.Image, lesions: Sequence[_Lesion], root: Path
) -> Image.Image:
    seen = Image.new("1", view.size)
    for index, lesion in enumerate(lesions):
        box = lesion["bbox_xyxy"]
        if box is None:
            continue  # No selected pixels at this threshold.
        with Image.open(root / lesion["mask_path"]) as src:
            if src.size != view.size:
                raise ValueError(
                    "Fracture mask dimensions differ from the source radiograph"
                )
            mask = np.asarray(src.crop(box), dtype=bool)
        prior = np.asarray(seen.crop(box))
        interior = cv2.erode(
            mask.view(np.uint8), None, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        # Packed 1-bit PNGs can decode to noncanonical boolean bytes (0xff).
        contour = mask & np.logical_not(interior)
        view.paste(_COLORS[index % len(_COLORS)], box, Image.fromarray(contour))
        # Restore overlap last, including pixels still shared with earlier instances.
        view.paste(_OVERLAP, box, Image.fromarray(prior & mask))
        seen.paste(Image.fromarray(prior | mask), box)
    return seen


def _with_legend(view: Image.Image, lesions: Sequence[_Lesion]) -> Image.Image:
    # A measured side ledger gives every instance its own row, even for identical
    # masks, off-detector centers, tiny detectors or arbitrarily crowded edges.
    white = (245, 247, 250)
    secondary = (202, 214, 229)
    lines: list[tuple[str, _Color, int]] = [
        ("FRACTURE PROJECTION QA", white, 7),
        ("P1-P99 display  |  Corners = candidate box", secondary, 3),
        ("Contour = selected mask  |  + = projected center", secondary, 3),
        ("Dashed = ignore extent  |  # = instance ID", secondary, 3),
        ("Magenta = overlap of 2+ selected masks", _OVERLAP, 10),
    ]
    for index, lesion in enumerate(lesions):
        title, details = _describe(lesion)
        lines.extend(((title, _COLORS[index % len(_COLORS)], 2), (details, white, 8)))
    if not lesions:
        lines.append(("No projected instances", white, 0))

    font = ImageFont.load_default()
    boxes = [font.getbbox(text) for text, _, _ in lines]
    pad = 10
    width = max(right - left for left, _, right, _ in boxes) + 2 * pad
    height = 2 * pad + sum(
        bottom - top + gap for (_, _, gap), (_, top, _, bottom) in zip(lines, boxes)
    )
    canvas = Image.new("RGB", (view.width + width, max(view.height, height)), _PANEL)
    canvas.paste(view)
    draw = ImageDraw.Draw(canvas)
    y = pad
    for (text, color, gap), (left, top, _, bottom) in zip(lines, boxes):
        draw.text((view.width + pad - left, y - top), text, font=font, fill=color)
        y += bottom - top + gap
    return canvas


def write_overlay(
    image_path: str | Path,
    lesions: Sequence[_Lesion],
    root: str | Path,
    path: str | Path,
) -> str:
    """Write a windowed QA PNG and return its file SHA-256, never modifying S1.

    The native-resolution detector occupies the top-left of the output, with
    x/y coordinates unchanged. The side ledger is not part of the detector.
    """
    path = Path(path)
    if path.exists() and path.samefile(image_path):
        raise ValueError("Overlay must not overwrite the source radiograph")
    with Image.open(image_path) as src:
        pixels = np.asarray(src)
        low, high = np.percentile(pixels, [1, 99])
        gray = window_to_u8(pixels, float(low), float(high))
        view = Image.fromarray(gray).convert("RGB")
    _draw_extents(view, lesions)
    occupied = _draw_masks(view, lesions, Path(root))
    _draw_ids(view, lesions, occupied)
    _with_legend(view, lesions).save(path, format="PNG")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
