"""Geometric prior only. No images, learned proposals or medical endpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torchvision.models.detection.anchor_utils import AnchorGenerator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.detection.release import load_config


def coverage(sizes: list, ratios: list, side: int) -> dict:
    """Max IoU before regression, for square GT at every integer grid phase.

    All strides divide 64. By symmetry a nearest grid point maximizes the
    intersection at each level, far from the image boundary.
    """
    generator = AnchorGenerator(tuple(tuple(s) for s in sizes), (tuple(ratios),) * 5)
    phases = torch.arange(64).float()
    xy = torch.cartesian_prod(phases, phases)
    best = torch.zeros(len(xy))
    for stride, anchors in zip((4, 8, 16, 32, 64), generator.cell_anchors, strict=True):
        delta = (xy - (xy / stride).round() * stride)[:, None, :]
        extent = torch.minimum(delta + side / 2, anchors[:, 2:]) - torch.maximum(
            delta - side / 2, anchors[:, :2]
        )
        overlap = extent.clamp_min(0).prod(2)
        area = (anchors[:, 2:] - anchors[:, :2]).prod(1)
        best = torch.maximum(best, (overlap / (side**2 + area - overlap)).amax(1))
    return {
        str(iou): round(float((best >= iou).float().mean()), 6) for iou in (0.5, 0.7)
    }


if __name__ == "__main__":
    model = load_config()["model"]
    print(
        json.dumps(
            {
                name: {
                    side: coverage(sizes, model["aspect_ratios"], side)
                    for side in [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256]
                }
                for name, sizes in (
                    ("torchvision", [[32], [64], [128], [256], [512]]),
                    ("frac03", model["anchor_sizes"]),
                )
            },
            indent=2,
        )
    )
