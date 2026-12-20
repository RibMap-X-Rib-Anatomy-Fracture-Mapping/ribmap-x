"""Independent single-foreground-class Faster R-CNN with ambiguous-region protection."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import Tensor, nn
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.rpn import RegionProposalNetwork
from torchvision.ops import box_iou


def _anchor_iou(gt: Tensor, anchors: Tensor) -> Tensor:
    """Bound broadcast intermediates while keeping global best-per-GT matching."""
    width = max(1, 4_194_304 // max(len(gt), 1))
    if len(anchors) <= width:
        return box_iou(gt, anchors)
    result = gt.new_empty((len(gt), len(anchors)), dtype=torch.float32)
    for start in range(0, len(anchors), width):
        result[:, start : start + width] = box_iou(gt, anchors[start : start + width])
    return result


def ignored_candidates(boxes: Tensor, regions: Tensor) -> Tensor:
    """Center inside an ambiguous region or ≥50% of the candidate covered.

    Iterate over the (few) regions to bound memory for dense P2 anchors.
    """
    ignored = boxes.new_zeros(len(boxes), dtype=torch.bool)
    if regions.numel():
        boxes, regions = boxes.float(), regions.float()
        lo, hi = boxes[:, :2], boxes[:, 2:]
        center = (lo + hi) / 2
        area = (hi - lo).prod(1)
        for region in regions:
            left, right = region[:2], region[2:]
            inside = ((left <= center) & (center < right)).all(1)
            extent = (torch.minimum(hi, right) - torch.maximum(lo, left)).clamp_min(0)
            ignored |= inside | (extent.prod(1) >= 0.5 * area)
    return ignored


def _protect(labels: list[Tensor], boxes: list[Tensor], targets: list[dict]) -> None:
    for y, b, t in zip(labels, boxes, targets, strict=True):
        if t["ignore_boxes"].numel():
            y[(y == 0) & ignored_candidates(b, t["ignore_boxes"])] = -1


class ReviewedRPN(RegionProposalNetwork):
    def assign_targets_to_anchors(
        self, anchors: list[Tensor], targets: list[dict]
    ) -> tuple[list[Tensor], list[Tensor]]:
        labels, matches = super().assign_targets_to_anchors(anchors, targets)
        _protect(labels, anchors, targets)
        return labels, matches


class ReviewedRoIHeads(RoIHeads):
    def select_training_samples(
        self, proposals: list[Tensor], targets: list[dict]
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor], tuple[Tensor, ...]]:
        # Torchvision's default sampler has no ignore-region input. Apply -1
        # after matching (including GT proposals) and before subsampling.
        self.check_targets(targets)
        gt = [t["boxes"].to(p) for p, t in zip(proposals, targets, strict=True)]
        proposals = self.add_gt_proposals(proposals, gt)
        matched, labels = self.assign_targets_to_proposals(
            proposals, gt, [t["labels"] for t in targets]
        )
        _protect(labels, proposals, targets)
        boxes = []
        for i, keep in enumerate(self.subsample(labels)):
            proposals[i] = proposals[i][keep]
            matched[i] = matched[i][keep]
            labels[i] = labels[i][keep]
            candidates = gt[i] if len(gt[i]) else gt[i].new_zeros((1, 4))
            boxes.append(candidates[matched[i]])
        return proposals, matched, labels, self.box_coder.encode(boxes, proposals)


def _expand_scales(layer: nn.Conv2d, group: int, scales: int) -> nn.Conv2d:
    """Duplicate COCO logits/deltas in torchvision ratio-major, then size order."""
    expanded = nn.Conv2d(layer.in_channels, scales * layer.out_channels, 1)
    with torch.no_grad():
        for old, new in zip(layer.parameters(), expanded.parameters(), strict=True):
            new.copy_(
                old.unflatten(0, (-1, group))
                .repeat_interleave(scales, dim=0)
                .flatten(0, 1)
            )
    return expanded


def coco_weights(expected: str) -> Path:
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=expected)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Wrong COCO_V1 weight checksum")
    return path


class FractureDetector(nn.Module):
    """Square [3,S,S] images in [0,1]. The detector normalizes exactly once."""

    def __init__(self, config: dict, *, pretrained: bool = True) -> None:
        super().__init__()
        c = config["model"]
        self.size = c["input_size"]
        model = fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None, min_size=self.size, max_size=self.size
        )
        if pretrained:
            source = coco_weights(c["weights_sha256"])
            model.load_state_dict(
                torch.load(source, map_location="cpu", weights_only=True)
            )
        for name, param in model.backbone.body.named_parameters():
            param.requires_grad_(name.split(".")[0] in c["trainable_resnet_stages"])

        anchor_generator = AnchorGenerator(
            tuple(tuple(s) for s in c["anchor_sizes"]),
            (tuple(c["aspect_ratios"]),) * len(c["anchor_sizes"]),
        )
        head = model.rpn.head
        scales = len(c["anchor_sizes"][0])
        head.cls_logits = _expand_scales(head.cls_logits, 1, scales)
        head.bbox_pred = _expand_scales(head.bbox_pred, 4, scales)
        model.rpn = ReviewedRPN(
            anchor_generator,
            head,
            fg_iou_thresh=0.7,
            bg_iou_thresh=0.3,
            batch_size_per_image=256,
            positive_fraction=0.5,
            pre_nms_top_n=dict.fromkeys(("training", "testing"), c["rpn_pre_nms"]),
            post_nms_top_n=dict.fromkeys(("training", "testing"), c["rpn_post_nms"]),
            nms_thresh=c["rpn_nms"],
        )
        model.rpn.box_similarity = _anchor_iou
        roi = model.roi_heads
        model.roi_heads = ReviewedRoIHeads(
            roi.box_roi_pool,
            roi.box_head,
            FastRCNNPredictor(roi.box_predictor.cls_score.in_features, 2),
            fg_iou_thresh=0.5,
            bg_iou_thresh=0.5,
            batch_size_per_image=512,
            positive_fraction=0.25,
            bbox_reg_weights=None,
            score_thresh=c["score_floor"],
            nms_thresh=c["box_nms"],
            detections_per_img=c["max_detections"],
        )
        self.network = model
        self.train()

    def train(self, mode: bool = True) -> FractureDetector:
        super().train(mode)
        # Accumulation does not increase the number of examples seen by BatchNorm.
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def forward(
        self, images: list[Tensor], targets: list[dict] | None = None
    ) -> dict[str, Tensor] | list[dict[str, Tensor]]:
        # Torchvision resizes boxes but does not know about ignore_boxes.
        if any(tuple(x.shape) != (3, self.size, self.size) for x in images):
            raise ValueError("Expected already letterboxed detector inputs")
        return self.network(images, targets)
