"""Offline smoke with actual torchvision modules and generated images."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ribmapx.detection.data import (
    EpochSampler,
    FractureDataset,
    Sample,
    SyntheticDataset,
    make_loader,
    prepare,
    restore,
)
from ribmapx.detection.model import FractureDetector, _expand_scales
from ribmapx.detection.pipeline import _recipe
from ribmapx.detection.release import load_config


def test_letterbox_keeps_subpixel_boxes_and_removes_pure_padding() -> None:
    config = _recipe("offline")
    image = np.arange(93 * 41, dtype=np.float32).reshape(93, 41)
    box = (2.25, 1.0, 3.0, 4.0)
    x, target, meta = prepare(image, (box,), (), config, train=False)
    assert x.shape == (3, 128, 128) and x.dtype == torch.float32
    assert 0 <= x.min() < x.max() <= 1
    assert target["ignore_boxes"].shape == (0, 4)
    pred = {
        "boxes": torch.cat([target["boxes"], torch.tensor([[0.0, 0.0, 2.0, 5.0]])]),
        "scores": torch.tensor([0.9, 0.8]),
        "labels": torch.ones(2, dtype=torch.int64),
    }
    restored = restore(pred, meta)
    torch.testing.assert_close(restored["boxes"], torch.tensor([box]))
    assert restored["scores"].tolist() == pytest.approx([0.9])


def test_affine_and_ignore_follow_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _recipe("offline")
    # Force dx=+3 and dy=-3 with otherwise identity transform.
    config["training"]["translate"] = 3 / 128
    monkeypatch.setattr(
        torch, "rand", lambda n: torch.tensor([0.5, 0.5, 1.0, 0.0, 0.5, 0.5])
    )
    image = np.zeros((128, 128), np.float32)
    image[20:42, 12:32] = image[50:61, 70:82] = 1
    x, t, _ = prepare(
        image, ((12, 20, 32, 42),), ((70, 50, 82, 61),), config, train=True
    )
    assert t["boxes"].tolist() == [[15, 17, 35, 39]]
    assert t["ignore_boxes"].tolist() == [[73, 47, 85, 58]]
    assert x[0, 17:39, 15:35].sum() == 440 and x[0, 47:58, 73:85].sum() == 132
    # The same displacement would clip a lesion, so roll back the whole geometry.
    x, t, _ = prepare(
        image, ((12, 0, 32, 10),), ((70, 50, 82, 61),), config, train=True
    )
    assert t["ignore_boxes"].tolist() == [[70, 50, 82, 61]]
    np.testing.assert_array_equal(x[0].numpy(), image)


def test_epoch_sampler_and_validation_keep_distinct_distributions() -> None:
    cfg = _recipe("offline")
    ds = SyntheticDataset("train", cfg, "finetune")
    ds.samples.extend([ds.samples[1]] * 20)
    order = list(make_loader(ds).sampler)
    assert len(set(order)) == len(order) == 8 and {0, 2}.issubset(order)
    assert order == list(make_loader(ds).sampler)
    val = SyntheticDataset("val", cfg, "finetune")
    assert [m["index"] for _, _, m in make_loader(val)] == [0, 1]
    with pytest.raises(ValueError):
        EpochSampler(val, torch.Generator())
    with pytest.raises(ValueError):
        FractureDataset(ds.samples, "test", cfg)


def test_native_detector_and_ambiguous_sampling() -> None:
    torch.manual_seed(42)
    config = _recipe("offline")
    model = FractureDetector(config, pretrained=False).train()
    net = model.network
    assert net.rpn.anchor_generator.sizes[0] == (4, 8, 12, 16, 32)
    assert net.rpn.head.cls_logits.out_channels == 15
    assert net.roi_heads.box_predictor.cls_score.out_features == 2
    assert not net.backbone.body.conv1.weight.requires_grad
    assert all(not m.training for m in net.modules() if isinstance(m, nn.BatchNorm2d))
    pos, ignore, bg = torch.tensor(
        [[12.0, 12.0, 22.0, 22.0], [30.0, 30.0, 40.0, 40.0], [70.0, 70.0, 78.0, 78.0]]
    )
    targets = [
        {
            "boxes": pos[None],
            "ignore_boxes": torch.stack([pos, ignore]),
            "labels": torch.tensor([1]),
        }
    ]
    candidates = torch.stack([pos, ignore, bg])
    labels, _ = net.rpn.assign_targets_to_anchors([candidates], targets)
    assert labels[0].tolist() == [1, -1, 0]
    proposals, _, ys, _ = net.roi_heads.select_training_samples([candidates], targets)
    assert (proposals[0] == ignore).all(1).sum() == 0
    assert sorted(ys[0].tolist()) == [0, 1, 1]
    image, t, _ = SyntheticDataset("train", config, "pretrain")[0]
    losses = model([image], [t])
    assert set(losses) == {
        "loss_objectness",
        "loss_rpn_box_reg",
        "loss_box_reg",
        "loss_classifier",
    }
    sum(losses.values()).backward()
    assert torch.isfinite(net.rpn.head.cls_logits.weight.grad).all()
    with torch.no_grad():
        pred = model.eval()([image])[0]
    assert pred["boxes"].shape[1] == 4 and (pred["labels"] == 1).all()
    with pytest.raises(ValueError):
        model([torch.zeros(3, 512, 512)])


def test_anchor_expansion_preserves_regression_order() -> None:
    layer = nn.Conv2d(4, 12, 1)
    expanded = _expand_scales(layer, 4, 2)
    for a, b in zip(layer.parameters(), expanded.parameters(), strict=True):
        torch.testing.assert_close(b.view(3, 2, -1)[:, 0], a.view(3, -1))
        torch.testing.assert_close(b.view(3, 2, -1)[:, 1], a.view(3, -1))


def test_bounded_dataset_verifies_inputs(tmp_path: Path) -> None:
    bad = tmp_path / "film.dcm"
    bad.write_bytes(b"wrong image")
    ds = FractureDataset(
        [Sample(bad, "0" * 64, (512, 512), (), ())], "val", load_config()
    )
    with pytest.raises(ValueError, match="digest"):
        ds[0]
