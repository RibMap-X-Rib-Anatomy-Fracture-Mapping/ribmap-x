"""Offline checks of the real S0 architecture; no external weights required."""

from pathlib import Path

import pytest
import torch
import yaml

from ribmapx.segmentation.model import build_model


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[2] / "configs/segmentation/s0.yaml"
    return yaml.safe_load(path.read_text())


def test_real_unetplusplus_logits_and_backward(config):
    torch.manual_seed(7)
    model = build_model(config, pretrained=False).eval()
    image = torch.randn(1, 3, 64, 64, requires_grad=True)
    logits = model(image)
    assert logits.shape == (1, 20, 64, 64)
    target = torch.zeros_like(logits)
    target[:, :2, 12:40, 8:32] = 1  # Two overlapping ribs remain independent.
    torch.nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
    assert torch.isfinite(image.grad).all()
    assert image.grad.abs().sum() > 0
    encoder_gradient = next(model.encoder.parameters()).grad
    assert encoder_gradient is not None
    assert torch.isfinite(encoder_gradient).all()
    assert encoder_gradient.abs().sum() > 0

    # A negative head response must stay negative, not be sigmoid/softmax output.
    head = model.segmentation_head[0]
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(-2)
        output = model(image.detach())
    torch.testing.assert_close(output, torch.full_like(output, -2))


def test_rejects_reversed_rib_identity(config):
    config["data"]["label_order"].reverse()
    with pytest.raises(ValueError, match="channels ordered"):
        build_model(config, pretrained=False)


@pytest.mark.parametrize(
    ("key", "value"),
    [("out_channels", 1), ("output", "probabilities"), ("drr_pretraining", True)],
)
def test_rejects_incompatible_s0_model_contract(config, key, value):
    config["model"][key] = value
    with pytest.raises(ValueError, match=key):
        build_model(config, pretrained=False)
