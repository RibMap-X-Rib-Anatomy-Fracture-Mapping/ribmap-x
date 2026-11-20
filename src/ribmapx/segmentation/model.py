"""SEG-S0's U-Net++/EfficientNet-B0, following the VinDr-RibCXR authors.

Upstream: vinbigdata-medical/MIDL2021-VinDr-RibCXR, model_zoo.py,
commit 6bf79f19e3f56f7d3a77c7b90bf6c0af107774bc, branch unet++(b0).
The head produces independent rib logits; sigmoid belongs to evaluation.
"""

from collections.abc import Mapping
from typing import Any

import segmentation_models_pytorch as smp
from torch import nn

RIB_LABELS = tuple(f"{side}{index}" for side in ("R", "L") for index in range(1, 11))


def build_model(config: Mapping[str, Any], *, pretrained: bool = True) -> nn.Module:
    """Build the locked S0 architecture, downloading ImageNet weights if needed.

    ``pretrained=False`` explicitly disables the download for offline architecture
    checks or construction immediately before loading a complete checkpoint. It
    is not the initialization for a new S0 experiment. Download failures propagate;
    there is no silent fallback to random encoder weights.
    """
    settings = config["model"]
    required = {
        "architecture": "unetplusplus",
        "encoder": "efficientnet-b0",
        "encoder_weights": "imagenet",
        "in_channels": 3,
        "out_channels": 20,
        "output": "logits",
        "activation_for_inference": "sigmoid",
        "drr_pretraining": False,
    }
    for name, expected in required.items():
        if settings.get(name) != expected:
            raise ValueError(f"SEG-S0 requires model.{name}={expected!r}")
    if tuple(config["data"]["label_order"]) != RIB_LABELS:
        raise ValueError("SEG-S0 requires channels ordered R1–R10, L1–L10")

    return smp.UnetPlusPlus(
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=len(RIB_LABELS),
        activation=None,
    )
