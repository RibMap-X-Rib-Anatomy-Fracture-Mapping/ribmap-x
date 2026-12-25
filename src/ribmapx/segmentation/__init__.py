"""Segmentation models and lazily loaded training routines for RibMap-X."""

from __future__ import annotations

from typing import Any

from ribmapx.segmentation.model import build_model

_TRAINING_EXPORTS = frozenset({"MaskedBCESoftDiceLoss", "Trainer", "seed_everything"})


def __getattr__(name: str) -> Any:
    if name in _TRAINING_EXPORTS:
        from ribmapx.segmentation import trainer

        return getattr(trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MaskedBCESoftDiceLoss",
    "Trainer",
    "build_model",
    "seed_everything",
]
