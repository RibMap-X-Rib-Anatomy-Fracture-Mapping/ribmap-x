"""Native pixel coordinates, shared affine geometry and deterministic sampling."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler

from ribmapx.preprocessing.vindr import Source, geometry, read_image

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Sample:
    path: Path
    sha256: str
    shape: tuple[int, int]
    boxes: tuple[Box, ...]
    ignored: tuple[Box, ...]


class _VerifiedSource(Source):
    def __init__(self, sample: Sample) -> None:
        super().__init__(sample.path.parent)
        self.expected = sample.sha256

    def read(self, name: str) -> bytes:
        raw = super().read(name)
        if hashlib.sha256(raw).hexdigest() != self.expected:
            raise ValueError("Detector image digest changed")
        return raw


def _map_boxes(boxes: np.ndarray, affine: np.ndarray) -> np.ndarray:
    corners = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    out = corners @ affine[:, :2].T + affine[:, 2]
    return np.column_stack((out.min(1), out.max(1))).astype(np.float32)


def _augment(
    image: np.ndarray, boxes: np.ndarray, settings: dict
) -> tuple[np.ndarray, np.ndarray]:
    size = image.shape[0]
    rot, scale, tx, ty, contrast, brightness = (torch.rand(6) * 2 - 1).tolist()
    # Coordinates are half-open pixel edges. OpenCV warps pixel centers.
    affine = cv2.getRotationMatrix2D(
        (size / 2, size / 2),
        rot * settings["rotation_deg"],
        1 + scale * settings["scale_delta"],
    )
    affine[:, 2] += np.array([tx, ty]) * settings["translate"] * size
    moved = _map_boxes(boxes, affine)
    # Reject a crop of ANY positive or ambiguous area. Never turn it into background.
    if (moved >= 0).all() and (moved <= size).all():
        affine[:, 2] += affine[:, :2] @ np.full(2, 0.5) - 0.5
        image = cv2.warpAffine(image, affine, (size, size), flags=cv2.INTER_LINEAR)
        boxes = moved
    image = (
        image * (1 + contrast * settings["contrast"])
        + brightness * settings["brightness"]
    )
    return np.clip(image, 0, 1), boxes


def prepare(
    image: np.ndarray,
    boxes: tuple[Box, ...],
    ignored: tuple[Box, ...],
    config: dict,
    *,
    train: bool,
) -> tuple[Tensor, dict[str, Tensor], dict]:
    size = config["model"]["input_size"]
    meta = geometry(image.shape, (size, size))
    h, w = image.shape
    nh, nw = meta["resized_shape"]
    top, bottom, left, right = meta["padding"]
    low, high = np.percentile(image, (1, 99))
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("Unusable detector intensity range")
    image = np.clip((image - low) / (high - low), 0, 1).astype(np.float32)
    image = np.pad(
        cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR),
        ((top, bottom), (left, right)),
    )
    coords = np.asarray(boxes + ignored, np.float32).reshape(-1, 4)
    coords = _map_boxes(coords, np.array([[nw / w, 0, left], [0, nh / h, top]]))
    if train:
        image, coords = _augment(image, coords, config["training"])
    target = {
        "boxes": torch.from_numpy(coords[: len(boxes)]),
        "labels": torch.ones(len(boxes), dtype=torch.int64),
        "ignore_boxes": torch.from_numpy(coords[len(boxes) :]),
    }
    return torch.from_numpy(image).float().expand(3, -1, -1), target, meta


def restore(prediction: dict[str, Tensor], meta: dict) -> dict[str, Tensor]:
    """Clip to the actual film, remove pure padding hits and invert letterboxing."""
    h, w = meta["original_shape"]
    nh, nw = meta["resized_shape"]
    top, _, left, _ = meta["padding"]
    boxes = prediction["boxes"].detach().cpu().float().clone()
    scores = prediction["scores"].detach().cpu().float()
    labels = prediction["labels"].detach().cpu()
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or scores.ndim != 1
        or labels.ndim != 1
        or not (len(boxes) == len(scores) == len(labels))
        or not torch.isfinite(boxes).all()
        or not torch.isfinite(scores).all()
        or not ((scores >= 0.0) & (scores <= 1.0)).all()
        or not (boxes[:, 2:] > boxes[:, :2]).all()
        or not (labels == 1).all()
    ):
        raise ValueError("Invalid detector output")
    boxes[:, 0::2].sub_(left).mul_(w / nw).clamp_(0, w)
    boxes[:, 1::2].sub_(top).mul_(h / nh).clamp_(0, h)
    keep = (boxes[:, 2:] > boxes[:, :2]).all(1)
    return {"boxes": boxes[keep], "scores": scores[keep]}


class FractureDataset(Dataset):
    def __init__(self, samples: list[Sample], split: str, config: dict) -> None:
        if split not in ("train", "val") or not samples:
            raise ValueError("Expected nonempty detector train or val")
        self.samples, self.split, self.config = samples, split, config

    def __len__(self) -> int:
        return len(self.samples)

    def pixels(self, index: int) -> np.ndarray:
        sample = self.samples[index]
        image = read_image(_VerifiedSource(sample), sample.path.name)
        if image.shape != sample.shape:
            raise ValueError("Decoded shape differs from reviewed coordinates")
        return image

    def __getitem__(self, index: int) -> tuple[Tensor, dict, dict]:
        sample = self.samples[index]
        image, target, meta = prepare(
            self.pixels(index),
            sample.boxes,
            sample.ignored,
            self.config,
            train=self.split == "train",
        )
        meta["index"] = index
        return image, target, meta


class SyntheticDataset(FractureDataset):
    """In-memory non-medical patterns. No path or external sample can be passed."""

    def __init__(self, split: str, config: dict, stage: str) -> None:
        k = 2 if stage == "pretrain" else 0
        box = (18.0 + k, 26.0, 26.0 + k, 35.0)
        samples = [
            Sample(Path(), "", (80, 96), (box,), ((58.0, 44.0, 66.0, 52.0),)),
            Sample(Path(), "", (80, 96), (), ()),
        ]
        if split == "train":
            samples.append(
                Sample(Path(), "", (80, 96), ((35.0, 20.0, 49.0, 32.0),), ())
            )
        if config.get("synthetic") == "full":
            shape = (512, 512) if stage == "pretrain" else (1792, 2048)
            tiny = tuple(
                (x, x, x + size, x + size)
                for x, size in zip(
                    (52, 92, 140, 210, 290), (4, 8, 12, 16, 32), strict=True
                )
            )
            samples = [
                Sample(Path(), "", shape, tiny, ((90, 160, 111, 190),)),
                Sample(Path(), "", shape, (), ()),
            ]
        super().__init__(samples, split, config)

    def pixels(self, index: int) -> np.ndarray:
        sample = self.samples[index]
        image = (
            np.random.default_rng(42 + index + 100 * (self.split == "val")).random(
                sample.shape, dtype=np.float32
            )
            * 0.2
        )
        for x, y, x2, y2 in sample.boxes + sample.ignored:
            image[int(y) : int(y2), int(x) : int(x2)] += 0.6
        return image


class EpochSampler(Sampler[int]):
    """One pass over every positive, rotating through verified negatives only."""

    def __init__(self, dataset: FractureDataset, generator: torch.Generator) -> None:
        self.positive = [i for i, s in enumerate(dataset.samples) if s.boxes]
        self.negative = [i for i, s in enumerate(dataset.samples) if not s.boxes]
        limit = dataset.config["training"]["max_negatives_per_positive_image"]
        self.n = min(len(self.negative), limit * len(self.positive))
        self.generator = generator
        if not self.positive or dataset.split != "train":
            raise ValueError("Positive training images required")

    def __iter__(self) -> Iterator[int]:
        order = torch.randperm(len(self.negative), generator=self.generator).tolist()
        pool = self.positive + [self.negative[i] for i in order[: self.n]]
        for i in torch.randperm(len(pool), generator=self.generator).tolist():
            yield pool[i]

    def __len__(self) -> int:
        return len(self.positive) + self.n


def make_loader(dataset: FractureDataset, *, workers: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(dataset.config["seed"])
    sampler = EpochSampler(dataset, generator) if dataset.split == "train" else None
    return DataLoader(
        dataset,
        batch_size=None,
        sampler=sampler,
        num_workers=workers,
        generator=generator,
    )
