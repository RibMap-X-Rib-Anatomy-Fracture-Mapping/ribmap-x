"""Bounded VinDr I/O, frozen splits and S0 transforms (no holdout in fit).

Reference: vinbigdata-medical/MIDL2021-VinDr-RibCXR, multi_rib_dataset.py.
Polygon coordinates are truncated toward zero as in the reference. OpenCV
clips rasterization to the canvas; out-of-bounds vertices remain QA warnings.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

LABELS = tuple(f"{side}{i}" for side in "RL" for i in range(1, 11))
MAX_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 32_000_000


def _safe_name(name: str) -> str:
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in name:
        raise ValueError("Unsafe relative dataset path")
    return path.as_posix()


class Source:
    """A directory or ZIP; ZIP handles are opened per read, safe across workers."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.zipped = self.path.is_file() and self.path.suffix.lower() == ".zip"
        if self.zipped:
            with zipfile.ZipFile(self.path) as archive:
                infos = [i for i in archive.infolist() if not i.is_dir()]
                self.members = {_safe_name(i.filename): i.file_size for i in infos}
                if len(self.members) != len(infos):
                    raise ValueError("Duplicate archive members")
        elif self.path.is_dir():
            self.members = {}
        else:
            raise FileNotFoundError(self.path)

    def read(self, name: str) -> bytes:
        name = _safe_name(name)
        if self.zipped:
            if self.members[name] > MAX_BYTES:
                raise ValueError("Member exceeds read limit")
            with zipfile.ZipFile(self.path) as archive:
                return archive.read(name)
        target = (self.path / name).resolve()
        if not target.is_relative_to(self.path):
            raise ValueError("Path escapes dataset root")
        if target.stat().st_size > MAX_BYTES:
            raise ValueError("File exceeds read limit")
        return target.read_bytes()

    def exists(self, name: str) -> bool:
        name = _safe_name(name)
        if self.zipped:
            return name in self.members
        target = (self.path / name).resolve()
        return target.is_relative_to(self.path) and target.is_file()

    def image_name(self, annotated_path: str) -> str:
        path = _safe_name(annotated_path)
        parts = PurePosixPath(path).parts
        # Explicit aliases for the author's JSON and distributed archive.
        tail = "/".join(parts[1:]) if parts[0].lower() == "data" else path
        candidates = list(dict.fromkeys([path, tail, f"Data/{tail}", f"data/{tail}"]))
        matches = [p for p in candidates if self.exists(p)]
        if not self.zipped:
            # Case-insensitive filesystems may resolve Data/data to one inode.
            unique = {}
            for candidate in matches:
                info = (self.path / candidate).stat()
                unique[(info.st_dev, info.st_ino)] = candidate
            matches = list(unique.values())
        if len(matches) != 1:
            raise ValueError("Image path missing or ambiguous")
        return matches[0]


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def load_annotations(source: Source, name: str) -> tuple[dict, str]:
    raw = source.read(name)
    data = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(data, dict) or set(data) != {"img", *LABELS}:
        raise ValueError("Expected img and exactly 20 rib fields")
    if not all(isinstance(v, dict) for v in data.values()):
        raise ValueError("Expected indexed JSON objects")
    keys = set(data["img"])
    if not keys or any(set(v) != keys for v in data.values()):
        raise ValueError("Inconsistent annotation indices")
    paths = [_safe_name(p) for p in data["img"].values()]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate image paths")
    ids = [PurePosixPath(p).stem for p in paths]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image IDs")
    return data, hashlib.sha256(raw).hexdigest()


def read_image(source: Source, name: str) -> np.ndarray:
    raw = source.read(name)
    if Path(name).suffix.lower() in {".dcm", ".dicom"}:
        import pydicom

        ds = pydicom.dcmread(io.BytesIO(raw))
        image = dicom_pixels(ds)
    else:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width * im.height > MAX_PIXELS:
                raise ValueError("Image exceeds pixel limit")
            if im.mode == "RGBA" and im.getchannel("A").getextrema() != (255, 255):
                raise ValueError("Non-opaque RGBA requires explicit handling")
            image = np.asarray(
                im if im.mode in {"I", "I;16", "F", "L"} else im.convert("L"),
                dtype=np.float32,
            )
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected finite grayscale image")
    return image


def dicom_pixels(ds: Any) -> np.ndarray:
    """Shared training and viewer modality transform, before percentile scaling."""
    from pydicom.pixels import apply_modality_lut

    if (
        int(ds.get("NumberOfFrames", 1)) != 1
        or ds.get("PhotometricInterpretation") not in {"MONOCHROME1", "MONOCHROME2"}
        or "PerFrameFunctionalGroupsSequence" in ds
        or "SharedFunctionalGroupsSequence" in ds
    ):
        raise ValueError("Only single-frame monochrome DICOM is supported")
    if int(ds.Rows) * int(ds.Columns) > MAX_PIXELS:
        raise ValueError("Image exceeds pixel limit")
    image = np.asarray(apply_modality_lut(ds.pixel_array, ds), dtype=np.float32)
    # S0 uses percentile scaling, not an additional clinical VOI window.
    if ds.PhotometricInterpretation == "MONOCHROME1":
        image = image.max() + image.min() - image
    return image


def rasterize(
    data: dict, key: str, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict]]:
    h, w = shape
    masks = np.zeros((20, h, w), dtype=np.uint8)
    valid = np.zeros(20, dtype=bool)
    statuses = ["unverified"] * 20
    issues: list[dict] = []
    for c, label in enumerate(LABELS):
        points = data[label][key]
        if points is None or points == "None" or points == []:
            issues.append({"label": label, "reason": "missing"})
            continue
        try:
            if not isinstance(points, list) or len(points) < 3:
                raise ValueError
            xy = np.array([[p["x"], p["y"]] for p in points], dtype=np.float64)
            if not np.isfinite(xy).all() or (np.abs(xy) > 1_000_000).any():
                raise ValueError
            vertices = xy.astype(np.int32)
            if len(np.unique(vertices, axis=0)) < 3 or cv2.contourArea(vertices) == 0:
                raise ValueError
        except (ValueError, TypeError, KeyError, OverflowError):
            issues.append({"label": label, "reason": "invalid_polygon"})
            continue
        outside = (xy[:, 0] < 0) | (xy[:, 0] >= w) | (xy[:, 1] < 0) | (xy[:, 1] >= h)
        if outside.any():
            issues.append(
                {
                    "label": label,
                    "reason": "outside_canvas",
                    "points": int(outside.sum()),
                }
            )
        cv2.fillPoly(masks[c], [vertices], 1)
        if masks[c].any():
            valid[c] = True
            statuses[c] = "positive"
        else:
            issues.append({"label": label, "reason": "empty_raster"})
    return masks, valid, statuses, issues


def load_config(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if tuple(config["data"]["label_order"]) != LABELS:
        raise ValueError("Unexpected label order")
    if (
        config["training"]["augmentations"]["horizontal_flip"]
        or config["training"]["augmentations"]["vertical_flip"]
    ):
        raise ValueError("S0 disallows flips")
    return config


def geometry(shape: tuple[int, int], target: Sequence[int]) -> dict:
    h, w = shape
    th, tw = target
    scale = min(th / h, tw / w)
    nh, nw = max(1, min(th, round(h * scale))), max(1, min(tw, round(w * scale)))
    top, left = (th - nh) // 2, (tw - nw) // 2
    return {
        "original_shape": (h, w),
        "resized_shape": (nh, nw),
        "padding": (top, th - nh - top, left, tw - nw - left),
    }


def prepare_grayscale(image: np.ndarray, config: dict) -> tuple[np.ndarray, dict]:
    """Return the locked P1/P99 letterboxed image and exact resize geometry."""
    p = config["preprocessing"]
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected finite 2D image")
    lo, hi = np.percentile(image, p["intensity_clip_percentiles"])
    image = np.clip((image - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(image)
    meta = geometry(image.shape, p["input_size"])
    nh, nw = meta["resized_shape"]
    top, bottom, left, right = meta["padding"]
    image = np.pad(
        cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR),
        ((top, bottom), (left, right)),
    )
    return image, meta


def image_tensor(image: np.ndarray, config: dict) -> torch.Tensor:
    """Normalize the padded grayscale image after any training augmentation."""
    p = config["preprocessing"]
    image = np.repeat(image[None], 3, axis=0)
    mean = np.asarray(p["imagenet_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(p["imagenet_std"], dtype=np.float32)[:, None, None]
    return torch.from_numpy(((image - mean) / std).astype(np.float32))


def preprocess(
    image: np.ndarray, masks: np.ndarray, config: dict, augment: bool = False
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if masks.shape != (20, *image.shape) or not np.isin(masks, [0, 1]).all():
        raise ValueError("Expected 20 aligned binary masks")
    image, meta = prepare_grayscale(image, config)
    nh, nw = meta["resized_shape"]
    top, bottom, left, right = meta["padding"]
    masks = np.stack(
        [
            np.pad(
                np.asarray(
                    Image.fromarray(m).resize((nw, nh), Image.Resampling.NEAREST)
                ),
                ((top, bottom), (left, right)),
            )
            for m in masks
        ]
    )
    if augment:
        a = config["training"]["augmentations"]
        h, w = image.shape
        angle = float(torch.empty(()).uniform_(*a["rotation_degrees"]))
        scale = float(torch.empty(()).uniform_(*a["scale"]))
        tx, ty = [
            float(torch.empty(()).uniform_(*a["translation_fraction"]))
            for _ in range(2)
        ]
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
        matrix[:, 2] += (tx * w, ty * h)
        image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR)
        masks = np.stack(
            [cv2.warpAffine(m, matrix, (w, h), flags=cv2.INTER_NEAREST) for m in masks]
        )
        brightness = float(torch.empty(()).uniform_(*a["brightness_fraction"]))
        contrast = float(torch.empty(()).uniform_(*a["contrast_fraction"]))
        image = np.clip(image * (1 + contrast) + brightness, 0, 1)
        meta["augmentation_matrix"] = matrix.tolist()
        meta["brightness"] = brightness
        meta["contrast"] = contrast
    return (
        image_tensor(image, config),
        torch.from_numpy(masks.astype(np.float32)),
        meta,
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()


def make_manifest(
    train: dict,
    holdout: dict,
    hashes: dict,
    config: dict,
    groups: Mapping[str, str] | None = None,
) -> dict:
    def records(data: dict) -> dict:
        return {
            PurePosixPath(p).stem: {"key": k, "path": p} for k, p in data["img"].items()
        }

    tr, te = records(train), records(holdout)
    d = config["data"]
    if len(tr) != d["official_train_count"] or len(te) != d["official_holdout_count"]:
        raise ValueError("Official counts do not match configuration")
    if set(tr) & set(te):
        raise ValueError("Official train/holdout IDs overlap")
    split = d["internal_validation"]
    if groups is not None:
        if set(groups) != set(tr) | set(te) or any(
            not isinstance(v, str) or not v for v in groups.values()
        ):
            raise ValueError("Verified group map must cover all official images")
        if {groups[k] for k in tr} & {groups[k] for k in te}:
            raise ValueError("Patient/case leakage into official holdout")
    group_map = dict(groups) if groups is not None else {k: k for k in tr | te}
    units = sorted({group_map[k] for k in tr})
    random.Random(split["seed"]).shuffle(units)
    n = math.ceil(len(units) * split["fraction"])
    if not 0 < n < len(units):
        raise ValueError("Not enough independent groups to split")
    val_groups = set(units[:n])
    partitions = {
        "train": sorted(k for k in tr if group_map[k] not in val_groups),
        "val": sorted(k for k in tr if group_map[k] in val_groups),
        "test": sorted(te),
    }
    body = {
        "version": 1,
        "seed": split["seed"],
        "validation_fraction": split["fraction"],
        "grouping": "verified_patient_or_case"
        if groups is not None
        else "image_id_only_patient_identity_unavailable",
        "group_map_sha256": _digest(group_map),
        "annotation_sha256": hashes,
        "records": tr | te,
        "partitions": partitions,
        "label_order": list(LABELS),
        "selection_rule": "sorted groups, Python Random(seed).shuffle, ceil(fraction * group_count)",
    }
    return {**body, "sha256": _digest(body)}


def freeze_manifest(path: str | Path, expected: dict) -> dict:
    path = Path(path)
    if path.exists():
        actual = json.loads(path.read_text(encoding="utf-8"))
        if actual != expected:
            raise ValueError(
                "Frozen split differs from sources/config; refusing overwrite"
            )
        return actual
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(expected, file, indent=2)
    return expected


def validate_manifest(
    manifest: dict,
    train: dict,
    holdout: dict,
    hashes: dict,
    config: dict,
    groups: Mapping[str, str] | None = None,
) -> None:
    if manifest != make_manifest(train, holdout, hashes, config, groups):
        raise ValueError("Manifest integrity/source/split mismatch")


class VinDrDataset(Dataset):
    def __init__(
        self,
        image_source: Source,
        train: dict,
        holdout: dict,
        manifest: dict,
        hashes: dict,
        config: dict,
        split: str,
        *,
        groups: Mapping[str, str] | None = None,
        augment: bool | None = None,
        allow_holdout: bool = False,
    ):
        validate_manifest(manifest, train, holdout, hashes, config, groups)
        if split not in {"train", "val", "test"}:
            raise ValueError("Unknown split")
        if split == "test" and not allow_holdout:
            raise ValueError("Holdout requires explicit final-evaluation opt-in")
        self.augment = split == "train" if augment is None else augment
        if self.augment and split != "train":
            raise ValueError("Only train may be augmented")
        self.source, self.config, self.split = image_source, config, split
        self.data = holdout if split == "test" else train
        self.records = manifest["records"]
        self.ids = manifest["partitions"][split]
        self.split_hash = manifest["sha256"]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        image_id = self.ids[index]
        record = self.records[image_id]
        image = read_image(self.source, self.source.image_name(record["path"]))
        masks, valid, statuses, issues = rasterize(
            self.data, record["key"], image.shape
        )
        image_tensor, mask_tensor, meta = preprocess(
            image, masks, self.config, self.augment
        )
        meta.update(
            {
                "image_id": image_id,
                "split": self.split,
                "label_status": statuses,
                "issues": issues,
                "split_sha256": self.split_hash,
            }
        )
        return {
            "image": image_tensor,
            "masks": mask_tensor,
            "valid_channels": torch.from_numpy(valid),
            "split": self.split,
            "metadata": meta,
        }


def collate_vindr(samples: list[dict]) -> dict:
    return {
        **{
            key: torch.stack([s[key] for s in samples])
            for key in ("image", "masks", "valid_channels")
        },
        "split": [s["split"] for s in samples],
        "metadata": [s["metadata"] for s in samples],
    }


def seed_worker(worker_id: int) -> None:
    """Use with a seeded DataLoader generator; num_workers=0 also needs torch.manual_seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def save_overlay(sample: dict, path: str | Path, config: dict) -> None:
    """Local QA: normalized input restored to [0,1], with named rib outlines."""
    p = config["preprocessing"]
    image = (
        sample["image"].numpy() * np.array(p["imagenet_std"])[:, None, None]
        + np.array(p["imagenet_mean"])[:, None, None]
    )
    base = np.uint8(np.clip(image.transpose(1, 2, 0), 0, 1) * 255)
    outline = base.copy()
    masks = sample["masks"].numpy().astype(np.uint8)
    for c, mask in enumerate(masks):
        if mask.any():
            color = tuple(
                int(v)
                for v in cv2.cvtColor(
                    np.uint8([[[c * 9, 210, 255]]]), cv2.COLOR_HSV2RGB
                )[0, 0]
            )
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(outline, contours, -1, color, 1)
    canvas = Image.fromarray(np.concatenate([base, outline], axis=1))
    draw = ImageDraw.Draw(canvas)
    for c, mask in enumerate(masks):
        yy, xx = np.where(mask)
        if len(xx):
            x, y = int(np.median(xx)) + base.shape[1], int(np.median(yy))
            draw.text(
                (x, y), LABELS[c], fill="white", stroke_width=1, stroke_fill="black"
            )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
