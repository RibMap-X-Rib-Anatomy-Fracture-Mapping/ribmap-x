"""Bounded local inspection; run from repository root after pip install -e ."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ribmapx.preprocessing.vindr import (
    Source,
    VinDrDataset,
    freeze_manifest,
    load_annotations,
    load_config,
    make_manifest,
    save_overlay,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images", required=True, help="Data.zip or extracted image root"
    )
    parser.add_argument(
        "--annotations",
        required=True,
        help="Annotations.zip or extracted annotation root",
    )
    parser.add_argument(
        "--train-json", default="Annotations/train/Vindr_RibCXR_train_mask.json"
    )
    parser.add_argument(
        "--holdout-json", default="Annotations/test/Vindr_RibCXR_val_mask.json"
    )
    parser.add_argument("--config", default="configs/segmentation/s0.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument(
        "--groups", help="Local verified image-ID -> patient/case-ID JSON map"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="Number of train images decoded; default 3, maximum 10",
    )
    parser.add_argument("--output", default="outputs/task1_inspection")
    args = parser.parse_args()
    if not 0 <= args.samples <= 10:
        parser.error("--samples must be between 0 and 10; no implicit full pixel scan")
    config = load_config(args.config)
    images, annotations = Source(args.images), Source(args.annotations)
    train, th = load_annotations(annotations, args.train_json)
    holdout, hh = load_annotations(annotations, args.holdout_json)
    groups = (
        json.loads(Path(args.groups).read_text(encoding="utf-8"))
        if args.groups
        else None
    )
    # Path lookups only. No holdout image bytes are read.
    for data in (train, holdout):
        for name in data["img"].values():
            images.image_name(name)
    hashes = {"train": th, "holdout": hh}
    manifest = make_manifest(train, holdout, hashes, config, groups)
    manifest_path = (
        args.manifest or config["data"]["internal_validation"]["frozen_split_manifest"]
    )
    freeze_manifest(manifest_path, manifest)
    dataset = VinDrDataset(
        images,
        train,
        holdout,
        manifest,
        hashes,
        config,
        "train",
        groups=groups,
        augment=False,
    )
    augmented = VinDrDataset(
        images,
        train,
        holdout,
        manifest,
        hashes,
        config,
        "train",
        groups=groups,
        augment=True,
    )
    count = min(args.samples, len(dataset))
    indices = [round(i * (len(dataset) - 1) / max(1, count - 1)) for i in range(count)]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "counts": {k: len(v) for k, v in manifest["partitions"].items()},
        "split_sha256": manifest["sha256"],
        "grouping": manifest["grouping"],
        "scope": "All annotation path references; sampled train pixels only. No full image hash/integrity audit. Each selected image is decoded twice for before/after augmentation.",
        "sample_count": count,
        "samples": [],
    }
    torch.manual_seed(42)
    for number, index in enumerate(indices, 1):
        sample = dataset[index]
        save_overlay(sample, output / f"sample_{number}_input.png", config)
        changed = augmented[index]
        save_overlay(changed, output / f"sample_{number}_augmented.png", config)
        report["samples"].append(
            {
                "sample": number,
                "original_shape": sample["metadata"]["original_shape"],
                "valid_ribs": int(sample["valid_channels"].sum()),
                "issues": sample["metadata"]["issues"],
                "image_shape": list(sample["image"].shape),
                "mask_shape": list(sample["masks"].shape),
            }
        )
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
