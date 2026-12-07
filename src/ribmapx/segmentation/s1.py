"""Protocol-v1.1 S1 orchestration: ImageNet -> DRR best -> real fine-tuning.

Only trusted, local Trainer checkpoints are accepted. Stage transitions transfer
all model weights, never optimizer state. Resume is same-directory and full-state.
Synthetic smoke runs are explicitly separate from scientific production runs.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import io
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from ribmapx.drr.dataset import DRRSegmentationDataset
from ribmapx.drr.renderer import load_drr_camera_config
from ribmapx.evaluation.metrics import ValidationDiceAccumulator
from ribmapx.preprocessing.vindr import (
    LABELS,
    Source,
    VinDrDataset,
    collate_vindr,
    load_annotations,
    preprocess,
    seed_worker,
)
from ribmapx.segmentation.model import build_model
from ribmapx.segmentation.trainer import Trainer, seed_everything

__all__ = ["load_stage_configs", "run_pipeline"]

_REPO = Path(__file__).resolve().parents[3]
_REAL_SPLIT_SHA256 = "e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6"
_DRR_MANIFEST_SHA256 = (
    "1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b"
)
_CAMERA_SHA256 = "b1c5a7bc029d69f156d9a4b1d0a2613e9d27f43d88b7a2d1d08356b2911452a6"


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")
    return value


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Metadata must be a mapping: {path}")
    return value


def _atomic_text(path: Path, content: str) -> None:
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as output:
            temporary = output.name
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _save_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def _resolve_repo_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute() or path.exists():
        return path.resolve()
    candidate = (_REPO / path).resolve()
    return candidate if candidate.exists() else path.resolve()


def _config_paths(config_path: Path) -> tuple[dict, dict[str, Path]]:
    orchestration = _read_yaml(config_path)
    experiment = orchestration.get("experiment", {})
    if (
        experiment.get("id") != "SEG-S1"
        or experiment.get("protocol_version") != "1.1"
        or experiment.get("seeds") != [42]
    ):
        raise ValueError("S1 orchestration requires SEG-S1, protocol 1.1, seeds [42]")
    paths = {}
    for key in ("s0_config", "pretrain_config", "finetune_config"):
        link = orchestration.get(key)
        if not isinstance(link, str) or not link:
            raise ValueError(f"Missing stage configuration link: {key}")
        paths[key] = (_REPO / link).resolve()
    return orchestration, paths


def load_stage_configs(config_path: str | Path) -> tuple[dict, dict]:
    """Read linked configs and reject production protocol/parity drift.

    Config links are repository-relative (absolute links also work). Smoke
    overrides are applied only by ``run_pipeline``, after production validation.
    """
    _, paths = _config_paths(Path(config_path))
    baseline, pretrain, finetune = (
        _read_yaml(paths[key])
        for key in ("s0_config", "pretrain_config", "finetune_config")
    )
    expected_model = {
        "architecture": "unetplusplus",
        "encoder": "efficientnet-b0",
        "encoder_weights": "imagenet",
        "in_channels": 3,
        "out_channels": 20,
        "output": "logits",
        "activation_for_inference": "sigmoid",
        "threshold": 0.5,
    }
    for config, identifier, epochs, lr, patience in (
        (baseline, "SEG-S0", 100, 1e-4, 20),
        (pretrain, "SEG-S1-PRETRAIN", 60, 3e-4, 12),
        (finetune, "SEG-S1", 100, 1e-4, 20),
    ):
        experiment = config["experiment"]
        if (
            experiment.get("id") != identifier
            or experiment.get("protocol_version") != "1.1"
            or experiment.get("seeds") != [42]
        ):
            raise ValueError(f"{identifier} requires protocol 1.1 and seed 42")
        if tuple(config["data"]["label_order"]) != LABELS:
            raise ValueError("S1 label order must be R1..R10, L1..L10")
        model = config["model"]
        if any(model.get(key) != value for key, value in expected_model.items()):
            raise ValueError("Locked S0/S1 model architecture or activation differs")
        if model.get("init_from_s0_checkpoint", False) is not False:
            raise ValueError("S1 must never initialize from an S0 checkpoint")
        if model.get("drr_pretraining") is not (identifier != "SEG-S0"):
            raise ValueError("Incorrect model DRR initialization origin")
        training = config["training"]
        if (
            training["max_epochs"] != epochs
            or training["optimizer"]["learning_rate"] != lr
            or training["early_stopping"]["patience"] != patience
            or training["micro_batch_size"] != 1
            or training["gradient_accumulation_steps"] != 16
            or training["effective_batch_size"] != 16
        ):
            raise ValueError(f"{identifier} locked training settings differ")
        if (
            training["optimizer"]
            != {"name": "AdamW", "learning_rate": lr, "weight_decay": 1e-4}
            or training["loss"]
            != {
                "name": "bce_soft_dice",
                "bce_weight": 0.5,
                "soft_dice_weight": 0.5,
                "epsilon": 1e-6,
                "ignore_unverified_channels": True,
            }
            or training["scheduler"]
            != {
                "name": "ReduceLROnPlateau",
                "monitor": "val_macro_dice",
                "mode": "max",
                "factor": 0.5,
                "patience": 5,
                "min_lr": 1e-6,
            }
            or training["early_stopping"]
            != {
                "monitor": "val_macro_dice",
                "mode": "max",
                "patience": patience,
            }
            or training["precision"] != {"cuda_amp": True, "gradient_scaling": True}
        ):
            raise ValueError("Locked optimizer/loss/scheduler/precision differs")
        if config["preprocessing"]["input_size"] != [512, 512]:
            raise ValueError("Production input size must be 512x512")
        if (
            config["evaluation"].get("threshold") != 0.5
            or config["evaluation"].get("checkpoint_selection") != "best_val_macro_dice"
        ):
            raise ValueError(
                "Checkpoint selection must use validation macro Dice at 0.5"
            )
    for key in ("data", "preprocessing", "training", "evaluation"):
        if finetune[key] != baseline[key]:
            raise ValueError(f"S1 fine-tuning must exactly match S0 {key}")
    for key in ("preprocessing",):
        if pretrain[key] != baseline[key]:
            raise ValueError(f"DRR preprocessing must match S0 {key}")
    normalized_training = copy.deepcopy(pretrain["training"])
    normalized_training["max_epochs"] = 100
    normalized_training["optimizer"]["learning_rate"] = 1e-4
    normalized_training["early_stopping"]["patience"] = 20
    if normalized_training != baseline["training"]:
        raise ValueError(
            "DRR training may differ only in epochs, learning rate and patience"
        )
    normalized_model = {
        k: v
        for k, v in baseline["model"].items()
        if k not in {"drr_pretraining", "init_from_s0_checkpoint"}
    }
    for config in (pretrain, finetune):
        if {
            k: v
            for k, v in config["model"].items()
            if k not in {"drr_pretraining", "init_from_s0_checkpoint"}
        } != normalized_model:
            raise ValueError("S1 must preserve every S0 model setting")
    return pretrain, finetune


class _SyntheticDataset(Dataset):
    """Deterministic inputs; augmentation consumes the Trainer-restored Torch RNG."""

    def __init__(self, config: dict, stage: str, split: str) -> None:
        self.config, self.stage, self.split = config, stage, split
        self.size = 3 if split == "train" else 2

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict:
        import numpy as np

        generator = np.random.default_rng(
            42 + index + (100 if self.stage == "finetune" else 0)
        )
        image = generator.random((64, 64), dtype=np.float32)
        masks = np.zeros((20, 64, 64), dtype=np.uint8)
        for channel in range(20):
            top = 4 + (channel % 10) * 4
            left = 5 + (channel // 10) * 22 + index
            masks[channel, top : top + 6, left : left + 20] = 1
        image += masks.sum(axis=0) * 0.1
        tensor, target, metadata = preprocess(
            image, masks, self.config, self.split == "train"
        )
        return {
            "image": tensor,
            "masks": target,
            "valid_channels": torch.ones(20, dtype=torch.bool),
            "split": self.split,
            "metadata": metadata,
        }


def _annotation_name(source: Source, requested: str) -> str:
    """Resolve only the documented author/archive annotation root aliases."""
    names = list(
        dict.fromkeys(
            (requested, f"Annotations/{requested}", f"annotations/{requested}")
        )
    )
    matches = [name for name in names if source.exists(name)]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous annotation member: {requested}")
    return matches[0]


def _datasets(
    config: dict, stage: str, synthetic: bool, sources: dict
) -> tuple[Dataset, Dataset, dict, dict]:
    if synthetic:
        provenance = {
            "kind": "synthetic-v1",
            "stage": stage,
            "seed": 42,
            "shape": [64, 64],
            "train_samples": 3,
            "val_samples": 2,
        }
        return (
            _SyntheticDataset(config, stage, "train"),
            _SyntheticDataset(config, stage, "val"),
            {**provenance, "dataset_sha256": _digest(provenance)},
            {},
        )
    data = config["data"]
    if stage == "pretrain":
        root = (
            Path(sources["drr_root"]).resolve()
            if sources["drr_root"]
            else _resolve_repo_path(data["local_root"])
        )
        if sources["drr_manifest"]:
            manifest_path = Path(sources["drr_manifest"]).resolve()
        elif sources["drr_root"]:
            manifest_path = (root / "drr_manifest.json").resolve()
        else:
            manifest_path = _resolve_repo_path(data["drr_manifest"])
        split_path = _resolve_repo_path(data["frozen_ct_split_manifest"])
        if not split_path.is_file():
            split_path = (_REPO / "configs/splits/ribseg_ct_v1.json").resolve()
        manifest, split = _read_json(manifest_path), _read_json(split_path)
        camera_path = _resolve_repo_path(data["camera_config"])
        camera = load_drr_camera_config(camera_path)
        if manifest.get("sha256") != _DRR_MANIFEST_SHA256:
            raise ValueError("Production DRR manifest differs from frozen drr_pa_v1")
        if (
            camera.sha256() != _CAMERA_SHA256
            or manifest.get("camera_config_sha256") != camera.sha256()
        ):
            raise ValueError("DRR camera differs from locked PA calibration")
        datasets = [
            DRRSegmentationDataset(
                root,
                manifest,
                config,
                partition,
                split_manifest=split,
                verify_checksums=(partition == "train"),
            )
            for partition in ("train", "val")
        ]
        core_split = {
            "seed": split["seed"],
            "val_fraction": split["val_fraction"],
            "partitions": split["partitions"],
            "excluded_ids": sorted(split["excluded"].keys()),
        }
        provenance = {
            "kind": "drr_pa_v1",
            "drr_manifest_sha256": manifest["sha256"],
            "drr_manifest_file_sha256": _file_sha256(manifest_path),
            "ct_split_core_sha256": _digest(core_split),
            "rendered_ct_split_sha256": manifest["ct_split_sha256"],
            "camera_config_sha256": camera.sha256(),
            "camera_file_sha256": _file_sha256(camera_path),
            "file_checksums_verified": True,
        }
        # The canonical manifest binds all image/mask bytes; constructors verified them.
        provenance["dataset_sha256"] = _digest(provenance)
        dataset_paths = {
            "root": str(root),
            "manifest_path": str(manifest_path),
            "ct_split_path": str(split_path),
            "ct_split_sha256": str(split["sha256"]),
            "ct_split_file_sha256": _file_sha256(split_path),
            "camera_path": str(camera_path),
        }
        return *datasets, provenance, dataset_paths
    image_path = (
        Path(sources["images"]).resolve()
        if sources["images"]
        else _resolve_repo_path(data["local_root"])
    )
    annotation_path = (
        Path(sources["annotations"]).resolve()
        if sources["annotations"]
        else _resolve_repo_path(data["local_root"])
    )
    image_source, annotation_source = Source(image_path), Source(annotation_path)
    train, train_sha = load_annotations(
        annotation_source, _annotation_name(annotation_source, data["train_annotation"])
    )
    holdout, holdout_sha = load_annotations(
        annotation_source,
        _annotation_name(annotation_source, "test/Vindr_RibCXR_val_mask.json"),
    )
    manifest_path = (
        Path(sources["real_manifest"]).resolve()
        if sources["real_manifest"]
        else _resolve_repo_path(data["internal_validation"]["frozen_split_manifest"])
    )
    manifest = _read_json(manifest_path)
    if manifest.get("sha256") != _REAL_SPLIT_SHA256:
        raise ValueError("Real split differs from the canonical frozen S0 manifest")
    groups = _read_json(Path(sources["groups"])) if sources["groups"] else None
    hashes = {"train": train_sha, "holdout": holdout_sha}
    datasets = [
        VinDrDataset(
            image_source,
            train,
            holdout,
            manifest,
            hashes,
            config,
            partition,
            groups=groups,
        )
        for partition in ("train", "val")
    ]
    # Hash compressed bytes for ZIPs, or every train/validation image file for directories.
    # Holdout pixels are NEVER decoded, and directory holdout pixels are not read at all.
    if image_source.zipped:
        image_sha = _file_sha256(image_source.path)
    else:
        files = []
        for image_id in sorted(
            manifest["partitions"]["train"] + manifest["partitions"]["val"]
        ):
            name = image_source.image_name(manifest["records"][image_id]["path"])
            files.append((name, hashlib.sha256(image_source.read(name)).hexdigest()))
        image_sha = _digest(files)
    provenance = {
        "kind": "VinDr-RibCXR",
        "split_sha256": manifest["sha256"],
        "split_file_sha256": _file_sha256(manifest_path),
        "images_source_sha256": image_sha,
        "train_annotation_sha256": train_sha,
        "holdout_annotation_sha256": holdout_sha,
        "groups_sha256": _digest(groups),
        "grouping": manifest["grouping"],
    }
    provenance["dataset_sha256"] = _digest(provenance)
    dataset_paths = {
        "images_path": str(image_path),
        "annotations_path": str(annotation_path),
        "manifest_path": str(manifest_path),
    }
    return *datasets, provenance, dataset_paths


def _environment(device: torch.device) -> dict:
    git = {"commit_sha": None, "dirty": None}
    try:
        git["commit_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        git["dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=_REPO,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        pass
    versions = {"python": platform.python_version(), "torch": str(torch.__version__)}
    for name in (
        "torchvision",
        "segmentation-models-pytorch",
        "numpy",
        "PyYAML",
        "Pillow",
        "opencv-python-headless",
        "pydicom",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "git": git,
        "versions": versions,
        "platform": platform.platform(),
        "device": str(device),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None,
    }


def _history_artifacts(directory: Path, history: list[dict]) -> None:
    _save_json(directory / "history.json", history)
    output = io.StringIO(newline="")
    columns = (
        list(history[0])
        if history
        else [
            "epoch",
            "train_loss",
            "val_loss",
            "val_macro_dice",
            "learning_rate",
            "optimizer_steps",
        ]
    )
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(history)
    _atomic_text(directory / "training_history.csv", output.getvalue())


def _load_checkpoint(path: Path, config: dict, identity: dict) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("seed") != 42
        or checkpoint.get("config") != config
        or checkpoint.get("metadata") != identity
    ):
        raise ValueError("Checkpoint config, label order or provenance mismatch")
    history = checkpoint.get("history")
    next_epoch = checkpoint.get("next_epoch")
    if (
        not isinstance(history, list)
        or not history
        or next_epoch != len(history)
        or [row.get("epoch") for row in history] != list(range(next_epoch))
    ):
        raise ValueError("Checkpoint must contain a complete epoch-boundary history")
    scores = [row["val_macro_dice"] for row in history]
    best_epoch = scores.index(max(scores))
    if (
        checkpoint.get("best_epoch") != best_epoch
        or checkpoint.get("best_score") != scores[best_epoch]
        or checkpoint.get("bad_epochs") != next_epoch - best_epoch - 1
        or checkpoint.get("optimizer_steps") != history[-1]["optimizer_steps"]
    ):
        raise ValueError("Checkpoint selection/counters differ from durable history")
    return checkpoint


def _verify_stage(
    directory: Path, metadata: dict, config: dict, *, completed: bool = False
) -> None:
    if metadata.get("config_sha256") != _digest(config):
        raise ValueError("Stage configuration hash mismatch")
    if (
        metadata.get("resolved_config_sha256")
        != _file_sha256(directory / "resolved_config.yaml")
        or _read_yaml(directory / "resolved_config.yaml") != config
    ):
        raise ValueError("Resolved stage configuration was changed")
    if completed and metadata.get("status") != "completed":
        raise ValueError("Stage A must be completed before Stage B initialization")
    identity = metadata.get("identity")
    if identity is not None and any(
        metadata.get(key) != value for key, value in identity.items()
    ):
        raise ValueError("Stage metadata provenance differs from checkpoint identity")
    interrupted_last = None
    if metadata.get("status") == "running" and (directory / "last.pt").is_file():
        interrupted_last = _load_checkpoint(directory / "last.pt", config, identity)
        if (
            not metadata.get("next_epoch", 0)
            <= interrupted_last["next_epoch"]
            <= metadata.get("next_epoch", 0) + 1
        ):
            raise ValueError(
                "Interrupted checkpoint does not extend the recorded epoch"
            )
    for name in ("best", "last"):
        expected = metadata.get(f"{name}_checkpoint_sha256")
        path = directory / f"{name}.pt"
        if expected is not None and (
            not path.is_file() or _file_sha256(path) != expected
        ):
            # Only a newly committed complete epoch can supersede running hashes.
            if (
                interrupted_last is None
                or interrupted_last["next_epoch"] != metadata.get("next_epoch", 0) + 1
            ):
                raise ValueError(f"{name} checkpoint SHA-256 mismatch")
            updated = _load_checkpoint(path, config, identity)
            if name == "best" and (
                updated["next_epoch"] != interrupted_last["next_epoch"]
                or updated["best_epoch"] != updated["next_epoch"] - 1
                or updated["history"] != interrupted_last["history"]
            ):
                raise ValueError(
                    "Interrupted best checkpoint is not the new selected epoch"
                )
    for filename, key in (
        ("history.json", "history_sha256"),
        ("training_history.csv", "history_csv_sha256"),
    ):
        expected = metadata.get(key)
        if expected is not None and expected != _file_sha256(directory / filename):
            if (
                interrupted_last is None
                or interrupted_last["next_epoch"] != metadata.get("next_epoch", 0) + 1
            ):
                raise ValueError("Stage history hash mismatch")
            if (
                filename == "history.json"
                and json.loads((directory / filename).read_text(encoding="utf-8"))
                != interrupted_last["history"]
            ):
                raise ValueError(
                    "Interrupted history differs from the durable checkpoint"
                )


def _reconcile_stage(directory: Path, recorded: dict, config: dict) -> dict:
    """Recover the stage-ledger-before-pipeline-ledger atomic write window."""
    materialized = _read_json(directory / "run_metadata.json")
    if materialized == recorded:
        return recorded
    stable = (
        "stage",
        "synthetic",
        "seed",
        "experiment_id",
        "initialization",
        "config_sha256",
        "resolved_config_sha256",
        "source_checkpoint",
        "created_at_utc",
    )
    if (
        recorded.get("status") != "running"
        or any(materialized.get(key) != recorded.get(key) for key in stable)
        or not recorded.get("next_epoch", 0)
        <= materialized.get("next_epoch", -1)
        <= recorded.get("next_epoch", 0) + 1
        or (
            recorded.get("identity") is not None
            and materialized.get("identity") != recorded["identity"]
        )
    ):
        raise ValueError("Stage metadata differs from pipeline record")
    _verify_stage(directory, materialized, config)
    if materialized.get("next_epoch", 0):
        durable = _load_checkpoint(
            directory / "last.pt", config, materialized["identity"]
        )
        if durable["next_epoch"] != materialized["next_epoch"]:
            raise ValueError("Recovered stage ledger differs from durable epoch")
    if materialized.get("status") == "completed":
        durable = _load_checkpoint(
            directory / "last.pt", config, materialized["identity"]
        )
        if (
            durable["next_epoch"] < config["training"]["max_epochs"]
            and durable["bad_epochs"] < config["training"]["early_stopping"]["patience"]
        ):
            raise ValueError(
                "Recovered completed stage has not reached a stopping boundary"
            )
    return materialized


def _source_checkpoint(
    root: Path, pipeline: dict, pretrain_config: dict
) -> tuple[dict, dict]:
    directory = root / "pretrain"
    metadata = _read_json(directory / "run_metadata.json")
    if metadata != pipeline["stages"].get("pretrain"):
        raise ValueError("Pretraining stage metadata differs from pipeline record")
    _verify_stage(directory, metadata, pretrain_config, completed=True)
    checkpoint = _load_checkpoint(
        directory / "best.pt", pretrain_config, metadata["identity"]
    )
    if (
        checkpoint["config"]["experiment"]["id"] != "SEG-S1-PRETRAIN"
        or checkpoint["next_epoch"] != checkpoint["best_epoch"] + 1
        or checkpoint["best_epoch"] != metadata["best_epoch"]
        or checkpoint["best_score"] != metadata["best_val_macro_dice"]
        or metadata["synthetic"] != pipeline["synthetic"]
        or metadata["initialization"]
        != ("random_offline_synthetic" if pipeline["synthetic"] else "imagenet")
        or metadata["identity"].get("stage") != "pretrain"
        or metadata["identity"].get("run_dir") != str(directory)
    ):
        raise ValueError(
            "Stage B requires the completed Stage A best checkpoint, never S0/last"
        )
    source = {
        "path": str(directory / "best.pt"),
        "sha256": _file_sha256(directory / "best.pt"),
        "experiment_id": "SEG-S1-PRETRAIN",
        "kind": "best",
    }
    return checkpoint, source


def _ensure_best(
    directory: Path, checkpoint: dict, config: dict, identity: dict
) -> None:
    """Finish the Trainer last-before-best atomic-save window after interruption."""
    best_path = directory / "best.pt"
    best = (
        _load_checkpoint(best_path, config, identity) if best_path.is_file() else None
    )
    if best is not None and (
        best["best_epoch"] == checkpoint["best_epoch"]
        and best["best_score"] == checkpoint["best_score"]
        and best["next_epoch"] == best["best_epoch"] + 1
    ):
        return
    if checkpoint["best_epoch"] != checkpoint["next_epoch"] - 1:
        raise ValueError("Selected best checkpoint is missing or inconsistent")
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
            temporary = output.name
        shutil.copyfile(directory / "last.pt", temporary)
        os.replace(temporary, best_path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _stage_metadata(
    directory: Path,
    metadata: dict,
    trainer: Trainer | None,
    *,
    status: str,
    elapsed: float,
) -> dict:
    # Disk, not potentially partial in-memory optimizer state, is the durability boundary.
    history = []
    if (directory / "last.pt").is_file():
        config = (
            trainer.config
            if trainer is not None
            else _read_yaml(directory / "resolved_config.yaml")
        )
        checkpoint = _load_checkpoint(
            directory / "last.pt", config, metadata["identity"]
        )
        _ensure_best(directory, checkpoint, config, metadata["identity"])
        history = checkpoint["history"]
        metadata.update(
            {
                "next_epoch": checkpoint["next_epoch"],
                "optimizer_steps": checkpoint["optimizer_steps"],
                "best_epoch": checkpoint["best_epoch"],
                "best_val_macro_dice": checkpoint["best_score"],
            }
        )
    elif trainer is not None:
        metadata.update(
            {
                "next_epoch": 0,
                "optimizer_steps": 0,
                "best_epoch": None,
                "best_val_macro_dice": None,
            }
        )
    _history_artifacts(directory, history)
    for name in ("best", "last"):
        path = directory / f"{name}.pt"
        metadata[f"{name}_checkpoint_sha256"] = (
            _file_sha256(path) if path.is_file() else None
        )
    metadata.update(
        {
            "status": status,
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "elapsed_seconds": elapsed,
            "gpu_hours": elapsed / 3600
            if metadata["environment"]["device"].startswith("cuda")
            else 0.0,
            "history_sha256": _file_sha256(directory / "history.json"),
            "history_csv_sha256": _file_sha256(directory / "training_history.csv"),
        }
    )
    _save_json(directory / "run_metadata.json", metadata)
    return metadata


def run_pipeline(
    config_path: str | Path,
    *,
    run_dir: str | Path,
    stage: str = "all",
    device: str = "auto",
    resume: bool = False,
    smoke_test: bool = False,
    end_epoch: int | None = None,
    drr_root: str | Path | None = None,
    drr_manifest: str | Path | None = None,
    images: str | Path | None = None,
    annotations: str | Path | None = None,
    real_manifest: str | Path | None = None,
    groups: str | Path | None = None,
) -> dict:
    """Run or resume S1, saving every complete epoch in its own stage directory.

    ``end_epoch`` is an absolute exclusive pause boundary for a single stage.
    To start B after a separately completed A, use ``stage='finetune', resume=True``.
    A completed requested stage is never trained again or overwritten.
    """
    if stage not in {"all", "pretrain", "finetune"}:
        raise ValueError("stage must be all, pretrain or finetune")
    if end_epoch is not None and (
        stage == "all"
        or isinstance(end_epoch, bool)
        or not isinstance(end_epoch, int)
        or end_epoch <= 0
    ):
        raise ValueError(
            "end_epoch requires a single stage and a positive exclusive bound"
        )
    configs = dict(
        zip(("pretrain", "finetune"), load_stage_configs(config_path), strict=True)
    )
    _, config_paths = _config_paths(Path(config_path))
    configuration_hashes = {
        "orchestration": _file_sha256(Path(config_path)),
        **{key: _file_sha256(path) for key, path in config_paths.items()},
    }
    if smoke_test:
        for name, config in configs.items():
            config["preprocessing"]["input_size"] = [64, 64]
            config["training"].update(
                {
                    "max_epochs": 2,
                    "gradient_accumulation_steps": 2,
                    "effective_batch_size": 2,
                }
            )
            config["smoke_test"] = {
                "synthetic": True,
                "initialization": "random_offline_synthetic"
                if name == "pretrain"
                else "drr_best_full_model",
                "scientific_results": False,
            }
    if end_epoch is not None and end_epoch > configs[stage]["training"]["max_epochs"]:
        raise ValueError("end_epoch exceeds the stage protocol maximum")
    root = Path(run_dir).resolve()
    pipeline_path = root / "pipeline_metadata.json"
    requested = ["pretrain", "finetune"] if stage == "all" else [stage]
    if resume:
        pipeline = _read_json(pipeline_path)
        if (
            pipeline.get("run_dir") != str(root)
            or pipeline.get("configuration_hashes") != configuration_hashes
            or pipeline.get("synthetic") != smoke_test
        ):
            raise ValueError(
                "Resume directory, configuration hashes or synthetic provenance differs"
            )
        if all(
            pipeline["stages"].get(name, {}).get("status") == "completed"
            for name in requested
        ):
            raise ValueError("Requested stages are completed and immutable")
    else:
        if stage == "finetune":
            raise ValueError(
                "Fine-tuning requires completed Stage A in this run directory and --resume"
            )
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(
                "Run directory contains artifacts; use explicit same-directory resume"
            )
        root.mkdir(parents=True, exist_ok=True)
        pipeline = {
            "format_version": 1,
            "experiment_id": "SEG-S1",
            "protocol_version": "1.1",
            "seed": 42,
            "synthetic": smoke_test,
            "run_dir": str(root),
            "configuration_hashes": configuration_hashes,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "status": "running",
            "stages": {},
        }
        _save_json(pipeline_path, pipeline)
    compute = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    sources = {
        "drr_root": drr_root,
        "drr_manifest": drr_manifest,
        "images": images,
        "annotations": annotations,
        "real_manifest": real_manifest,
        "groups": groups,
    }
    active_metadata: dict | None = None
    active_directory: Path | None = None
    trainer: Trainer | None = None
    logger: logging.Logger | None = None
    handler: logging.FileHandler | None = None
    stream_handler: logging.StreamHandler | None = None
    active_started = time.monotonic()
    previous_elapsed = 0.0
    checkpoint_verified = False
    try:
        # Verify every completed ancestor without modifying its artifacts.
        for name, metadata in list(pipeline["stages"].items()):
            metadata = _reconcile_stage(root / name, metadata, configs[name])
            pipeline["stages"][name] = metadata
            if metadata["status"] == "completed":
                _verify_stage(root / name, metadata, configs[name], completed=True)
        for name in requested:
            config = configs[name]
            saved = pipeline["stages"].get(name)
            if saved is not None and saved["status"] == "completed":
                continue
            checkpoint, source = (
                (None, None)
                if name == "pretrain"
                else _source_checkpoint(root, pipeline, configs["pretrain"])
            )
            directory = root / name
            if saved is None and directory.exists() and any(directory.iterdir()):
                raise FileExistsError("Untracked stage artifacts cannot be overwritten")
            directory.mkdir(exist_ok=True)
            active_directory, active_started, previous_elapsed = (
                directory,
                time.monotonic(),
                saved.get("elapsed_seconds", 0.0) if saved else 0.0,
            )
            checkpoint_verified = False
            environment = _environment(compute)
            initialization = (
                "drr_best_full_model"
                if name == "finetune"
                else "random_offline_synthetic"
                if smoke_test
                else "imagenet"
            )
            identity = {
                "stage": name,
                "run_dir": str(directory),
                "initialization": initialization,
                "synthetic": smoke_test,
                "seed": 42,
                "config_sha256": _digest(config),
                "source_checkpoint": source,
            }
            candidate_metadata = (
                copy.deepcopy(saved)
                if saved
                else {
                    **identity,
                    "experiment_id": config["experiment"]["id"],
                    "created_at_utc": datetime.now(UTC).isoformat(),
                    "environment": environment,
                    "status": "running",
                    "next_epoch": 0,
                }
            )
            if saved is not None:
                if _read_json(directory / "run_metadata.json") != saved:
                    raise ValueError("Stage metadata differs from pipeline record")
                _verify_stage(directory, saved, config)
            else:
                _atomic_text(
                    directory / "resolved_config.yaml",
                    yaml.safe_dump(config, sort_keys=False),
                )
                candidate_metadata["resolved_config_sha256"] = _file_sha256(
                    directory / "resolved_config.yaml"
                )
            active_metadata = candidate_metadata
            logger = logging.getLogger(f"ribmapx.s1.{root}.{name}")
            logger.setLevel(logging.INFO)
            logger.propagate = False
            log_formatter = logging.Formatter(
                "%(asctime)s %(levelname)s [%(name)s] %(message)s"
            )
            handler = logging.FileHandler(
                directory / "training.log", mode="a", encoding="utf-8"
            )
            handler.setFormatter(log_formatter)
            stream_handler = logging.StreamHandler(sys.stderr)
            stream_handler.setFormatter(log_formatter)
            logger.addHandler(handler)
            logger.addHandler(stream_handler)
            logger.info(
                "Stage %s synthetic=%s resume=%s", name, smoke_test, saved is not None
            )
            pipeline["stages"][name] = active_metadata
            pipeline["status"] = "running"
            active_metadata.setdefault("sessions", []).append(
                {"started_at_utc": datetime.now(UTC).isoformat(), **environment}
            )
            _save_json(directory / "run_metadata.json", active_metadata)
            _save_json(pipeline_path, pipeline)
            seed_everything(42)
            train_data, val_data, provenance, dataset_paths = _datasets(
                config, name, smoke_test, sources
            )
            if not len(train_data) or not len(val_data):
                raise ValueError("Both train and validation datasets must be nonempty")
            identity.update(
                {
                    "dataset_provenance": provenance,
                    "dataset_sha256": provenance["dataset_sha256"],
                }
            )
            if (
                saved is not None
                and saved.get("identity") is not None
                and saved["identity"] != identity
            ):
                raise ValueError(
                    "Resume dataset/source checkpoint/config provenance mismatch"
                )
            active_metadata.update(
                {
                    "identity": identity,
                    "dataset_provenance": provenance,
                    "dataset_sha256": provenance["dataset_sha256"],
                    "dataset_paths": dataset_paths,
                }
            )
            active_metadata["sessions"][-1]["dataset_paths"] = dataset_paths
            train_loader = DataLoader(
                train_data,
                batch_size=config["training"]["micro_batch_size"],
                shuffle=True,
                num_workers=0,
                generator=torch.Generator().manual_seed(42),
                collate_fn=collate_vindr,
                worker_init_fn=seed_worker,
            )
            val_loader = DataLoader(
                val_data,
                batch_size=config["training"]["micro_batch_size"],
                shuffle=False,
                num_workers=0,
                generator=torch.Generator().manual_seed(42),
                collate_fn=collate_vindr,
            )
            model = build_model(
                config,
                pretrained=name == "pretrain"
                and not (directory / "last.pt").is_file()
                and not smoke_test,
            )
            if checkpoint is not None:
                model.load_state_dict(checkpoint["model"], strict=True)
            for parameter in model.parameters():
                parameter.requires_grad_(True)
            trainer = Trainer(
                model=model,
                config=config,
                seed=42,
                device=compute,
                run_dir=directory,
                metric_factory=ValidationDiceAccumulator,
                metadata=identity,
            )
            if saved is not None and (directory / "last.pt").is_file():
                durable = _load_checkpoint(directory / "last.pt", config, identity)
                if (
                    saved["status"] == "running"
                    and not saved.get("next_epoch", 0)
                    <= durable["next_epoch"]
                    <= saved.get("next_epoch", 0) + 1
                ):
                    raise ValueError(
                        "Interrupted checkpoint does not extend the recorded epoch boundary"
                    )
                trainer.load_checkpoint(
                    directory / "last.pt", train_loader=train_loader
                )
            elif saved is not None and saved.get("next_epoch", 0):
                raise ValueError("Resume checkpoint is missing")
            if end_epoch is not None and end_epoch <= trainer.next_epoch:
                raise ValueError("end_epoch must advance the saved epoch boundary")
            checkpoint_verified = True
            if compute.type == "cuda":
                torch.cuda.reset_peak_memory_stats(compute)
            stop = config["training"]["max_epochs"] if end_epoch is None else end_epoch
            active_metadata.pop("error", None)
            active_metadata["status"] = "running"
            _save_json(directory / "run_metadata.json", active_metadata)
            _save_json(pipeline_path, pipeline)
            while trainer.next_epoch < stop and trainer.bad_epochs < trainer.patience:
                trainer.fit(train_loader, val_loader, end_epoch=trainer.next_epoch + 1)
                logger.info("Epoch %s", json.dumps(trainer.history[-1], sort_keys=True))
                if compute.type == "cuda":
                    active_metadata["peak_vram_bytes"] = max(
                        active_metadata.get("peak_vram_bytes", 0),
                        torch.cuda.max_memory_allocated(compute),
                    )
                else:
                    active_metadata["peak_vram_bytes"] = 0
                active_metadata = _stage_metadata(
                    directory,
                    active_metadata,
                    trainer,
                    status="running",
                    elapsed=previous_elapsed + time.monotonic() - active_started,
                )
                pipeline["stages"][name] = active_metadata
                _save_json(pipeline_path, pipeline)
            status = (
                "completed"
                if trainer.next_epoch >= trainer.max_epochs
                or trainer.bad_epochs >= trainer.patience
                else "paused"
            )
            if compute.type == "cuda":
                active_metadata["peak_vram_bytes"] = max(
                    active_metadata.get("peak_vram_bytes", 0),
                    torch.cuda.max_memory_allocated(compute),
                )
            else:
                active_metadata["peak_vram_bytes"] = 0
            active_metadata = _stage_metadata(
                directory,
                active_metadata,
                trainer,
                status=status,
                elapsed=previous_elapsed + time.monotonic() - active_started,
            )
            pipeline["stages"][name] = active_metadata
            logger.info(
                "Stage %s %s after %s complete epochs", name, status, trainer.next_epoch
            )
            logger.removeHandler(handler)
            if stream_handler is not None:
                logger.removeHandler(stream_handler)
            handler.close()
            (
                logger,
                handler,
                stream_handler,
                active_metadata,
                active_directory,
                trainer,
            ) = (
                None,
                None,
                None,
                None,
                None,
                None,
            )
            _save_json(pipeline_path, pipeline)
        pipeline["status"] = (
            "completed"
            if all(
                pipeline["stages"][name]["status"] == "completed" for name in requested
            )
            else "paused"
        )
        pipeline["updated_at_utc"] = datetime.now(UTC).isoformat()
        pipeline.pop("error", None)
        _save_json(pipeline_path, pipeline)
        return copy.deepcopy(pipeline)
    except BaseException as error:
        if logger is not None:
            logger.exception("Stage failed; retaining last complete epoch")
        if active_metadata is not None and active_directory is not None:
            active_metadata["error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
            if checkpoint_verified or saved is None:
                active_metadata = _stage_metadata(
                    active_directory,
                    active_metadata,
                    trainer,
                    status="failed",
                    elapsed=previous_elapsed + time.monotonic() - active_started,
                )
            else:
                # Do not bless unverified checkpoint bytes with fresh trusted hashes.
                active_metadata["status"] = "failed"
                _save_json(active_directory / "run_metadata.json", active_metadata)
            pipeline["stages"][active_metadata["stage"]] = active_metadata
        pipeline.update(
            {
                "status": "failed",
                "error": {"type": type(error).__name__, "message": str(error)},
                "updated_at_utc": datetime.now(UTC).isoformat(),
            }
        )
        _save_json(pipeline_path, pipeline)
        raise
    finally:
        if logger is not None:
            if handler is not None:
                logger.removeHandler(handler)
            if stream_handler is not None:
                logger.removeHandler(stream_handler)
        if handler is not None:
            handler.close()
