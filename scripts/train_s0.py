"""RibMap-X SEG-S0 Main Training Entrypoint.

Connects Task 1 (VinDr dataset & frozen splits), Task 2 (U-Net++/EfficientNet-B0 & Trainer),
and Task 3 (ValidationDiceAccumulator image-macro Dice metric).
Strictly conforms to docs/RibMap-X_experiment_protocol.md v1.0 and configs/segmentation/s0.yaml.
Guarantees reproducibility, anti-leakage isolation (never loads holdout test data),
and comprehensive run tracking.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Dataset

# Ensure src/ is accessible
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ribmapx.evaluation.metrics import ValidationDiceAccumulator
from ribmapx.preprocessing.vindr import (
    Source,
    VinDrDataset,
    collate_vindr,
    freeze_manifest,
    load_annotations,
    load_config,
    make_manifest,
    seed_worker,
)
from ribmapx.segmentation.model import build_model
from ribmapx.segmentation.trainer import Trainer, seed_everything


def setup_logger(run_dir: Path | None = None) -> logging.Logger:
    """Configure console and file logging."""
    logger_inst = logging.getLogger("train_s0")
    logger_inst.setLevel(logging.INFO)
    logger_inst.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger_inst.addHandler(console_handler)

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger_inst.addHandler(file_handler)

    return logger_inst


logger = logging.getLogger("train_s0")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RibMap-X SEG-S0 Baseline (Real CXR Training without DRR Pretraining)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/segmentation/s0.yaml",
        help="Path to segmentation YAML configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        choices=[42, 123, 2026],
        help="Random seed for experiment (protocol seeds: 42, 123, 2026).",
    )
    parser.add_argument(
        "--images",
        type=str,
        default=None,
        help="Path to Data.zip or extracted CXR images directory.",
    )
    parser.add_argument(
        "--annotations",
        type=str,
        default=None,
        help="Path to Annotations.zip or extracted annotations directory.",
    )
    parser.add_argument(
        "--train-json",
        type=str,
        default="Annotations/train/Vindr_RibCXR_train_mask.json",
        help="Relative path to train polygon annotations JSON.",
    )
    parser.add_argument(
        "--holdout-json",
        type=str,
        default="Annotations/test/Vindr_RibCXR_val_mask.json",
        help="Relative path to official holdout annotations JSON (for manifest split validation only).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to frozen split manifest (defaults to path in s0.yaml).",
    )
    parser.add_argument(
        "--groups",
        type=str,
        default=None,
        help="Optional verified patient/case grouping JSON map.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('cuda', 'cpu', or 'auto').",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory where experiment runs will be saved (defaults to tracking.local_runs_dir in config).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Override training.max_epochs (e.g. for short tests, maximum 100).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (.pt) to resume training from.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast end-to-end dry-run with synthetic data to verify pipeline without real data or weights download.",
    )
    return parser.parse_args()


def get_git_info() -> dict[str, Any]:
    """Capture Git commit SHA and dirty status safely."""
    info: dict[str, Any] = {"commit_sha": "unknown", "is_dirty": False}
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        status = (
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        info["commit_sha"] = sha
        info["is_dirty"] = len(status) > 0
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        pass
    return info


def determine_run_id(
    output_root: Path, seed: int, prefix: str = "SEG-S0"
) -> tuple[str, Path]:
    """Determine the next sequential run ID and create run directory.

    Follows config run_id_pattern: 'SEG-S0-{seed}-{sequence:03d}'.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    pattern_prefix = f"{prefix}-{seed}-"
    existing_seqs: list[int] = []

    for item in output_root.iterdir():
        if item.is_dir() and item.name.startswith(pattern_prefix):
            suffix = item.name[len(pattern_prefix) :]
            try:
                seq = int(suffix)
                existing_seqs.append(seq)
            except ValueError:
                continue

    next_seq = max(existing_seqs, default=0) + 1
    run_id = f"{prefix}-{seed}-{next_seq:03d}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def resolve_dataset_sources(
    images_arg: str | None, annotations_arg: str | None, project_root: Path
) -> tuple[Path | None, Path | None]:
    """Resolve images and annotations paths from CLI args or candidate locations."""
    resolved_images: Path | None = Path(images_arg).resolve() if images_arg else None
    resolved_annotations: Path | None = (
        Path(annotations_arg).resolve() if annotations_arg else None
    )

    if resolved_images is not None and resolved_annotations is not None:
        return resolved_images, resolved_annotations

    # Candidates for images (Data.zip or extracted images directory)
    candidate_image_paths = [
        project_root / "data" / "Data.zip",
        project_root / "data" / "raw" / "vindr_ribcxr" / "Data.zip",
        project_root / "data" / "vindr_ribcxr" / "Data.zip",
        project_root / "Data.zip",
        project_root.parent / "data" / "Data.zip",
        project_root.parent / "data" / "vindr_ribcxr" / "Data.zip",
        project_root.parent / "data" / "raw" / "vindr_ribcxr" / "Data.zip",
        project_root.parent / "Data.zip",
        project_root / "data" / "raw" / "vindr_ribcxr",
        project_root.parent / "data" / "raw" / "vindr_ribcxr",
    ]

    # Candidates for annotations (Annotations.zip or extracted annotations directory)
    candidate_annotation_paths = [
        project_root / "data" / "Annotations.zip",
        project_root / "data" / "raw" / "vindr_ribcxr" / "Annotations.zip",
        project_root / "data" / "vindr_ribcxr" / "Annotations.zip",
        project_root / "Annotations.zip",
        project_root.parent / "data" / "Annotations.zip",
        project_root.parent / "data" / "vindr_ribcxr" / "Annotations.zip",
        project_root.parent / "data" / "raw" / "vindr_ribcxr" / "Annotations.zip",
        project_root.parent / "Annotations.zip",
        project_root / "data" / "raw" / "vindr_ribcxr",
        project_root.parent / "data" / "raw" / "vindr_ribcxr",
    ]

    if resolved_images is None:
        for p in candidate_image_paths:
            if p.exists():
                resolved_images = p
                break

    if resolved_annotations is None:
        for p in candidate_annotation_paths:
            if p.exists():
                resolved_annotations = p
                break

    return resolved_images, resolved_annotations


class SyntheticVinDrDataset(Dataset):
    """In-memory synthetic dataset for pipeline verification and smoke-testing."""

    def __init__(self, size: int = 4, split: str = "train", img_size: int = 512):
        self.size = size
        self.split = split
        self.img_size = img_size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, Any]:
        generator = torch.Generator().manual_seed(
            idx + (0 if self.split == "train" else 1000)
        )
        image = torch.randn(3, self.img_size, self.img_size, generator=generator)
        masks = torch.zeros(20, self.img_size, self.img_size, dtype=torch.float32)
        valid = torch.zeros(20, dtype=torch.bool)

        # Populate a few rib channels
        for c in range(min(5, 20)):
            top = 50 + c * 40
            left = 60 + c * 20
            masks[c, top : top + 30, left : left + 100] = 1.0
            valid[c] = True

        return {
            "image": image,
            "masks": masks,
            "valid_channels": valid,
            "split": self.split,
            "metadata": {
                "image_id": f"synthetic_{self.split}_{idx:03d}",
                "split": self.split,
                "original_shape": (self.img_size, self.img_size),
                "resized_shape": (self.img_size, self.img_size),
                "padding": (0, 0, 0, 0),
                "label_status": ["positive" if v else "unverified" for v in valid],
                "issues": [],
            },
        }


def run_training() -> int:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}", file=sys.stderr)
        return 1

    config = load_config(config_path)

    # Validate seed against protocol
    allowed_seeds = config["experiment"]["seeds"]
    if args.seed not in allowed_seeds:
        print(
            f"Error: Seed {args.seed} is not in protocol seeds {allowed_seeds}",
            file=sys.stderr,
        )
        return 1

    # Resolve output directory & run ID
    output_root = Path(args.output_dir or config["tracking"]["local_runs_dir"])
    prefix = "SMOKE-SEG-S0" if args.smoke_test else config["experiment"]["id"]
    run_id, run_dir = determine_run_id(output_root, args.seed, prefix=prefix)

    # Initialize logger with file and stdout logging
    logger_inst = setup_logger(run_dir)
    logger_inst.info("=" * 70)
    logger_inst.info(f"   RIBMAP-X EXPERIMENT: {run_id}")
    logger_inst.info("=" * 70)
    logger_inst.info(f"Config path:   {config_path}")
    logger_inst.info(f"Protocol:      v{config['experiment']['protocol_version']}")
    logger_inst.info(f"Seed:          {args.seed}")
    logger_inst.info(f"Smoke test:    {args.smoke_test}")
    logger_inst.info(f"Run directory: {run_dir}")

    # Resolve compute device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger_inst.info(
        f"Compute device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})"
    )

    # Set master seed
    seed_everything(args.seed)

    # Environment metadata
    git_info = get_git_info()
    start_time_utc = datetime.datetime.now(datetime.UTC).isoformat()
    metadata: dict[str, Any] = {
        "run_id": run_id,
        "experiment_id": config["experiment"]["id"],
        "protocol_version": config["experiment"]["protocol_version"],
        "seed": args.seed,
        "start_time_utc": start_time_utc,
        "git_commit": git_info["commit_sha"],
        "git_dirty": git_info["is_dirty"],
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "cpu",
    }

    # Prepare datasets and loaders
    micro_batch = config["training"]["micro_batch_size"]

    if args.smoke_test:
        logger_inst.info("Initializing synthetic datasets for pipeline verification...")
        train_ds = SyntheticVinDrDataset(size=4, split="train", img_size=512)
        val_ds = SyntheticVinDrDataset(size=2, split="val", img_size=512)
        manifest_hash = "synthetic_smoke_manifest_sha256"
        hashes = {
            "train": "synthetic_train_sha256",
            "holdout": "synthetic_holdout_sha256",
        }
        metadata.update({"dataset_sha256": "synthetic", "split_sha256": manifest_hash})
        max_epochs = args.max_epochs or 2
        training_config = copy.deepcopy(config)
        training_config["training"]["max_epochs"] = max_epochs
        training_config["training"]["gradient_accumulation_steps"] = 2
    else:
        project_root = Path(__file__).resolve().parents[1]
        resolved_img, resolved_ann = resolve_dataset_sources(
            args.images, args.annotations, project_root
        )
        if not resolved_img or not resolved_ann:
            logger_inst.error(
                "Dataset files (Data.zip and Annotations.zip) not found!\n"
                f"Searched in: {project_root}, {project_root / 'data'}, {project_root.parent}, and {project_root.parent / 'data'}.\n"
                "Please specify --images and --annotations or place them in one of the expected directories."
            )
            return 1

        logger_inst.info(f"Using dataset images:      {resolved_img}")
        logger_inst.info(f"Using dataset annotations: {resolved_ann}")

        img_source = Source(resolved_img)
        ann_source = Source(resolved_ann)

        logger_inst.info(f"Loading annotations from: {ann_source.path}")
        train_raw, th = load_annotations(ann_source, args.train_json)
        holdout_raw, hh = load_annotations(ann_source, args.holdout_json)
        hashes = {"train": th, "holdout": hh}

        groups = (
            json.loads(Path(args.groups).read_text(encoding="utf-8"))
            if args.groups
            else None
        )

        manifest = make_manifest(train_raw, holdout_raw, hashes, config, groups=groups)
        manifest_path = (
            args.manifest
            or config["data"]["internal_validation"]["frozen_split_manifest"]
        )
        freeze_manifest(manifest_path, manifest)
        manifest_hash = manifest["sha256"]
        logger_inst.info(
            f"Frozen split manifest verified: {manifest_path} (SHA: {manifest_hash[:16]}...)"
        )
        logger_inst.info(
            f"Split counts -> Train: {len(manifest['partitions']['train'])}, "
            f"Val: {len(manifest['partitions']['val'])}, "
            f"Test Holdout: {len(manifest['partitions']['test'])} (locked)"
        )

        metadata.update(
            {
                "split_sha256": manifest_hash,
                "train_annotation_sha256": th,
                "holdout_annotation_sha256": hh,
            }
        )

        train_ds = VinDrDataset(
            img_source,
            train_raw,
            holdout_raw,
            manifest,
            hashes,
            config,
            "train",
            groups=groups,
        )
        val_ds = VinDrDataset(
            img_source,
            train_raw,
            holdout_raw,
            manifest,
            hashes,
            config,
            "val",
            groups=groups,
        )
        training_config = copy.deepcopy(config)
        if args.max_epochs:
            training_config["training"]["max_epochs"] = args.max_epochs

    train_loader = DataLoader(
        train_ds,
        batch_size=micro_batch,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=collate_vindr,
        worker_init_fn=seed_worker,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=micro_batch,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=collate_vindr,
    )

    # Save resolved config
    resolved_config_path = run_dir / "resolved_config.yaml"
    resolved_config_path.write_text(
        yaml.dump(training_config, sort_keys=False), encoding="utf-8"
    )
    metadata["resolved_config_sha256"] = file_sha256(resolved_config_path)

    # Build model (pretrained=False during smoke test to avoid internet download)
    logger_inst.info(
        f"Building {training_config['model']['architecture']} with {training_config['model']['encoder']} encoder..."
    )
    model = build_model(training_config, pretrained=not args.smoke_test)

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        config=training_config,
        seed=args.seed,
        device=device,
        run_dir=run_dir,
        metric_factory=ValidationDiceAccumulator,
        metadata=metadata,
    )

    if args.resume:
        logger_inst.info(f"Resuming checkpoint from: {args.resume}")
        trainer.load_checkpoint(args.resume, train_loader=train_loader)

    # Run training
    logger_inst.info("Starting training loop...")
    start_train_time = time.time()
    try:
        history = trainer.fit(train_loader, val_loader)
    except Exception:
        logger_inst.exception("Training failed with exception")
        return 1

    elapsed_seconds = round(time.time() - start_train_time, 2)
    end_time_utc = datetime.datetime.now(datetime.UTC).isoformat()

    logger_inst.info(
        f"Training completed in {elapsed_seconds:.2f}s ({elapsed_seconds / 60:.2f} min)."
    )
    logger_inst.info(
        f"Best Epoch: {trainer.best_epoch}, Best Val Macro Dice: {trainer.best_score:.4f}"
    )

    # Export training history CSV
    history_csv = run_dir / "training_history.csv"
    if history:
        with open(history_csv, "w", newline="", encoding="utf-8") as f:
            fieldnames = list(history[0].keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)
        logger_inst.info(f"Saved training history to {history_csv}")

    # Checkpoint checksums
    best_ckpt = run_dir / "best.pt"
    last_ckpt = run_dir / "last.pt"
    checkpoints_sha: dict[str, str] = {}
    if best_ckpt.exists():
        checkpoints_sha["best.pt"] = file_sha256(best_ckpt)
    if last_ckpt.exists():
        checkpoints_sha["last.pt"] = file_sha256(last_ckpt)

    # Export finalized run metadata
    metadata.update(
        {
            "status": "completed",
            "end_time_utc": end_time_utc,
            "elapsed_seconds": elapsed_seconds,
            "best_epoch": trainer.best_epoch,
            "best_val_macro_dice": trainer.best_score,
            "total_epochs_trained": trainer.next_epoch,
            "optimizer_steps": trainer.optimizer_steps,
            "checkpoint_sha256": checkpoints_sha,
        }
    )

    metadata_path = run_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger_inst.info(f"Saved run metadata to {metadata_path}")

    # Copy best checkpoint to centralized checkpoints directory if requested
    target_ckpt_dir = Path(config["tracking"]["local_checkpoints_dir"])
    target_ckpt_dir.mkdir(parents=True, exist_ok=True)
    if best_ckpt.exists():
        final_best = target_ckpt_dir / f"{prefix}-{args.seed}_best.pt"
        final_best.write_bytes(best_ckpt.read_bytes())
        logger_inst.info(f"Exported best model weights to: {final_best}")

    logger_inst.info("=" * 70)
    logger_inst.info("   EXPERIMENT RUN COMPLETED SUCCESSFULLY")
    logger_inst.info("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(run_training())
