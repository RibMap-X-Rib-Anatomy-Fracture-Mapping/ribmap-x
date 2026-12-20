"""Single-device training, validation-only selection and epoch checkpoints."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.ops import box_area

from ribmapx.detection.data import restore
from ribmapx.detection.release import file_sha, read_json, require
from ribmapx.evaluation.fracture import evaluate_detections


def utc() -> str:
    return datetime.now(UTC).isoformat()


def save_json(path: Path, value: dict | list) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(
        json.dumps(value, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temp.replace(path)


def _save(path: Path, state: dict) -> str:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    digest = file_sha(tmp)
    tmp.replace(path)
    return digest


def load_state(path: Path, identity: dict, digest: str) -> dict:
    require(file_sha(path) == digest, "Checkpoint SHA-256 mismatch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    require(state["identity"] == identity, "Checkpoint identity mismatch")
    return state


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    accumulate: int,
) -> dict:
    require(
        loader.dataset.split == "train" and len(loader) > 0, "Expected training set"
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = {}
    steps = skipped = 0
    for i, (image, target, _) in enumerate(loader):
        target = {k: v.to(device) for k, v in target.items()}
        # Normalize the last incomplete window by its actual number of images.
        window = min(accumulate, len(loader) - (i // accumulate) * accumulate)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            losses = model([image.to(device)], [target])
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite detection loss")
        for key, value in losses.items():
            totals[key] = totals.get(key, 0) + value.detach().float()
        scaler.scale(loss / window).backward()
        if (i + 1) % accumulate == 0 or i + 1 == len(loader):
            before = scaler.get_scale()
            if not scaler.is_enabled():
                nn.utils.clip_grad_norm_(
                    model.parameters(), math.inf, error_if_nonfinite=True
                )
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < before:
                skipped += 1
            else:
                steps += 1
            optimizer.zero_grad(set_to_none=True)
    if not steps:
        raise FloatingPointError("All optimizer steps skipped")
    means = {k: float(v) / len(loader) for k, v in totals.items()}
    return {
        "loss": sum(means.values()),
        "losses": means,
        "images": len(loader),
        "steps": steps,
        "amp_skipped": skipped,
    }


@torch.inference_mode()
def validate(
    model: nn.Module, loader: DataLoader, device: torch.device, evaluation: dict
) -> dict:
    require(loader.dataset.split == "val", "Only validation may select checkpoints")
    model.eval()
    predictions, targets = [], []
    for i, (image, target, meta) in enumerate(loader):
        require(i == meta["index"], "Validation must be sequential without replacement")
        sample = loader.dataset.samples[i]
        # FP32 evaluation so threshold comparisons do not use half-precision boxes.
        prediction = model([image.to(device)])[0]
        predictions.append(restore(prediction, meta))
        targets.append(
            {
                "boxes": torch.tensor(sample.boxes, dtype=torch.float32).reshape(-1, 4),
                "ignore_boxes": torch.tensor(
                    sample.ignored, dtype=torch.float32
                ).reshape(-1, 4),
                "size_px": box_area(target["boxes"]).sqrt(),
            }
        )
    require(len(predictions) == len(loader.dataset), "Incomplete validation coverage")
    return evaluate_detections(predictions, targets, evaluation)


def _history(directory: Path, rows: list[dict]) -> None:
    save_json(directory / "history.json", rows)
    temp = directory / "training_history.csv.tmp"
    metrics = (
        "froc_mean",
        "ap50",
        "ap75",
        "map_50_95",
        "recall",
        "precision",
        "fp_per_image",
    )
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["epoch", "lr", "loss", "optimizer_steps", *metrics])
        for row in rows:
            writer.writerow(
                [
                    row["epoch"],
                    row["lr"],
                    row["training"]["loss"],
                    row["training"]["steps"],
                    *(row["validation"][m] for m in metrics),
                ]
            )
    temp.replace(directory / "training_history.csv")


def _rng(train: DataLoader, val: DataLoader, device: torch.device) -> dict:
    return {
        "cpu": torch.get_rng_state(),
        "train": train.generator.get_state(),
        "val": val.generator.get_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(
    state: dict, train: DataLoader, val: DataLoader, device: torch.device
) -> None:
    torch.set_rng_state(state["cpu"])
    train.generator.set_state(state["train"])
    val.generator.set_state(state["val"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def fit(
    model: nn.Module,
    train: DataLoader,
    val: DataLoader,
    config: dict,
    identity: dict,
    directory: Path,
    device: torch.device,
    *,
    resume: bool = False,
    end_epoch: int | None = None,
) -> dict:
    """Pause only at complete epochs. A new stage always has fresh optimizer state."""
    training = config["training"]
    stage = training[identity["stage"]]
    selection = config["evaluation"]["selection"]
    best_path, last_path = directory / "best.pt", directory / "last.pt"
    meta_file = directory / "run_metadata.json"
    metadata = {
        "identity": identity,
        "started_utc": utc(),
        "elapsed_seconds": 0.0,
        "peak_vram_bytes": 0,
        "sessions": [],
    }
    if meta_file.exists():
        previous = read_json(meta_file)
        require(
            resume and previous["identity"] == identity,
            "Existing or incompatible stage",
        )
        require(previous["status"] != "completed", "Stage already completed")
        metadata = previous
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "resolved_config.json", config)
    model.to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=stage["lr"],
        weight_decay=training["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", **training["scheduler"]
    )
    # Short, positive-limited epochs can finish before the default 65536 scale
    # has backed off enough to allow even one valid update.
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda", init_scale=training["amp_initial_scale"]
    )
    history, best, best_epoch, stale = [], None, -1, 0
    if last_path.exists():
        require(resume, "Explicit same-run resume required")
        state = load_state(last_path, identity, metadata["last_sha256"])
        require(
            file_sha(best_path) == metadata["best_sha256"] == state["best_sha256"],
            "Best checkpoint changed",
        )
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best, best_epoch, stale = (
            state[k] for k in ("history", "best", "best_epoch", "stale")
        )
        _restore_rng(state["rng"], train, val, device)
        del state
    else:
        require(
            "last_sha256" not in metadata and not best_path.exists(),
            "Missing resume state",
        )
    stop = min(stage["epochs"], end_epoch if end_epoch is not None else stage["epochs"])
    require(len(history) < stop, "Pause boundary must advance the run")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start, elapsed = time.monotonic(), metadata["elapsed_seconds"]
    metadata["sessions"].append({"started_utc": utc(), "start_epoch": len(history)})
    metadata.update(status="running")
    save_json(meta_file, metadata)

    def record() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            metadata["peak_vram_bytes"] = max(
                metadata["peak_vram_bytes"], torch.cuda.max_memory_allocated(device)
            )
        metadata["elapsed_seconds"] = elapsed + time.monotonic() - start
        metadata["gpu_hours"] = (
            metadata["elapsed_seconds"] / 3600 if device.type == "cuda" else 0
        )
        metadata["updated_utc"] = utc()
        save_json(meta_file, metadata)

    try:
        for epoch in range(len(history), stop):
            lr = optimizer.param_groups[0]["lr"]
            training_stats = train_epoch(
                model, train, optimizer, scaler, device, training["accumulate"]
            )
            validation = validate(model, val, device, config["evaluation"])
            key = [validation[m] for m in selection]
            scheduler.step(key[0])
            history.append(
                {
                    "epoch": epoch,
                    "lr": lr,
                    "training": training_stats,
                    "validation": validation,
                }
            )
            if best is None or key > best:
                best, best_epoch, stale = key, epoch, 0
                metadata["best_sha256"] = _save(
                    best_path,
                    {
                        "identity": identity,
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "validation": validation,
                    },
                )
                save_json(directory / "best_validation.json", validation)
            else:
                stale += 1
            metadata["last_sha256"] = _save(
                last_path,
                {
                    "identity": identity,
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best": best,
                    "best_epoch": best_epoch,
                    "best_sha256": metadata["best_sha256"],
                    "stale": stale,
                    "history": history,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng": _rng(train, val, device),
                },
            )
            metadata.update(
                epochs=len(history),
                best_epoch=best_epoch,
                best=best,
                steps=sum(row["training"]["steps"] for row in history),
            )
            record()
            _history(directory, history)
            message = (
                f"{identity['stage']} epoch={epoch} loss={training_stats['loss']:.5f} "
                f"val_froc={key[0]:.5f} val_ap50={key[1]:.5f} best_epoch={best_epoch}"
            )
            print(message, file=sys.stderr, flush=True)
            with (directory / "training.log").open(
                "a", encoding="utf-8", newline="\n"
            ) as f:
                print(message, file=f)
            if stale >= stage["patience"]:
                break
        completed = len(history) == stage["epochs"] or stale >= stage["patience"]
        require(file_sha(best_path) == metadata["best_sha256"], "Best SHA-256 mismatch")
        metadata["status"] = "completed" if completed else "paused"
    except BaseException as exc:
        metadata["status"] = "failed"
        metadata["sessions"][-1]["error_type"] = type(exc).__name__
        raise
    finally:
        metadata["sessions"][-1]["ended_utc"] = utc()
        record()
    return metadata
