"""S0 training with injected data and image-macro validation metrics.

Call :func:`seed_everything` before constructing the model and data loaders.
Checkpoints are trusted, local, full-state pickle files, not deployment weights;
``load_checkpoint`` deliberately uses ``torch.load(weights_only=False)``. Never
load an untrusted checkpoint. Exact epoch-boundary resume requires unchanged
loaders/datasets and ``num_workers=0``; persistent workers are rejected because
their dataset RNG state cannot be restored. Worker processes recreated each
epoch must seed their other libraries from PyTorch's worker seed themselves.
"""

from __future__ import annotations

import copy
import math
import os
import random
import tempfile
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = ["MaskedBCESoftDiceLoss", "Trainer", "seed_everything"]


class MaskedBCESoftDiceLoss(nn.Module):
    """Mean pixel BCE and Soft Dice, equally averaged over verified pairs.

    Selection precedes every numerical operation: NaNs in unverified targets
    (or logits) cannot contaminate either the loss or its gradients. Masks are
    independent channels, so overlapping positive annotations remain positive.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        soft_dice_weight: float = 0.5,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        for name, value in (
            ("bce_weight", bce_weight),
            ("soft_dice_weight", soft_dice_weight),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if bce_weight + soft_dice_weight <= 0:
            raise ValueError("At least one loss weight must be positive")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.bce_weight = bce_weight
        self.soft_dice_weight = soft_dice_weight
        self.epsilon = epsilon

    def _pair_losses(
        self, logits: Tensor, targets: Tensor, valid_channels: Tensor
    ) -> Tensor:
        if not isinstance(logits, Tensor) or not logits.is_floating_point():
            raise TypeError("logits must be a floating-point Tensor")
        if logits.ndim != 4 or logits.shape[1] != 20 or min(logits.shape) <= 0:
            raise ValueError("logits must have shape [B,20,H,W] with positive sizes")
        if not isinstance(targets, Tensor) or targets.is_complex():
            raise TypeError("targets must be a real numeric Tensor")
        if targets.shape != logits.shape:
            raise ValueError("targets must have the same [B,20,H,W] shape as logits")
        if not isinstance(valid_channels, Tensor) or valid_channels.dtype != torch.bool:
            raise TypeError("valid_channels must be a boolean Tensor")
        if valid_channels.shape != logits.shape[:2]:
            raise ValueError("valid_channels must have shape [B,20]")
        if targets.device != logits.device or valid_channels.device != logits.device:
            raise ValueError("logits, targets and valid_channels must share a device")
        selected_logits = logits[valid_channels]
        if selected_logits.dtype in (torch.float16, torch.bfloat16):
            selected_logits = selected_logits.float()
        selected_targets = targets[valid_channels].to(selected_logits.dtype)
        if not torch.isfinite(selected_logits).all():
            raise ValueError("Verified logits must be finite")
        if not torch.isfinite(selected_targets).all():
            raise ValueError("Verified targets must be finite")
        if ((selected_targets < 0) | (selected_targets > 1)).any():
            raise ValueError("Verified targets must be in [0,1]")
        if selected_logits.shape[0] == 0:
            # Empty selection still has a gradient connection to the logits.
            return selected_logits.sum(dim=(1, 2))
        # Promote AMP outputs to fp32 without narrowing genuine fp64 inputs.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            bce = F.binary_cross_entropy_with_logits(
                selected_logits, selected_targets, reduction="none"
            ).mean(dim=(1, 2))
            probabilities = selected_logits.sigmoid()
            intersection = (probabilities * selected_targets).sum(dim=(1, 2))
            denominator = probabilities.sum(dim=(1, 2)) + selected_targets.sum(
                dim=(1, 2)
            )
            dice = (2 * intersection + self.epsilon) / (denominator + self.epsilon)
            return self.bce_weight * bce + self.soft_dice_weight * (1 - dice)

    def forward(
        self, logits: Tensor, targets: Tensor, valid_channels: Tensor
    ) -> Tensor:
        losses = self._pair_losses(logits, targets, valid_channels)
        return losses.mean() if losses.numel() else losses.sum()


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and Torch before model construction.

    Deterministic algorithms are requested, not silently replaced with an
    approximate nondeterministic implementation. Reproducibility across Torch
    releases, hardware platforms or different worker counts is not promised.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _reject_holdout(batch: Mapping[str, Any]) -> None:
    """Reject explicitly marked final-test data without interpreting dataset IDs."""
    for key, value in batch.items():
        if key == "split":
            values = value if isinstance(value, (list, tuple)) else [value]
            for split in values:
                if isinstance(split, str):
                    normalized = split.strip().lower().replace("-", "_")
                    if "holdout" in normalized or "test" in normalized.split("_"):
                        raise ValueError(
                            "Holdout/test batches cannot be used during fit"
                        )
        elif key == "metadata":
            entries = value if isinstance(value, (list, tuple)) else [value]
            for entry in entries:
                if isinstance(entry, Mapping):
                    _reject_holdout(entry)


def _generators(loader: Any) -> dict[str, torch.Generator]:
    result: dict[str, torch.Generator] = {}
    seen: set[int] = set()
    for name, obj in (
        ("loader", loader),
        ("sampler", getattr(loader, "sampler", None)),
        ("batch_sampler", getattr(loader, "batch_sampler", None)),
        (
            "batch_sampler.sampler",
            getattr(getattr(loader, "batch_sampler", None), "sampler", None),
        ),
    ):
        generator = getattr(obj, "generator", None)
        if isinstance(generator, torch.Generator) and id(generator) not in seen:
            result[name] = generator
            seen.add(id(generator))
    return result


def _check_loader(loader: Any) -> None:
    if getattr(loader, "persistent_workers", False):
        raise ValueError(
            "persistent_workers=True cannot provide exact checkpoint RNG restoration"
        )


def _rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError(
                "Exact CUDA RNG restoration requires the same device count"
            )
        torch.cuda.set_rng_state_all(state["cuda"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def _atomic_save(payload: Mapping[str, Any], destination: Path) -> None:
    # A temporary file on the same filesystem makes os.replace atomic.
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=".checkpoint-", delete=False
        ) as file:
            temporary = file.name
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


class Trainer:
    """Train an existing model; data preparation and Task3 metrics are injected.

    Epoch indices, including ``best_epoch``, are zero-based. ``end_epoch`` is an
    absolute exclusive bound, allowing a pause without changing the locked
    config. The metric factory must produce a fresh accumulator per validation
    with ``update(logits, batch)`` and ``compute()`` returning ``macro_dice``
    aggregated image-wise according to the protocol; no metric is synthesized.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Mapping[str, Any],
        *,
        seed: int,
        device: str | torch.device = "cpu",
        run_dir: str | os.PathLike[str],
        metric_factory: Callable[[], Any],
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed not in config["experiment"]["seeds"]
        ):
            raise ValueError("seed must be one of config experiment.seeds")
        if not callable(metric_factory):
            raise TypeError(
                "metric_factory must construct a validation metric accumulator"
            )
        self.config = copy.deepcopy(dict(config))
        self.seed = seed
        self.metadata = copy.deepcopy(dict(metadata)) if metadata is not None else {}
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        self.run_dir = Path(run_dir)
        self.metric_factory = metric_factory
        training = self.config["training"]
        optimizer = training["optimizer"]
        scheduler = training["scheduler"]
        early_stopping = training["early_stopping"]
        loss = training["loss"]
        if optimizer["name"] != "AdamW" or loss["name"] != "bce_soft_dice":
            raise ValueError("S0 requires AdamW and bce_soft_dice")
        if not loss["ignore_unverified_channels"]:
            raise ValueError("S0 must ignore unverified annotation channels")
        if scheduler["name"] != "ReduceLROnPlateau":
            raise ValueError("S0 requires ReduceLROnPlateau")
        for settings in (scheduler, early_stopping):
            if settings["monitor"] != "val_macro_dice" or settings["mode"] != "max":
                raise ValueError(
                    "S0 scheduling and selection must maximize val_macro_dice"
                )
        self.max_epochs = training["max_epochs"]
        self.accumulation_steps = training["gradient_accumulation_steps"]
        self.patience = early_stopping["patience"]
        for name, value in (
            ("max_epochs", self.max_epochs),
            ("gradient_accumulation_steps", self.accumulation_steps),
            ("early_stopping.patience", self.patience),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_epochs > 100:
            raise ValueError("S0 permits at most 100 epochs")
        self.model = model.to(self.device)
        self.criterion = MaskedBCESoftDiceLoss(
            bce_weight=loss["bce_weight"],
            soft_dice_weight=loss["soft_dice_weight"],
            epsilon=loss["epsilon"],
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=optimizer["learning_rate"],
            weight_decay=optimizer["weight_decay"],
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=scheduler["factor"],
            patience=scheduler["patience"],
            min_lr=scheduler["min_lr"],
        )
        precision = training["precision"]
        self.amp_enabled = self.device.type == "cuda" and bool(precision["cuda_amp"])
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp_enabled and bool(precision["gradient_scaling"])
        )
        self.next_epoch = 0
        self.optimizer_steps = 0
        self.best_score = -math.inf
        self.best_epoch: int | None = None
        self.bad_epochs = 0
        self.history: list[dict[str, Any]] = []
        self._pending_loader_states: dict[str, dict[str, Tensor]] = {}

    def _batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(batch, Mapping):
            raise TypeError("Training and validation batches must be mappings")
        _reject_holdout(batch)
        for name in ("image", "masks", "valid_channels"):
            if name not in batch or not isinstance(batch[name], Tensor):
                raise TypeError(f"Batch {name!r} must be a Tensor")
        image, masks, valid = batch["image"], batch["masks"], batch["valid_channels"]
        if not image.is_floating_point():
            raise TypeError("Batch image must be floating-point")
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape) <= 0:
            raise ValueError(
                "Batch image must have shape [B,3,H,W] with positive sizes"
            )
        if masks.shape != (image.shape[0], 20, *image.shape[2:]):
            raise ValueError(
                "Batch masks must have shape [B,20,H,W] matching the image"
            )
        if masks.is_complex():
            raise TypeError("Batch masks must be real numeric tensors")
        if valid.dtype != torch.bool:
            raise TypeError("Batch valid_channels must be boolean")
        if valid.shape != (image.shape[0], 20):
            raise ValueError("Batch valid_channels must have shape [B,20]")
        if not torch.isfinite(image).all():
            raise ValueError("Batch image must be finite")
        moved = dict(batch)
        for name in ("image", "masks", "valid_channels"):
            moved[name] = batch[name].to(self.device)
        return moved

    def _autocast(self) -> Any:
        return (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.amp_enabled
            else nullcontext()
        )

    def _step(self, valid_pairs: int) -> None:
        if valid_pairs:
            self.scaler.unscale_(self.optimizer)
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(valid_pairs)
            previous_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            # GradScaler decreases its scale precisely when it skips an update.
            if (
                not self.scaler.is_enabled()
                or self.scaler.get_scale() >= previous_scale
            ):
                self.optimizer_steps += 1
        # Fully unlabelled windows must not trigger AdamW weight decay.
        self.optimizer.zero_grad(set_to_none=True)

    def _train(self, loader: Iterable[Mapping[str, Any]]) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss, total_pairs, window_pairs, window_batches = 0.0, 0, 0, 0
        for raw_batch in loader:
            batch = self._batch(raw_batch)
            pairs = int(batch["valid_channels"].sum())
            if pairs:
                with self._autocast():
                    logits = self.model(batch["image"])
                    losses = self.criterion._pair_losses(
                        logits, batch["masks"], batch["valid_channels"]
                    )
                loss_sum = losses.sum()
                self.scaler.scale(loss_sum).backward()
                total_loss += loss_sum.detach().item()
            total_pairs += pairs
            window_pairs += pairs
            window_batches += 1
            if window_batches == self.accumulation_steps:
                self._step(window_pairs)
                window_pairs, window_batches = 0, 0
        if window_batches:
            self._step(window_pairs)
        return total_loss / total_pairs if total_pairs else 0.0

    def _validate(
        self, loader: Iterable[Mapping[str, Any]]
    ) -> tuple[float, dict[str, float]]:
        accumulator = self.metric_factory()
        if not callable(getattr(accumulator, "update", None)) or not callable(
            getattr(accumulator, "compute", None)
        ):
            raise TypeError(
                "metric_factory must return an object with update and compute methods"
            )
        self.model.eval()
        total_loss, total_pairs, batches = 0.0, 0, 0
        with torch.no_grad():
            for raw_batch in loader:
                batch = self._batch(raw_batch)
                with self._autocast():
                    logits = self.model(batch["image"])
                    losses = self.criterion._pair_losses(
                        logits, batch["masks"], batch["valid_channels"]
                    )
                total_loss += losses.sum().item()
                total_pairs += losses.numel()
                batches += 1
                accumulator.update(logits.detach(), batch)
        if not batches:
            raise ValueError("Validation loader must contain at least one batch")
        computed = accumulator.compute()
        if not isinstance(computed, Mapping) or "macro_dice" not in computed:
            raise ValueError("Validation metrics must include image-wise macro_dice")
        metrics: dict[str, float] = {}
        for key, value in computed.items():
            if not isinstance(key, str):
                raise TypeError("Validation metric names must be strings")
            try:
                number = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Validation metric {key!r} must be a scalar"
                ) from error
            if "dice" in key.lower() and (
                not math.isfinite(number) or not 0 <= number <= 1
            ):
                raise ValueError(f"Validation Dice {key!r} must be finite and in [0,1]")
            metrics[f"val_{key}"] = number
        return total_loss / total_pairs if total_pairs else 0.0, metrics

    def _restore_loader(self, name: str, loader: Any) -> None:
        if name not in self._pending_loader_states:
            return
        states = self._pending_loader_states[name]
        generators = _generators(loader)
        if states.keys() != generators.keys():
            raise ValueError(f"{name} loader/sampler generators differ from checkpoint")
        for key, state in states.items():
            generators[key].set_state(state)
        del self._pending_loader_states[name]

    def fit(
        self,
        train_loader: Iterable[Mapping[str, Any]],
        val_loader: Iterable[Mapping[str, Any]],
        *,
        end_epoch: int | None = None,
    ) -> list[dict[str, Any]]:
        stop = self.max_epochs if end_epoch is None else end_epoch
        if (
            isinstance(stop, bool)
            or not isinstance(stop, int)
            or not 0 <= stop <= self.max_epochs
        ):
            raise ValueError(
                "end_epoch must be an absolute exclusive bound within max_epochs"
            )
        if stop < self.next_epoch:
            raise ValueError("end_epoch precedes the next epoch")
        for loader in (train_loader, val_loader):
            _check_loader(loader)
        self._restore_loader("train", train_loader)
        self._restore_loader("val", val_loader)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(self.next_epoch, stop):
            if self.bad_epochs >= self.patience:
                break
            train_loss = self._train(train_loader)
            val_loss, metrics = self._validate(val_loader)
            score = metrics["val_macro_dice"]
            self.scheduler.step(score)
            improved = score > self.best_score
            if improved:
                self.best_score, self.best_epoch, self.bad_epochs = score, epoch, 0
            else:
                self.bad_epochs += 1
            self.next_epoch = epoch + 1
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    **metrics,
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                    "optimizer_steps": self.optimizer_steps,
                }
            )
            payload = self._checkpoint(train_loader, val_loader)
            _atomic_save(payload, self.run_dir / "last.pt")
            if improved:
                _atomic_save(payload, self.run_dir / "best.pt")
        return copy.deepcopy(self.history)

    def _checkpoint(self, train_loader: Any, val_loader: Any) -> dict[str, Any]:
        return {
            "format_version": 1,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "next_epoch": self.next_epoch,
            "optimizer_steps": self.optimizer_steps,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "history": self.history,
            "config": self.config,
            "seed": self.seed,
            "metadata": self.metadata,
            "rng": _rng_state(),
            "loader_generators": {
                name: {
                    key: generator.get_state()
                    for key, generator in _generators(loader).items()
                }
                for name, loader in (("train", train_loader), ("val", val_loader))
            },
        }

    @staticmethod
    def _data_hashes(
        metadata: Mapping[str, Any], path: tuple[str, ...] = ()
    ) -> dict[tuple[str, ...], Any]:
        """Find supplied dataset/split hash fields, including nested metadata."""
        hashes: dict[tuple[str, ...], Any] = {}
        for key, value in metadata.items():
            field = (*path, str(key))
            if isinstance(value, Mapping):
                hashes.update(Trainer._data_hashes(value, field))
            else:
                name = ".".join(field).lower()
                if ("dataset" in name or "split" in name) and (
                    "hash" in name or "sha256" in name
                ):
                    hashes[field] = value
        return hashes

    def load_checkpoint(
        self, path: str | os.PathLike[str], *, train_loader: Any = None
    ) -> None:
        """Restore a trusted local full-state checkpoint, initially loaded on CPU.

        Config, seed and supplied dataset/split hashes are compared before any
        model/optimizer/RNG mutation. Task4 remains responsible for verifying
        provenance fields not supplied in ``metadata``.
        Omitted loader generator restoration is deferred until ``fit``. Optimizer
        loading lets PyTorch cast moment tensors to the parameter device while
        preserving the special CPU step counters used by ordinary AdamW.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint["config"] != self.config or checkpoint["seed"] != self.seed:
            raise ValueError("Checkpoint config and seed must exactly match this run")
        if checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format")
        saved_hashes = self._data_hashes(checkpoint["metadata"])
        for field, expected in self._data_hashes(self.metadata).items():
            if field not in saved_hashes or saved_hashes[field] != expected:
                raise ValueError(
                    f"Checkpoint dataset/split hash differs at {'.'.join(field)}"
                )
        if train_loader is not None:
            _check_loader(train_loader)
            if (
                checkpoint["loader_generators"]["train"].keys()
                != _generators(train_loader).keys()
            ):
                raise ValueError(
                    "train loader/sampler generators differ from checkpoint"
                )
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        self.next_epoch = checkpoint["next_epoch"]
        self.optimizer_steps = checkpoint["optimizer_steps"]
        self.best_score = checkpoint["best_score"]
        self.best_epoch = checkpoint["best_epoch"]
        self.bad_epochs = checkpoint["bad_epochs"]
        self.history = copy.deepcopy(checkpoint["history"])
        self.metadata = copy.deepcopy(checkpoint["metadata"])
        self._pending_loader_states = checkpoint["loader_generators"]
        if train_loader is not None:
            self._restore_loader("train", train_loader)
        self.optimizer.zero_grad(set_to_none=True)
        _restore_rng(checkpoint["rng"])
