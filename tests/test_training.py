"""Offline CPU contract tests for S0 training; no patient data or pretrained weights."""

import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler

from ribmapx.segmentation.trainer import (
    MaskedBCESoftDiceLoss,
    Trainer,
    seed_everything,
)


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[1] / "configs/segmentation/s0.yaml"
    return yaml.safe_load(path.read_text())


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class ImageMacroDice:
    """Protocol metric injected locally, not a replacement Task3 implementation."""

    def __init__(self):
        self.image_scores = []

    def update(self, logits, batch):
        predictions = logits.detach().cpu() >= 0  # sigmoid threshold 0.50
        targets = batch["masks"].detach().cpu()
        valid = batch["valid_channels"].detach().cpu()
        for prediction, target, verified in zip(predictions, targets, valid):
            scores = []
            for channel in torch.where(verified)[0]:
                truth = target[channel] > 0
                if not truth.any():
                    continue  # Confirmed absent ribs are not primary-Dice cases.
                predicted = prediction[channel]
                intersection = (predicted & truth).sum().item()
                denominator = predicted.sum().item() + truth.sum().item()
                scores.append(2 * intersection / denominator)
            if scores:
                self.image_scores.append(sum(scores) / len(scores))

    def compute(self):
        if not self.image_scores:
            raise ValueError("Validation has no positive verified ribs")
        return {"macro_dice": sum(self.image_scores) / len(self.image_scores)}


class TinySegmenter(nn.Module):
    def __init__(self, dropout=0.0, bias=None):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Conv2d(3, 20, kernel_size=1)
        if bias is not None:
            with torch.no_grad():
                self.head.weight.zero_()
                self.head.bias.fill_(bias)

    def forward(self, image):
        return self.head(self.dropout(image))


def batch(index=0, size=1, *, valid_count=3, positive=True):
    generator = torch.Generator().manual_seed(900 + index)
    image = torch.randn(size, 3, 2, 2, generator=generator)
    masks = torch.randint(0, 2, (size, 20, 2, 2), generator=generator).float()
    masks[:, :, 0, 0] = 1 if positive else 0
    if not positive:
        masks.zero_()
    valid = torch.zeros(size, 20, dtype=torch.bool)
    for row in range(size):
        valid[row, : min(20, valid_count + row)] = True
    if valid_count == 0:
        valid.zero_()
    masks[~valid] = float("nan")
    return {"image": image, "masks": masks, "valid_channels": valid}


def make_trainer(model, config, run_dir, *, seed=42, metadata=None):
    return Trainer(
        model,
        deepcopy(config),
        seed=seed,
        device="cpu",
        run_dir=run_dir,
        metric_factory=ImageMacroDice,
        metadata=metadata,
    )


def assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_nested_equal(left, right)
    else:
        assert actual == expected


def test_masked_loss_matches_per_channel_formula_and_backward():
    logits = torch.linspace(-2, 2, 160, dtype=torch.float64).reshape(2, 20, 2, 2)
    targets = (torch.arange(160).reshape(2, 20, 2, 2) % 3 == 0).double()
    valid = torch.zeros(2, 20, dtype=torch.bool)
    valid[0, [0, 1]] = True
    valid[1, [0, 4, 19]] = True
    # Channels 0 and 1 can be simultaneously positive: no softmax/argmax labels.
    targets[0, :2, 0, 0] = 1
    logits.requires_grad_()
    selected_logits, selected_targets = logits[valid], targets[valid]
    probability = selected_logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(
        selected_logits, selected_targets, reduction="none"
    ).mean(dim=(-2, -1))
    dice_loss = 1 - (2 * (probability * selected_targets).sum(dim=(-2, -1)) + 1e-6) / (
        probability.sum(dim=(-2, -1)) + selected_targets.sum(dim=(-2, -1)) + 1e-6
    )
    expected = (0.3 * bce + 0.7 * dice_loss).mean()
    actual = MaskedBCESoftDiceLoss(0.3, 0.7)(logits, targets, valid)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    actual_gradient = torch.autograd.grad(actual, logits, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(
        actual_gradient, expected_gradient, rtol=1e-12, atol=1e-12
    )
    assert torch.count_nonzero(actual_gradient[~valid]) == 0
    assert torch.count_nonzero(actual_gradient[valid]) > 0


def test_invalid_nan_channels_never_influence_loss_or_gradients():
    sample = batch(size=2)
    valid, targets = sample["valid_channels"], sample["masks"]
    clean = torch.linspace(-1, 1, targets.numel()).reshape_as(targets).requires_grad_()
    contaminated = clean.detach().clone()
    contaminated[~valid] = float("nan")
    contaminated.requires_grad_()
    loss_fn = MaskedBCESoftDiceLoss()
    baseline = loss_fn(clean, targets, valid)
    actual = loss_fn(contaminated, targets, valid)
    baseline.backward()
    actual.backward()
    torch.testing.assert_close(actual, baseline)
    torch.testing.assert_close(contaminated.grad, clean.grad)
    assert torch.isfinite(contaminated.grad).all()
    assert torch.count_nonzero(contaminated.grad[~valid]) == 0


def test_all_invalid_loss_is_differentiable_zero_even_with_nan():
    logits = torch.full((2, 20, 2, 2), float("nan"), requires_grad=True)
    targets = torch.full_like(logits, float("nan"))
    loss = MaskedBCESoftDiceLoss()(
        logits, targets, torch.zeros(2, 20, dtype=torch.bool)
    )
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize(
    "problem",
    [
        "target_shape",
        "channel_count",
        "valid_shape",
        "valid_dtype",
        "logit_dtype",
        "target_nan",
        "target_range",
        "logit_inf",
    ],
)
def test_loss_rejects_invalid_verified_inputs(problem):
    logits = torch.zeros(1, 20, 2, 2)
    targets = torch.zeros_like(logits)
    valid = torch.ones(1, 20, dtype=torch.bool)
    if problem == "target_shape":
        targets = targets[:, :, :, :1]
    elif problem == "channel_count":
        logits, targets, valid = logits[:, :19], targets[:, :19], valid[:, :19]
    elif problem == "valid_shape":
        valid = valid.squeeze(0)
    elif problem == "valid_dtype":
        valid = valid.float()
    elif problem == "logit_dtype":
        logits = logits.long()
    elif problem == "target_nan":
        targets[0, 0, 0, 0] = float("nan")
    elif problem == "target_range":
        targets[0, 0, 0, 0] = 2
    elif problem == "logit_inf":
        logits[0, 0, 0, 0] = float("inf")
    with pytest.raises((ValueError, TypeError)):
        MaskedBCESoftDiceLoss()(logits, targets, valid)


def test_tiny_segmentation_forward_backward_and_adamw_update(config):
    seed_everything(42)
    model = TinySegmenter()
    sample = batch(size=2)
    before = deepcopy(model.state_dict())
    logits = model(sample["image"])
    assert logits.shape == sample["masks"].shape
    loss = MaskedBCESoftDiceLoss()(logits, sample["masks"], sample["valid_channels"])
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert model.head.weight.grad.abs().sum() > 0
    settings = config["training"]["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    optimizer.step()
    assert not torch.equal(model.head.weight, before["head.weight"])


def test_unlabeled_windows_do_not_apply_adamw_decay(config, tmp_path):
    seed_everything(42)
    model = nn.Sequential(nn.BatchNorm2d(3), TinySegmenter(bias=0.3))
    before = deepcopy(model.state_dict())
    trainer = make_trainer(model, config, tmp_path)
    history = trainer.fit([batch(valid_count=0)] * 18, [batch()], end_epoch=1)
    assert trainer.optimizer_steps == 0
    assert history[0]["train_loss"] == 0
    assert_nested_equal(model.state_dict(), before)
    # An unlabeled epoch must not contaminate the next supervised epoch.
    trainer.fit([batch()], [batch()], end_epoch=2)
    assert trainer.optimizer_steps == 1
    assert not torch.equal(model[1].head.bias, before["1.head.bias"])
    assert model[0].num_batches_tracked.item() == 1


def test_accumulation_matches_concatenated_supervised_windows(config, tmp_path):
    seed_everything(42)
    model = TinySegmenter()
    reference = deepcopy(model)
    microbatches = [batch(i, 1 + i % 3, valid_count=1 + i % 7) for i in range(18)]
    microbatches[7] = batch(7, size=2, valid_count=0)
    trainer = make_trainer(model, config, tmp_path)
    settings = config["training"]["optimizer"]
    optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    criterion = MaskedBCESoftDiceLoss()
    weighted_loss, channel_count = 0.0, 0
    window_size = config["training"]["gradient_accumulation_steps"]
    for start in range(0, len(microbatches), window_size):
        window = microbatches[start : start + window_size]
        combined = {key: torch.cat([item[key] for item in window]) for key in window[0]}
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(
            reference(combined["image"]), combined["masks"], combined["valid_channels"]
        )
        count = combined["valid_channels"].sum().item()
        weighted_loss += loss.item() * count
        channel_count += count
        loss.backward()
        optimizer.step()
    history = trainer.fit(microbatches, [batch()], end_epoch=1)
    assert trainer.optimizer_steps == 2
    assert history[0]["train_loss"] == pytest.approx(
        weighted_loss / channel_count, abs=2e-7
    )
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
        actual_state = trainer.optimizer.state[actual]
        expected_state = optimizer.state[expected]
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                actual_state[key], expected_state[key], rtol=2e-5, atol=1e-10
            )
    assert all(
        parameter.grad is None or not parameter.grad.any()
        for parameter in model.parameters()
    )


class RandomizedTrainingImages(Dataset):
    """All three RNGs affect optimization, so restoring only Torch is insufficient."""

    def __init__(self):
        self.seen = []

    def __len__(self):
        return 19  # Includes a short accumulation window every epoch.

    def __getitem__(self, index):
        self.seen.append(index)
        offset = random.random() + float(np.random.uniform(-1, 1))
        image = torch.rand(3, 2, 2) + offset
        masks = (torch.rand(20, 2, 2) > 0.4).float()
        masks[:, 0, 0] = 1
        valid = torch.arange(20) < (1 + index % 8)
        masks[~valid] = float("nan")
        return {
            "image": image,
            "masks": masks,
            "valid_channels": valid,
            "sample_id": index,
        }


def shuffled_loader(seed):
    dataset = RandomizedTrainingImages()
    sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
    return DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed + 1),
    )


def random_draws():
    return random.random(), np.random.rand(3), torch.rand(3)


def test_checkpoint_resume_matches_uninterrupted_randomized_training(config, tmp_path):
    metadata = {"dataset_sha256": "synthetic-offline", "run_id": "resume-contract"}
    seed_everything(42)
    full_model = TinySegmenter(dropout=0.25)
    full_loader = shuffled_loader(123)
    full = make_trainer(full_model, config, tmp_path / "full", metadata=metadata)
    full_history = full.fit(full_loader, [batch(101)], end_epoch=4)
    expected_rng = random_draws()

    seed_everything(42)
    paused_model = TinySegmenter(dropout=0.25)
    paused_loader = shuffled_loader(123)
    paused = make_trainer(paused_model, config, tmp_path / "paused", metadata=metadata)
    paused.fit(paused_loader, [batch(101)], end_epoch=2)
    pause_rng = random_draws()
    # Checkpoint files are trusted, locally generated full-state training files.
    payload = torch.load(
        tmp_path / "paused/last.pt", map_location="cpu", weights_only=False
    )
    assert payload["config"] == config
    assert payload["seed"] == 42
    assert payload["metadata"] == metadata

    seed_everything(2026)  # Deliberately destroy all live RNG and loader state.
    resumed_model = TinySegmenter(dropout=0.25)
    resumed_loader = shuffled_loader(9876)
    resumed = make_trainer(resumed_model, config, tmp_path / "resumed")
    resumed.load_checkpoint(tmp_path / "paused/last.pt", train_loader=resumed_loader)
    assert_nested_equal(random_draws(), pause_rng)
    assert resumed.next_epoch == paused.next_epoch == 2
    assert resumed.optimizer_steps == paused.optimizer_steps == 4
    assert_nested_equal(resumed.optimizer.state_dict(), paused.optimizer.state_dict())
    assert_nested_equal(resumed.scheduler.state_dict(), paused.scheduler.state_dict())
    assert_nested_equal(resumed.scaler.state_dict(), paused.scaler.state_dict())
    assert resumed.amp_enabled is False
    # Undo our diagnostic RNG draws by reloading before continuing the run.
    resumed.load_checkpoint(tmp_path / "paused/last.pt", train_loader=resumed_loader)
    resumed_history = resumed.fit(resumed_loader, [batch(101)], end_epoch=4)

    assert resumed_loader.dataset.seen == full_loader.dataset.seen[2 * 19 :]
    assert_nested_equal(resumed_model.state_dict(), full_model.state_dict())
    assert_nested_equal(resumed.optimizer.state_dict(), full.optimizer.state_dict())
    assert_nested_equal(resumed.scheduler.state_dict(), full.scheduler.state_dict())
    assert_nested_equal(resumed.scaler.state_dict(), full.scaler.state_dict())
    assert resumed_history == full_history
    assert (
        resumed.next_epoch,
        resumed.optimizer_steps,
        resumed.best_score,
        resumed.best_epoch,
        resumed.bad_epochs,
    ) == (
        full.next_epoch,
        full.optimizer_steps,
        full.best_score,
        full.best_epoch,
        full.bad_epochs,
    )
    assert_nested_equal(random_draws(), expected_rng)
    resumed_payload = torch.load(
        tmp_path / "resumed/last.pt", map_location="cpu", weights_only=False
    )
    assert resumed_payload["metadata"] == metadata


def constant_sample(*, positive):
    sample = batch(valid_count=1, positive=positive)
    sample["image"].zero_()
    sample["masks"][sample["valid_channels"]] = float(positive)
    return sample


def test_best_checkpoint_plateau_scheduler_and_early_stop_survive_resume(
    config, tmp_path
):
    # AdamW takes the first rib bias from positive to negative at epoch 1.
    # Thus validation really changes from perfect to missed positive rib, not
    # a fabricated metric sequence unrelated to segmentation predictions.
    seed_everything(42)
    model = TinySegmenter(bias=0.00015)
    trainer = make_trainer(model, config, tmp_path / "first")
    train, val = [constant_sample(positive=False)], [constant_sample(positive=True)]
    history = trainer.fit(train, val, end_epoch=8)
    assert [row["val_macro_dice"] for row in history] == [1.0] + [0.0] * 7
    assert trainer.best_epoch == 0
    assert trainer.bad_epochs == 7
    initial_lr = config["training"]["optimizer"]["learning_rate"]
    factor = config["training"]["scheduler"]["factor"]
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(initial_lr * factor)

    restored_model = TinySegmenter()
    restored = make_trainer(restored_model, config, tmp_path / "continued")
    restored.load_checkpoint(tmp_path / "first/last.pt")
    assert restored.best_epoch == trainer.best_epoch
    assert restored.bad_epochs == trainer.bad_epochs
    assert_nested_equal(restored.scheduler.state_dict(), trainer.scheduler.state_dict())
    restored.fit(train, val)
    patience = config["training"]["early_stopping"]["patience"]
    assert restored.next_epoch == 1 + patience
    assert restored.bad_epochs == patience
    assert restored.best_score == 1.0
    assert restored.best_epoch == 0
    assert restored.optimizer_steps == 1 + patience
    assert restored.optimizer.param_groups[0]["lr"] == pytest.approx(
        initial_lr * factor**3
    )

    selected_model, last_model = TinySegmenter(), TinySegmenter()
    selected = make_trainer(selected_model, config, tmp_path / "selected")
    selected.load_checkpoint(tmp_path / "first/best.pt")
    last = make_trainer(last_model, config, tmp_path / "last")
    last.load_checkpoint(tmp_path / "continued/last.pt")
    image = val[0]["image"]
    assert (selected_model(image)[:, 0] >= 0).all()
    assert (last_model(image)[:, 0] < 0).all()
    assert selected.next_epoch == 1
    assert last.next_epoch == 1 + patience
    # Resuming an already early-stopped run must not perform another update.
    state = deepcopy(last_model.state_dict())
    last.fit(train, val)
    assert last.next_epoch == 1 + patience
    assert_nested_equal(last_model.state_dict(), state)


def test_validation_uses_image_macro_and_fresh_accumulator(config, tmp_path):
    model = TinySegmenter(bias=-1)
    with torch.no_grad():
        model.head.bias[0] = 1
    trainer = make_trainer(model, config, tmp_path)
    one_rib = constant_sample(positive=True)
    three_ribs = constant_sample(positive=True)
    three_ribs["valid_channels"][:, :3] = True
    three_ribs["masks"][:, :3] = 1
    history = trainer.fit([batch(valid_count=0)], [one_rib, three_ribs], end_epoch=1)
    assert history[0]["val_macro_dice"] == pytest.approx((1 + 1 / 3) / 2)
    history = trainer.fit([batch(valid_count=0)], [one_rib], end_epoch=2)
    assert history[-1]["val_macro_dice"] == 1.0


@pytest.mark.parametrize(
    "mismatch", ["config", "seed", "dataset_sha256", "split_sha256"]
)
def test_resume_rejects_mismatched_run_before_mutating_live_state(
    config, tmp_path, mismatch
):
    seed_everything(42)
    config = deepcopy(config)
    if mismatch == "seed":
        config["experiment"]["seeds"] = [42, 123]
    metadata = {"dataset_sha256": "dataset-v1", "split_sha256": "split-v1"}
    original = make_trainer(
        TinySegmenter(), config, tmp_path / "original", metadata=metadata
    )
    original.fit([batch()], [batch()], end_epoch=1)
    changed = deepcopy(config)
    if mismatch == "config":
        changed["training"]["optimizer"]["learning_rate"] *= 2
    seed = 123 if mismatch == "seed" else 42
    changed_metadata = deepcopy(metadata)
    if mismatch in changed_metadata:
        changed_metadata[mismatch] = "different-data-or-split"
    model = TinySegmenter()
    candidate = make_trainer(
        model, changed, tmp_path / "candidate", seed=seed, metadata=changed_metadata
    )
    before_model = deepcopy(model.state_dict())
    before_optimizer = deepcopy(candidate.optimizer.state_dict())
    before_scheduler = deepcopy(candidate.scheduler.state_dict())
    before_rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state().clone(),
    )
    with pytest.raises(ValueError):
        candidate.load_checkpoint(tmp_path / "original/last.pt")
    assert_nested_equal(model.state_dict(), before_model)
    assert_nested_equal(candidate.optimizer.state_dict(), before_optimizer)
    assert_nested_equal(candidate.scheduler.state_dict(), before_scheduler)
    assert_nested_equal(
        (random.getstate(), np.random.get_state(), torch.get_rng_state()), before_rng
    )
    assert candidate.next_epoch == 0
    assert candidate.optimizer_steps == 0


@pytest.mark.parametrize("which_loader", ["train", "validation"])
def test_training_rejects_holdout_batches(config, tmp_path, which_loader):
    trainer = make_trainer(TinySegmenter(), config, tmp_path)
    forbidden = batch()
    forbidden["split"] = "holdout" if which_loader == "train" else "test"
    train = [forbidden] if which_loader == "train" else [batch()]
    val = [forbidden] if which_loader == "validation" else [batch()]
    with pytest.raises(ValueError):
        trainer.fit(train, val, end_epoch=1)


def test_exact_resume_rejects_persistent_workers(config, tmp_path):
    trainer = make_trainer(TinySegmenter(), config, tmp_path)
    loader = DataLoader(
        RandomizedTrainingImages(), batch_size=1, num_workers=1, persistent_workers=True
    )
    with pytest.raises(ValueError):
        trainer.fit(loader, [batch()], end_epoch=1)


def test_train_s0_smoke_test_end_to_end(tmp_path):
    import sys

    root_dir = str(Path(__file__).resolve().parents[1])
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

    from scripts.train_s0 import run_training

    runs_root = tmp_path / "runs"
    test_args = [
        "train_s0.py",
        "--config",
        str(Path(__file__).resolve().parents[1] / "configs/segmentation/s0.yaml"),
        "--smoke-test",
        "--output-dir",
        str(runs_root),
        "--max-epochs",
        "1",
    ]
    old_argv = sys.argv
    try:
        sys.argv = test_args
        ret = run_training()
        assert ret == 0
    finally:
        sys.argv = old_argv

    runs = [d for d in runs_root.iterdir() if d.is_dir()]
    assert len(runs) == 1
    run_dir = runs[0]
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "last.pt").exists()
    assert (run_dir / "resolved_config.yaml").exists()
    assert (run_dir / "run_metadata.json").exists()
    assert (run_dir / "training_history.csv").exists()
    assert (run_dir / "train.log").exists()
