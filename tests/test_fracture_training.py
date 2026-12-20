"""Exercise the stage lifecycle with a CPU-only, stateful detector double."""

import runpy
from pathlib import Path

import pytest
import torch
from torch import nn

from ribmapx.detection import pipeline, trainer
from ribmapx.detection.data import SyntheticDataset, make_loader
from ribmapx.detection.release import file_sha, read_json


class _Toy(nn.Module):
    def __init__(self, config: dict, *, pretrained: bool) -> None:
        super().__init__()
        assert not pretrained
        self.weight = nn.Parameter(torch.rand(1))
        self.register_buffer("seen", torch.zeros(1, dtype=torch.long))

    def forward(self, images: list, targets: list | None = None) -> dict | list:
        if self.training:
            self.seen.add_(1)
            return {"toy": (self.weight - images[0].mean()).square().sum()}
        return [
            {
                "boxes": torch.zeros((0, 4)),
                "scores": torch.zeros(0),
                "labels": torch.zeros(0),
            }
        ]


@pytest.fixture
def toy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "FractureDetector", _Toy)


def run(root: Path, condition: str = "F1", **kwargs: object) -> dict:
    return pipeline.run_pipeline(
        condition, 1, device="cpu", smoke="offline", runs=root, **kwargs
    )


def checkpoint(path: Path) -> dict:
    return torch.load(path, weights_only=True, map_location="cpu")


def test_compare_verifies_paired_run_and_best(tmp_path: Path, toy: None) -> None:
    compare = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/compare_fracture.py")
    )["compare"]
    f0 = tmp_path / run(tmp_path, "F0")["identity"]["run_id"]
    f1 = tmp_path / run(tmp_path, "F1")["identity"]["run_id"]
    result = compare(f0, f1)
    assert result["scope"] == "synthetic_only"
    assert result["metrics"]["recall"]["F1_minus_F0"] == 0
    assert result["metrics"]["precision"]["F1_minus_F0"] is None
    with pytest.raises(ValueError, match="condition"):
        compare(f1, f0)
    (f1 / "pretrain/best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        compare(f0, f1)


def test_best_not_last_and_fresh_optimizer(tmp_path: Path, toy: None) -> None:
    full = run(tmp_path)
    assert full["status"] == "completed"
    run_dir = tmp_path / full["identity"]["run_id"]
    a, b = run_dir / "pretrain", run_dir / "finetune"
    # All scores zero. The first epoch must still win the tie.
    assert checkpoint(a / "best.pt")["model"]["seen"].item() == 3
    assert checkpoint(a / "last.pt")["model"]["seen"].item() == 6
    assert checkpoint(b / "best.pt")["model"]["seen"].item() == 6
    state = checkpoint(b / "last.pt")
    assert state["model"]["seen"].item() == 9
    assert state["optimizer"]["state"][0]["step"] == 4
    assert state["optimizer"]["param_groups"][0]["lr"] == 0.0001
    assert state["identity"]["source_sha256"] == file_sha(a / "best.pt")
    assert state["history"][0]["training"]["steps"] == 2
    assert file_sha(b / "best.pt") == full["stages"]["finetune"]["best_sha256"]
    assert (b / "training_history.csv").is_file() and (b / "training.log").is_file()
    with pytest.raises(FileExistsError):
        run(tmp_path)
    with pytest.raises(ValueError, match="completed"):
        run(tmp_path, resume=True)


def test_resume_reproduces_history_and_parameters(tmp_path: Path, toy: None) -> None:
    run(tmp_path / "control", "F0")
    assert run(tmp_path, "F0", end_epoch=1)["status"] == "paused"
    with pytest.raises(ValueError, match="Mismatch"):
        run(tmp_path, "F0", resume=True, workers=2)
    assert run(tmp_path, "F0", resume=True)["status"] == "completed"
    path = Path("SMOKE-DET-F0-42-001/finetune/last.pt")
    expected, resumed = (
        checkpoint(tmp_path / "control" / path),
        checkpoint(tmp_path / path),
    )
    assert expected["history"] == resumed["history"]
    for key in ("weight", "seen"):
        assert torch.equal(expected["model"][key], resumed["model"][key])
    for key in ("cpu", "train", "val"):
        assert torch.equal(expected["rng"][key], resumed["rng"][key])


def test_reject_changed_checkpoint(tmp_path: Path, toy: None) -> None:
    info = run(tmp_path, end_epoch=1)
    root = tmp_path / info["identity"]["run_id"]
    (root / "pretrain/last.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        run(tmp_path, resume=True)
    assert not (root / "finetune").exists()
    assert read_json(root / "pipeline_metadata.json")["status"] == "failed"


def test_primary_then_secondary_selection(
    tmp_path: Path, toy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = trainer.validate
    keys = iter([(0.5, 0.15, 0.1), (0.5, 0.2, 0.15), (0.4, 0.9, 0.8)])

    def measure(*args: object) -> dict:
        metrics = baseline(*args)
        metrics.update(zip(["froc_mean", "ap50", "map_50_95"], next(keys), strict=True))
        return metrics

    monkeypatch.setattr(trainer, "validate", measure)
    config = pipeline._recipe("offline")
    config["training"]["finetune"]["epochs"] = 3
    state = trainer.fit(
        _Toy(config, pretrained=False),
        make_loader(SyntheticDataset("train", config, "finetune")),
        make_loader(SyntheticDataset("val", config, "finetune")),
        config,
        {"stage": "finetune"},
        tmp_path,
        torch.device("cpu"),
    )
    assert state["best_epoch"] == 1
    assert checkpoint(tmp_path / "best.pt")["validation"]["ap50"] == 0.2


def test_actual_size_of_short_accumulation_window() -> None:
    class Linear(_Toy):
        def forward(self, images: list, targets: list | None = None) -> dict:
            return {"loss": self.weight.sum()}

    config = pipeline._recipe("offline")
    model = Linear(config, pretrained=False)
    start = model.weight.item()
    result = trainer.train_epoch(
        model,
        make_loader(SyntheticDataset("train", config, "pretrain")),
        torch.optim.SGD(model.parameters(), lr=0.1),
        torch.amp.GradScaler("cuda", enabled=False),
        torch.device("cpu"),
        2,
    )
    assert result["steps"] == 2
    assert start - model.weight.item() == pytest.approx(0.2)
