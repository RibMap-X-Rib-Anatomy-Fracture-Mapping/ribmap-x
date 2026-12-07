"""Offline S1 integration contracts with real training, metrics and optimizers."""

import csv
import hashlib
import json
import logging
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn
from torch.optim.optimizer import register_optimizer_step_pre_hook

from ribmapx.segmentation import s1
from ribmapx.segmentation.trainer import seed_everything

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/segmentation/s1.yaml"


class TinySegmenter(nn.Module):
    """Learn every component; dropout also exercises resumed Torch RNG state."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, kernel_size=1)
        self.decoder = nn.Conv2d(4, 4, kernel_size=1)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Conv2d(4, 20, kernel_size=1)
        with torch.no_grad():
            self.head.weight.mul_(0.01)
            # Predictions stay positive while weights learn: epoch 0 is the
            # genuine best Dice tie, and epoch 1 has different last weights.
            self.head.bias.fill_(1.0)

    def forward(self, image):
        features = torch.tanh(self.decoder(torch.tanh(self.encoder(image))))
        return self.head(self.dropout(features))


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_models(monkeypatch):
    records = []

    def build_model(config, *, pretrained=True):
        model = TinySegmenter()
        record = {
            "model": model,
            "stage": config["experiment"]["id"],
            "constructed": deepcopy(model.state_dict()),
            "first_train": None,
        }

        def observe_first_train(module, args):
            if module.training and record["first_train"] is None:
                record["first_train"] = deepcopy(module.state_dict())

        model.register_forward_pre_hook(observe_first_train)
        records.append(record)
        return model

    monkeypatch.setattr(s1, "build_model", build_model)
    return records


def run(run_dir, **kwargs):
    return s1.run_pipeline(
        CONFIG, run_dir=run_dir, device="cpu", smoke_test=True, **kwargs
    )


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(path):
    # Only trusted, locally generated full-state checkpoints are unpickled.
    return torch.load(path, map_location="cpu", weights_only=False)


def snapshot(directory):
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_nested_equal(actual[key], value)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_nested_equal(left, right)
    else:
        assert actual == expected


def assert_training_equal(actual_dir, expected_dir):
    for name in ("best.pt", "last.pt"):
        actual = load_checkpoint(actual_dir / name)
        expected = load_checkpoint(expected_dir / name)
        for key in (
            "model",
            "optimizer",
            "scheduler",
            "scaler",
            "history",
            "next_epoch",
            "optimizer_steps",
            "best_epoch",
            "best_score",
            "bad_epochs",
            "rng",
            "loader_generators",
        ):
            assert_nested_equal(actual[key], expected[key])
    assert load_json(actual_dir / "history.json") == load_json(
        expected_dir / "history.json"
    )


def test_both_stages_transfer_best_full_model_and_start_fresh_adamw(
    tmp_path, tiny_models
):
    observations = []

    def observe_first_step(optimizer, args, kwargs):
        if not any(item["optimizer"] is optimizer for item in observations):
            observations.append(
                {"optimizer": optimizer, "initial": deepcopy(optimizer.state_dict())}
            )

    handle = register_optimizer_step_pre_hook(observe_first_step)
    try:
        summary = run(tmp_path / "pipeline")
    finally:
        handle.remove()

    assert summary["status"] == "completed"
    assert set(summary["stages"]) == {"pretrain", "finetune"}
    assert (
        load_json(tmp_path / "pipeline/pipeline_metadata.json")["status"] == "completed"
    )
    pretrain, finetune = tiny_models
    best_a = load_checkpoint(tmp_path / "pipeline/pretrain/best.pt")
    last_a = load_checkpoint(tmp_path / "pipeline/pretrain/last.pt")
    assert best_a["next_epoch"] == 1
    assert last_a["next_epoch"] == 2
    assert any(
        not torch.equal(best_a["model"][key], last_a["model"][key])
        for key in best_a["model"]
    )
    assert_nested_equal(finetune["first_train"], best_a["model"])
    for component in ("encoder", "decoder", "head"):
        key = f"{component}.weight"
        assert not torch.equal(best_a["model"][key], pretrain["constructed"][key])

    assert len(observations) == 2
    assert observations[0]["optimizer"] is not observations[1]["optimizer"]
    for observation, learning_rate in zip(observations, (3e-4, 1e-4)):
        assert observation["initial"]["state"] == {}
        assert observation["initial"]["param_groups"][0]["lr"] == learning_rate

    for stage, experiment in (("pretrain", "SEG-S1-PRETRAIN"), ("finetune", "SEG-S1")):
        directory = tmp_path / "pipeline" / stage
        checkpoint = load_checkpoint(directory / "last.pt")
        history = load_json(directory / "history.json")
        metadata = load_json(directory / "run_metadata.json")
        resolved = yaml.safe_load((directory / "resolved_config.yaml").read_text())
        assert checkpoint["config"] == resolved
        assert resolved["experiment"]["id"] == experiment
        assert resolved["preprocessing"]["input_size"] == [64, 64]
        assert resolved["training"]["max_epochs"] == 2
        assert resolved["training"]["gradient_accumulation_steps"] == 2
        assert [row["epoch"] for row in history] == [0, 1]
        assert checkpoint["history"] == history
        assert checkpoint["next_epoch"] == 2
        assert checkpoint["scheduler"]["last_epoch"] == checkpoint["next_epoch"]
        assert checkpoint["optimizer_steps"] == history[-1]["optimizer_steps"]
        assert history[-1]["optimizer_steps"] == 2 * history[0]["optimizer_steps"]
        for state in checkpoint["optimizer"]["state"].values():
            assert state["step"].item() == checkpoint["optimizer_steps"]
        assert metadata["status"] == "completed"
        assert metadata["synthetic"] is True
        assert metadata["seed"] == 42
        with (directory / "training_history.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [int(row["epoch"]) for row in rows] == [0, 1]
        assert [float(row["val_macro_dice"]) for row in rows] == [
            row["val_macro_dice"] for row in history
        ]
        assert (directory / "training.log").is_file()
    metadata_a = load_json(tmp_path / "pipeline/pretrain/run_metadata.json")
    metadata_b = load_json(tmp_path / "pipeline/finetune/run_metadata.json")
    assert metadata_a["initialization"] == "random_offline_synthetic"
    assert metadata_b["initialization"] == "drr_best_full_model"
    assert metadata_b["source_checkpoint"]["kind"] == "best"
    assert metadata_b["source_checkpoint"]["experiment_id"] == "SEG-S1-PRETRAIN"
    assert (
        metadata_b["source_checkpoint"]["sha256"]
        == hashlib.sha256(
            (tmp_path / "pipeline/pretrain/best.pt").read_bytes()
        ).hexdigest()
    )


@pytest.mark.parametrize("paused_stage", ["pretrain", "finetune"])
def test_epoch_boundary_resume_exactly_matches_uninterrupted_pipeline(
    tmp_path, tiny_models, paused_stage
):
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run(full)
    if paused_stage == "finetune":
        run(resumed, stage="pretrain")
        pretrain_artifacts = snapshot(resumed / "pretrain")
    summary = run(
        resumed,
        stage=paused_stage,
        resume=paused_stage == "finetune",
        end_epoch=1,
    )
    assert summary["status"] == "paused"
    paused = load_checkpoint(resumed / paused_stage / "last.pt")
    assert paused["next_epoch"] == 1
    assert [row["epoch"] for row in paused["history"]] == [0]
    seed_everything(2026)  # Resuming must not depend on live process RNG state.
    summary = run(resumed, resume=True)
    assert summary["status"] == "completed"
    for stage in ("pretrain", "finetune"):
        assert_training_equal(resumed / stage, full / stage)
    if paused_stage == "finetune":
        assert snapshot(resumed / "pretrain") == pretrain_artifacts


@pytest.mark.parametrize("resume", [False, True])
def test_completed_run_refuses_overwrite_without_changing_any_artifact(
    tmp_path, tiny_models, resume
):
    directory = tmp_path / "completed"
    run(directory)
    before = snapshot(directory)
    with pytest.raises((ValueError, FileExistsError)):
        run(directory, resume=resume)
    assert snapshot(directory) == before


@pytest.mark.parametrize(
    "artifact", ["resolved_config", "dataset_provenance", "checkpoint"]
)
def test_paused_resume_rejects_tampering_without_replacing_checkpoint(
    tmp_path, tiny_models, artifact
):
    directory = tmp_path / "paused"
    run(directory, stage="pretrain", end_epoch=1)
    stage_dir = directory / "pretrain"
    if artifact == "resolved_config":
        path = stage_dir / "resolved_config.yaml"
        config = yaml.safe_load(path.read_text())
        config["training"]["optimizer"]["learning_rate"] *= 2
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
    elif artifact == "dataset_provenance":
        path = stage_dir / "run_metadata.json"
        metadata = load_json(path)
        metadata["dataset_provenance"]["dataset_sha256"] = "0" * 64
        path.write_text(json.dumps(metadata), encoding="utf-8")
    else:
        path = stage_dir / "last.pt"
        checkpoint = load_checkpoint(path)
        checkpoint["model"]["head.bias"].add_(1)
        torch.save(checkpoint, path)
    checkpoints = {
        name: (stage_dir / name).read_bytes() for name in ("best.pt", "last.pt")
    }
    with pytest.raises(ValueError):
        run(directory, stage="pretrain", resume=True)
    assert {
        name: (stage_dir / name).read_bytes() for name in checkpoints
    } == checkpoints


def test_synthetic_checkpoint_cannot_resume_as_production(tmp_path, tiny_models):
    directory = tmp_path / "synthetic"
    run(directory, stage="pretrain", end_epoch=1)
    before = snapshot(directory / "pretrain")
    with pytest.raises(ValueError):
        s1.run_pipeline(
            CONFIG,
            run_dir=directory,
            stage="pretrain",
            device="cpu",
            smoke_test=False,
            resume=True,
        )
    assert snapshot(directory / "pretrain") == before


@pytest.mark.parametrize(
    "source_mutation", ["s0", "labels", "provenance", "last", "weights"]
)
def test_finetune_rejects_changed_or_wrong_pretrain_source(
    tmp_path, tiny_models, source_mutation
):
    directory = tmp_path / "source"
    run(directory, stage="pretrain")
    path = directory / "pretrain/best.pt"
    checkpoint = load_checkpoint(path)
    if source_mutation == "s0":
        checkpoint["config"]["experiment"]["id"] = "SEG-S0"
    elif source_mutation == "labels":
        checkpoint["config"]["data"]["label_order"].reverse()
    elif source_mutation == "provenance":
        checkpoint["metadata"]["stage"] = "finetune"
    elif source_mutation == "last":
        checkpoint = load_checkpoint(directory / "pretrain/last.pt")
    else:
        checkpoint["model"]["decoder.weight"].add_(0.25)
    torch.save(checkpoint, path)
    if source_mutation != "weights":
        # Refresh the declared bytes hash to reach semantic provenance checks;
        # these cases must not merely duplicate the checksum rejection below.
        metadata_path = directory / "pretrain/run_metadata.json"
        metadata = load_json(metadata_path)
        metadata["best_checkpoint_sha256"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        pipeline_path = directory / "pipeline_metadata.json"
        pipeline = load_json(pipeline_path)
        pipeline["stages"]["pretrain"] = metadata
        pipeline_path.write_text(json.dumps(pipeline), encoding="utf-8")
    before = snapshot(directory / "pretrain")
    with pytest.raises(ValueError):
        run(directory, stage="finetune", resume=True)
    assert snapshot(directory / "pretrain") == before
    assert not (directory / "finetune/last.pt").exists()


def test_finetune_resume_rechecks_original_source_checkpoint(tmp_path, tiny_models):
    directory = tmp_path / "source"
    run(directory, stage="pretrain")
    run(directory, stage="finetune", resume=True, end_epoch=1)
    source = directory / "pretrain/best.pt"
    checkpoint = load_checkpoint(source)
    checkpoint["model"]["head.bias"].add_(0.5)
    torch.save(checkpoint, source)
    last = (directory / "finetune/last.pt").read_bytes()
    with pytest.raises(ValueError):
        run(directory, stage="finetune", resume=True)
    assert (directory / "finetune/last.pt").read_bytes() == last


def test_failed_second_epoch_preserves_complete_checkpoint_and_recovers_exactly(
    tmp_path, tiny_models
):
    directory, full = tmp_path / "failed", tmp_path / "full"
    run(full)
    preserved = {}
    original_factory = s1.build_model

    def failing_model(config, *, pretrained=True):
        model = original_factory(config, pretrained=pretrained)
        if config["experiment"]["id"] == "SEG-S1-PRETRAIN":

            def fail_after_complete_epoch(module, args):
                last = directory / "pretrain/last.pt"
                if module.training and last.exists():
                    preserved["last"] = last.read_bytes()
                    preserved["best"] = (directory / "pretrain/best.pt").read_bytes()
                    raise RuntimeError(
                        "synthetic training interrupted after complete epoch"
                    )

            model.register_forward_pre_hook(fail_after_complete_epoch)
        return model

    # Inject only a model failure, never substitute the Trainer or optimizer.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(s1, "build_model", failing_model)
        with pytest.raises(RuntimeError, match="synthetic training interrupted"):
            run(directory)
    assert (directory / "pretrain/last.pt").read_bytes() == preserved["last"]
    assert (directory / "pretrain/best.pt").read_bytes() == preserved["best"]
    checkpoint = load_checkpoint(directory / "pretrain/last.pt")
    assert checkpoint["next_epoch"] == 1
    assert load_json(directory / "pretrain/history.json") == checkpoint["history"]
    assert load_json(directory / "pipeline_metadata.json")["status"] == "failed"
    metadata = load_json(directory / "pretrain/run_metadata.json")
    assert metadata["status"] == "failed"
    assert "synthetic training interrupted" in str(metadata["error"])
    assert run(directory, resume=True)["status"] == "completed"
    for stage in ("pretrain", "finetune"):
        assert_training_equal(directory / stage, full / stage)


@pytest.fixture
def copied_configs(tmp_path):
    orchestration = yaml.safe_load(CONFIG.read_text())
    paths = {}
    for stage in ("s0", "pretrain", "finetune"):
        key = f"{stage}_config"
        source = ROOT / orchestration[key]
        destination = tmp_path / source.name
        destination.write_text(source.read_text(), encoding="utf-8")
        orchestration[key] = str(destination)
        paths[stage] = destination
    config = tmp_path / "s1.yaml"
    config.write_text(yaml.safe_dump(orchestration), encoding="utf-8")
    return config, paths


def test_resume_rejects_changed_linked_production_config(
    tmp_path, tiny_models, copied_configs
):
    orchestration, paths = copied_configs
    directory = tmp_path / "changed-config"
    s1.run_pipeline(
        orchestration,
        run_dir=directory,
        stage="pretrain",
        device="cpu",
        smoke_test=True,
        end_epoch=1,
    )
    config = yaml.safe_load(paths["pretrain"].read_text())
    # Tracking is allowed to vary across new runs, but not within a resumed run.
    config["tracking"]["approved_hf_model_repo"] = "different/repository"
    paths["pretrain"].write_text(yaml.safe_dump(config), encoding="utf-8")
    s1.load_stage_configs(orchestration)
    last = (directory / "pretrain/last.pt").read_bytes()
    with pytest.raises(ValueError):
        s1.run_pipeline(
            orchestration,
            run_dir=directory,
            stage="pretrain",
            device="cpu",
            smoke_test=True,
            resume=True,
        )
    assert (directory / "pretrain/last.pt").read_bytes() == last


@pytest.mark.parametrize(
    "stage,field,value",
    [
        ("pretrain", "training.max_epochs", 59),
        ("pretrain", "training.optimizer.learning_rate", 1e-4),
        ("pretrain", "training.early_stopping.patience", 20),
        ("pretrain", "model.init_from_s0_checkpoint", True),
        (
            "pretrain",
            "data.label_order",
            [f"L{i}" for i in range(1, 11)] + [f"R{i}" for i in range(1, 11)],
        ),
        ("finetune", "training.max_epochs", 60),
        ("finetune", "training.optimizer.learning_rate", 3e-4),
        ("finetune", "training.early_stopping.patience", 12),
        ("finetune", "training.optimizer.weight_decay", 0.01),
        ("finetune", "training.augmentations.horizontal_flip", True),
        ("finetune", "training.gradient_accumulation_steps", 8),
        ("finetune", "preprocessing.input_size", [256, 256]),
        ("finetune", "model.out_channels", 19),
        ("finetune", "data.internal_validation.seed", 2026),
        ("finetune", "data.missing_annotations_are_negative", True),
        ("finetune", "evaluation.threshold", 0.75),
        ("finetune", "experiment.seeds", [42, 123]),
    ],
)
def test_production_config_parity_mutations_are_rejected(
    copied_configs, stage, field, value
):
    orchestration, paths = copied_configs
    # Establish these absolute temporary links are supported before mutation.
    s1.load_stage_configs(orchestration)
    config = yaml.safe_load(paths[stage].read_text())
    target = config
    parts = field.split(".")
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = value
    paths[stage].write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError):
        s1.load_stage_configs(orchestration)


def _write_tiny_drr_dataset(target_dir: Path, camera_cfg, split_manifest: dict) -> dict:
    from ribmapx.drr.dataset import export_drr_sample, write_drr_manifest
    from ribmapx.drr.renderer import DRRRenderResult

    records = []
    for ct_id, internal_id, split_name in (
        ("RibFrac1", "RIBSEG-0001", "train"),
        ("RibFrac11", "RIBSEG-0011", "val"),
    ):
        img = np.full((64, 64), 1000, dtype=np.uint16)
        img[12:52, 12:52] = 20000
        masks = np.zeros((20, 64, 64), dtype=np.uint8)
        masks[0, 16:24, 14:28] = 1
        masks[10, 16:24, 36:50] = 1
        valid = np.zeros(20, dtype=bool)
        valid[0] = True
        valid[10] = True
        res = DRRRenderResult(
            ct_id=ct_id,
            internal_id=internal_id,
            view_id="pa_00",
            split=split_name,
            drr_attenuation=img.astype(np.float32) / 10000.0,
            drr_transmission=np.exp(-img.astype(np.float32) / 10000.0),
            drr_uint16=img,
            uint16_scale_max=6.5535,
            masks=masks,
            valid_channels=valid,
            camera_config=camera_cfg,
            effective_geometry={"render_time_sec": 0.01},
            overlap_stats={
                "overlap_pixel_count": 0,
                "overlap_fraction_of_union": 0.0,
            },
            qa_status="valid",
            qa_checks={},
            qa_reasons=[],
            qa_warnings=[],
        )
        records.append(
            export_drr_sample(res, target_dir, split_manifest=split_manifest)
        )
    return write_drr_manifest(
        target_dir / "drr_manifest.json", records, split_manifest, camera_cfg
    )


def test_resume_succeeds_when_dataset_directory_moves_with_identical_content(
    tmp_path, tiny_models, monkeypatch
):
    from ribmapx.drr.renderer import load_drr_camera_config

    camera_cfg = load_drr_camera_config(ROOT / "configs/drr/pa_calibrated_v1.yaml")
    split_manifest = load_json(ROOT / "configs/splits/ribseg_ct_v1.json")
    dir_a = tmp_path / "slot_a/drr_pa_v1"
    manifest = _write_tiny_drr_dataset(dir_a, camera_cfg, split_manifest)
    dir_b = tmp_path / "slot_b/drr_pa_v1"
    shutil.copytree(dir_a, dir_b)
    dir_c = tmp_path / "slot_c/drr_pa_v1"
    shutil.copytree(dir_a, dir_c)
    png_path = dir_c / manifest["samples"][0]["image_relpath"]
    png_bytes = bytearray(png_path.read_bytes())
    png_bytes[-1] ^= 0xFF
    png_path.write_bytes(bytes(png_bytes))

    monkeypatch.setattr(s1, "_DRR_MANIFEST_SHA256", manifest["sha256"])

    pretrain_cfg, _ = s1.load_stage_configs(CONFIG)
    _, _, prov_a, paths_a = s1._datasets(
        pretrain_cfg, "pretrain", False, {"drr_root": dir_a, "drr_manifest": None}
    )
    _, _, prov_b, paths_b = s1._datasets(
        pretrain_cfg, "pretrain", False, {"drr_root": dir_b, "drr_manifest": None}
    )
    assert prov_a == prov_b
    assert paths_a["root"] != paths_b["root"]

    full_run = tmp_path / "full_drr"
    moved_run = tmp_path / "moved_drr"
    s1.run_pipeline(
        CONFIG,
        run_dir=full_run,
        stage="pretrain",
        device="cpu",
        smoke_test=False,
        end_epoch=2,
        drr_root=dir_a,
    )
    paused = s1.run_pipeline(
        CONFIG,
        run_dir=moved_run,
        stage="pretrain",
        device="cpu",
        smoke_test=False,
        end_epoch=1,
        drr_root=dir_a,
    )
    assert paused["status"] == "paused"
    resumed = s1.run_pipeline(
        CONFIG,
        run_dir=moved_run,
        stage="pretrain",
        device="cpu",
        smoke_test=False,
        resume=True,
        end_epoch=2,
        drr_root=dir_b,
    )
    assert resumed["status"] == "paused"
    assert_training_equal(moved_run / "pretrain", full_run / "pretrain")
    assert resumed["stages"]["pretrain"]["dataset_paths"]["root"] == str(
        dir_b.resolve()
    )

    last_before = (moved_run / "pretrain/last.pt").read_bytes()
    with pytest.raises(ValueError):
        s1.run_pipeline(
            CONFIG,
            run_dir=moved_run,
            stage="pretrain",
            device="cpu",
            smoke_test=False,
            resume=True,
            end_epoch=3,
            drr_root=dir_c,
        )
    assert (moved_run / "pretrain/last.pt").read_bytes() == last_before


def test_load_stage_configs_and_smoke_work_from_external_cwd(
    tmp_path, tiny_models, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    pretrain_cfg, _ = s1.load_stage_configs(CONFIG)
    assert s1._resolve_repo_path(pretrain_cfg["data"]["camera_config"]).is_file()
    assert s1._resolve_repo_path("configs/splits/ribseg_ct_v1.json").is_file()
    summary = run(tmp_path / "ext_cwd")
    assert summary["status"] == "completed"


def test_stage_logger_streams_to_stderr_and_cleans_up_handlers(
    tmp_path, tiny_models, capsys
):
    run_ok = tmp_path / "log_ok"
    run(run_ok)
    captured = capsys.readouterr()
    assert "Epoch " in captured.err
    assert "Stage pretrain completed" in captured.err
    assert "Stage finetune completed" in captured.err
    for stage in ("pretrain", "finetune"):
        assert (run_ok / stage / "training.log").is_file()
        assert (
            logging.getLogger(f"ribmapx.s1.{run_ok.resolve()}.{stage}").handlers == []
        )

    def fail_build(config, *, pretrained=True):
        raise RuntimeError("boom")

    run_fail = tmp_path / "log_fail"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(s1, "build_model", fail_build)
        with pytest.raises(RuntimeError, match="boom"):
            run(run_fail)
    assert logging.getLogger(f"ribmapx.s1.{run_fail.resolve()}.pretrain").handlers == []
