"""Orchestrate independent F0 and F1 runs from one immutable recipe."""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pydicom
import torch
import torchvision

from ribmapx.detection.data import FractureDataset, SyntheticDataset, make_loader
from ribmapx.detection.model import FractureDetector
from ribmapx.detection.release import (
    CONFIG_SHA,
    ROOT,
    Cohort,
    approval,
    file_sha,
    load_config,
    load_drr,
    load_real,
    read_json,
    require,
)
from ribmapx.detection.trainer import fit, load_state, save_json, utc
from ribmapx.drr.renderer import canonical_digest


def _seed() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _recipe(smoke: str | None) -> dict:
    config = load_config()
    if smoke:
        config["synthetic"] = smoke
        config["training"]["accumulate"] = 2
        for name in ("pretrain", "finetune"):
            config["training"][name]["epochs"] = 2 if smoke == "offline" else 1
        if smoke == "offline":
            config["model"].update(
                input_size=128,
                rpn_pre_nms=96,
                rpn_post_nms=48,
                weights=None,
                weights_sha256=None,
            )
    return config


def _environment(device: torch.device) -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    paths = [
        "src/ribmapx/detection",
        "src/ribmapx/evaluation/fracture.py",
        "src/ribmapx/preprocessing/vindr.py",
        "src/ribmapx/preprocessing/fracture_data.py",
        "src/ribmapx/drr/dataset.py",
        "src/ribmapx/drr/renderer.py",
        "scripts/train_fracture.py",
        "scripts/run_hpc_fracture.sh",
        "configs/detection/frac03.yaml",
        "configs/detection/approval.json",
    ]
    files = [
        p
        for name in paths
        for p in (
            sorted((ROOT / name).glob("*.py"))
            if (ROOT / name).is_dir()
            else [ROOT / name]
        )
    ]
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", *paths)),
        "code_sha256": canonical_digest(
            {p.relative_to(ROOT).as_posix(): file_sha(p) for p in files}
        ),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pydicom": pydicom.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "vram_bytes": torch.cuda.get_device_properties(device).total_memory
        if device.type == "cuda"
        else 0,
    }


def _stage(
    name: str,
    run: Path,
    context: dict,
    config: dict,
    cohort: Cohort | None,
    device: torch.device,
    resume: bool,
    parent: dict | None,
    end_epoch: int | None,
) -> dict:
    directory = run / name
    identity = {
        **context,
        "stage": name,
        "dataset": cohort.provenance
        if cohort
        else {"source": "synthetic", "stage": name},
        "source_sha256": parent["best_sha256"]
        if parent
        else config["model"]["weights_sha256"],
    }
    meta_path = directory / "run_metadata.json"
    if meta_path.exists():
        previous = read_json(meta_path)
        require(resume and previous["identity"] == identity, "Stage identity changed")
        if previous["status"] == "completed":
            require(
                file_sha(directory / "best.pt") == previous["best_sha256"],
                "Best checkpoint changed",
            )
            return previous
    _seed()
    model = FractureDetector(
        config,
        pretrained=(
            parent is None
            and context["smoke"] != "offline"
            and not (directory / "last.pt").exists()
        ),
    )
    if parent is not None:
        require(
            name == "finetune"
            and context["condition"] == "F1"
            and parent["identity"]["stage"] == "pretrain"
            and parent["status"] == "completed",
            "Only completed F1 DRR pretraining may initialize F1",
        )
        source = load_state(
            run / "pretrain/best.pt", parent["identity"], parent["best_sha256"]
        )
        require(source["epoch"] == parent["best_epoch"], "DRR best epoch mismatch")
        model.load_state_dict(source["model"], strict=True)
        del source
    # Isolate augmentation, proposal sampling and real-data order from stage A.
    _seed()

    def loader(split: str) -> torch.utils.data.DataLoader:
        dataset = (
            FractureDataset(cohort.samples[split], split, config)
            if cohort
            else SyntheticDataset(split, config, name)
        )
        return make_loader(dataset, workers=context["workers"])

    return fit(
        model,
        loader("train"),
        loader("val"),
        config,
        identity,
        directory,
        device,
        resume=resume,
        end_epoch=end_epoch,
    )


def run_pipeline(
    condition: str,
    sequence: int,
    *,
    device: str = "cuda",
    smoke: str | None = None,
    bundle: Path | None = None,
    real_release: Path | None = None,
    real_root: Path | None = None,
    drr_release: Path | None = None,
    drr_root: Path | None = None,
    projected_drr: bool = False,
    workers: int = 0,
    resume: bool = False,
    end_epoch: int | None = None,
    runs: Path = ROOT / "experiments/runs",
) -> dict:
    require(condition in {"F0", "F1"} and 1 <= sequence <= 999, "Invalid run ID")
    require(
        not projected_drr or (condition == "F1" and smoke is None),
        "Projected DRR is only available for the exploratory F1 run",
    )
    require(
        smoke in {None, "offline", "full"} and workers >= 0, "Invalid execution mode"
    )
    config = _recipe(smoke)
    gate = None
    real = drr = None
    if smoke:
        require(
            all(
                x is None
                for x in (bundle, real_release, real_root, drr_release, drr_root)
            ),
            "Synthetic smoke cannot accept datasets",
        )
    else:
        gate = approval("F0" if projected_drr else condition)
        require(
            bundle and real_release and real_root,
            "Missing FRAC-01 or reviewed DICOM release",
        )
        real = load_real(
            bundle, real_release, real_root, gate["real"]["reviewed_release_sha256"]
        )
        if condition == "F1":
            require(drr_release and drr_root, "Missing FRAC-02 release")
            drr = load_drr(
                drr_release, drr_root, None if projected_drr else gate["drr"]
            )
        else:
            require(not (drr_release or drr_root), "F0 cannot use DRR inputs")
    target = torch.device(device)
    require(
        target.type in {"cpu", "cuda"}
        and (target.type == "cpu" or torch.cuda.is_available()),
        "Requested device unavailable",
    )
    variant = "F1-PROJECTED" if projected_drr else condition
    run_id = ("SMOKE-" if smoke else "") + f"DET-{variant}-42-{sequence:03d}"
    run = runs / run_id
    meta = run / "pipeline_metadata.json"
    context = {
        "run_id": run_id,
        "condition": condition,
        "seed": 42,
        "smoke": smoke,
        "workers": workers,
        "design_sha256": CONFIG_SHA,
        "config_sha256": canonical_digest(config),
        "approval": gate,
        "environment": _environment(target),
        "real": real.provenance if real else None,
        "drr": drr.provenance if drr else None,
    }
    summary = {"identity": context, "stages": {}, "created_utc": utc()}
    if resume:
        summary = read_json(meta)
        require(
            summary["identity"] == context,
            "Mismatch in run, environment, data or configuration",
        )
        require(summary["status"] != "completed", "Cannot overwrite completed run")
    else:
        run.mkdir(parents=True, exist_ok=False)
    summary.update(status="running")
    save_json(meta, summary)
    try:
        parent = None
        for stage in ("pretrain", "finetune") if condition == "F1" else ("finetune",):
            result = _stage(
                stage,
                run,
                context,
                config,
                drr if stage == "pretrain" else real,
                target,
                resume,
                parent,
                end_epoch,
            )
            summary["stages"][stage] = {
                k: result[k]
                for k in (
                    "best_epoch",
                    "best",
                    "best_sha256",
                    "last_sha256",
                    "elapsed_seconds",
                    "peak_vram_bytes",
                    "gpu_hours",
                    "epochs",
                    "steps",
                    "status",
                )
            }
            save_json(meta, summary)
            if result["status"] == "paused":
                summary["status"] = "paused"
                break
            parent = result
        else:
            summary["status"] = "completed"
    except BaseException as exc:
        summary.update(status="failed")
        summary.setdefault("failures", []).append(
            {"utc": utc(), "type": type(exc).__name__, "stage": stage}
        )
        raise
    finally:
        summary["updated_utc"] = utc()
        save_json(meta, summary)
    return summary
