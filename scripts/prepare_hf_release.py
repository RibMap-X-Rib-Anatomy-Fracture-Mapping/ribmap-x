"""Build reviewed Hugging Face release folders for SEG-S0 / SEG-S1 (weights only).

Reads the *trusted local* full-state training checkpoint, keeps ONLY the model
``state_dict`` (no optimizer / scheduler / RNG / history), verifies it loads
``strict=True`` into the locked architecture and produces identical logits after
the safetensors round-trip, then writes::

    <out>/<repo-name>/{model.safetensors, config.json, experiment.json, README.md}

All run facts (best epoch, validation Dice, seed, split SHA, config hashes) are read
from the checkpoint itself. Nothing is uploaded. Output is under ``outputs/`` (gitignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

LABELS = [f"{s}{i}" for s in ("R", "L") for i in range(1, 11)]
SPLIT_SHA = "e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6"

# Holdout numbers come from PR #16 (unmerged). They are NOT reproduced here.
PR16_HOLDOUT = {
    "SEG-S0": {"macro_dice": 0.4871, "macro_iou": 0.3599, "rib_id_recall": 0.1776},
    "SEG-S1": {"macro_dice": 0.6797, "macro_iou": 0.5512, "rib_id_recall": 0.6071},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_arch():
    import segmentation_models_pytorch as smp

    return smp.UnetPlusPlus(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=20,
        activation=None,
    )


def release(spec: dict, out_root: Path) -> dict:
    src = Path(spec["checkpoint"])
    ck = torch.load(src, map_location="cpu", weights_only=False)
    state = {k: v.detach().cpu().contiguous() for k, v in ck["model"].items()}
    cfg = ck["config"]
    assert cfg["model"]["out_channels"] == 20 and cfg["model"]["threshold"] == 0.5
    assert list(cfg["data"]["label_order"]) == LABELS
    md = ck["metadata"]
    found_split = md.get("split_sha256") or md.get("dataset_provenance", {}).get(
        "split_sha256"
    )
    assert found_split == SPLIT_SHA, f"split SHA mismatch: {found_split}"

    # --- verify architecture + strict load + safetensors round trip -----------
    model = build_arch().eval()
    model.load_state_dict(state, strict=True)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 3, 512, 512, generator=g)
    with torch.no_grad():
        ref = model(x)
    assert tuple(ref.shape) == (1, 20, 512, 512)

    repo_dir = out_root / spec["repo_name"]
    repo_dir.mkdir(parents=True, exist_ok=True)
    st_path = repo_dir / "model.safetensors"
    save_file(
        state,
        str(st_path),
        metadata={
            "format": "pt",
            "experiment_id": spec["experiment_id"],
            "run_id": spec["run_id"],
        },
    )
    reloaded = load_file(str(st_path))
    assert reloaded.keys() == state.keys()
    assert all(torch.equal(reloaded[k], state[k]) for k in state)
    model2 = build_arch().eval()
    model2.load_state_dict(reloaded, strict=True)
    with torch.no_grad():
        assert torch.equal(model2(x), ref)

    n_params = sum(v.numel() for v in state.values() if v.is_floating_point())
    best_epoch = int(ck["best_epoch"])
    best_dice = float(ck["best_score"])
    hist = {int(r["epoch"]): r for r in ck["history"]}
    assert abs(hist[best_epoch]["val_macro_dice"] - best_dice) < 1e-12
    meta = {
        "source_checkpoint_file": src.name,
        "source_checkpoint_sha256": sha256(src),
        "safetensors_sha256": sha256(st_path),
        "num_tensors": len(state),
        "float_parameters": n_params,
        "best_epoch_zero_based": best_epoch,
        "best_val_macro_dice": best_dice,
        "val_loss_at_best": float(hist[best_epoch]["val_loss"]),
    }

    config_json = {
        "architecture": "unetplusplus",
        "library": "segmentation_models_pytorch",
        "library_version_used_for_training": "0.6.0",
        "encoder": "efficientnet-b0",
        "encoder_weights_at_init": "imagenet",
        "in_channels": 3,
        "num_classes": 20,
        "label_order": LABELS,
        "output": "logits",
        "activation_for_inference": "sigmoid",
        "multi_label": True,
        "softmax_used": False,
        "threshold": 0.5,
        "input_size": [512, 512],
        "preprocessing": cfg["preprocessing"],
        "weights_file": "model.safetensors",
        "weights_contain": "model state_dict only (no optimizer/scheduler/RNG)",
        "build_code": (
            "smp.UnetPlusPlus(encoder_name='efficientnet-b0', encoder_weights=None, "
            "in_channels=3, classes=20, activation=None)"
        ),
    }
    (repo_dir / "config.json").write_text(
        json.dumps(config_json, indent=2) + "\n", encoding="utf-8"
    )

    exp = dict(spec["experiment"])
    exp.update(
        {
            "experiment_id": spec["experiment_id"],
            "run_id": spec["run_id"],
            "task": "rib_segmentation_and_numbering (NOT fracture detection)",
            "seed": int(ck["seed"]),
            "real_split_sha256": SPLIT_SHA,
            "real_split": "VinDr-RibCXR: 156 train / 40 internal val / 49 official holdout",
            "split_grouping": ck["metadata"]
            .get("dataset_provenance", {})
            .get(
                "grouping",
                "see embedded config (patient identity not available in VinDr-RibCXR)",
            ),
            "selection_metric": "best validation macro Dice (holdout NOT used for selection)",
            "release_checkpoint": meta,
            "holdout_evaluation": {
                "status": "reported_in_PR16_not_independently_reproduced",
                "source": "https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x/pull/16",
                "n_images": 49,
                "threshold": 0.5,
                **PR16_HOLDOUT[spec["experiment_id"]],
                "note": "Update after PR #16 is fixed/merged and the numbers are reproduced from committed code.",
            },
            "hf_revision": "PENDING_AFTER_UPLOAD",
        }
    )
    (repo_dir / "experiment.json").write_text(
        json.dumps(exp, indent=2) + "\n", encoding="utf-8"
    )
    (repo_dir / "README.md").write_text(spec["readme"](meta, exp), encoding="utf-8")
    return {"dir": str(repo_dir), **meta}


COMMON_LOAD = """```python
import torch, segmentation_models_pytorch as smp
from safetensors.torch import load_file

model = smp.UnetPlusPlus(encoder_name="efficientnet-b0", encoder_weights=None,
                         in_channels=3, classes=20, activation=None)
model.load_state_dict(load_file("model.safetensors"), strict=True)
model.eval()
# x: (B, 3, 512, 512), preprocessed exactly as in config.json -> "preprocessing"
with torch.no_grad():
    probs = torch.sigmoid(model(x))      # (B, 20, 512, 512), independent per-rib sigmoid
masks = probs >= 0.5                     # channel order = config.json["label_order"] (R1..R10, L1..L10)
```
Pin a full commit SHA: `revision="<FULL_HF_COMMIT_SHA>"`.
"""

LIMITS = """## Limitations (read before use)
- **Research prototype, not a medical device.** No clinical validation; do not use for diagnosis or treatment.
- **Single seed (42)**: no variance across seeds is measured; the effect of DRR pretraining is a single paired comparison.
- VinDr-RibCXR has no patient identifiers, so the internal 80/20 split was grouped by `image_id` only; patient-level leakage between train and validation cannot be excluded.
- Labels are per-rib (R1-R10, L1-L10) only; R11/R12 and unverified ribs are masked in the loss, not treated as negative.
- Holdout numbers listed here come from an **unmerged pull request** and have **not** been independently reproduced; treat them as provisional.
- **License / redistribution: not decided yet.** The team must verify the terms of VinDr-RibCXR, RibSeg v2 and RibFrac before any public release. Keep this repository **Private** until then.
- Do not upload or share patient images with this model card.
"""


def readme_s0(meta: dict, exp: dict) -> str:
    h = exp["holdout_evaluation"]
    return f"""# RibMap-X SEG-S0 - rib segmentation, **no DRR pretraining** (baseline)

Experiment condition **S0** of the RibMap-X ablation (UIT SE374): U-Net++ / EfficientNet-B0 initialised from ImageNet, trained **only on real chest X-rays** (VinDr-RibCXR). It is the control for **SEG-S1** (`rib-seg-drr-ft`). S0 and S1 are two experimental conditions, not two models to run together.

- **Task:** 20-channel rib segmentation and numbering (`R1..R10, L1..L10`), independent sigmoid per channel (no softmax; ribs overlap in 2-D).
- **Run:** `{exp["run_id"]}`, seed `{exp["seed"]}`, code commit `{exp["github_commit"]}`.
- **Training:** AdamW lr 1e-4, wd 1e-4, effective batch 16 (micro-batch 1 x 16 accumulation), loss `0.5*BCEWithLogits + 0.5*SoftDice` (unverified channels masked), ReduceLROnPlateau, early-stopping patience 20, CUDA AMP; 100 epochs completed.
- **Checkpoint selection:** best **validation** macro Dice = `{meta["best_val_macro_dice"]:.4f}` at epoch index {meta["best_epoch_zero_based"]} (zero-based).
- **Data:** VinDr-RibCXR, split SHA-256 `{exp["real_split_sha256"]}` (156 train / 40 val / 49 holdout).
- **Embedded training config note:** the run was launched under protocol `1.0` (config listed seeds `[42, 123, 2026]`); only seed 42 was trained. Hyper-parameters equal the current protocol-1.1 `s0.yaml`.

## Evaluation (49 official holdout images, threshold 0.50) - PROVISIONAL
| Metric | Value (from PR #16, not yet reproduced) |
|---|---|
| Macro Dice | {h["macro_dice"]:.4f} |
| Macro IoU | {h["macro_iou"]:.4f} |
| Rib-identification recall | {h["rib_id_recall"]:.4f} |

## Usage
{COMMON_LOAD}
## Files
- `model.safetensors` - weights only (SHA-256 `{meta["safetensors_sha256"]}`); derived from `{meta["source_checkpoint_file"]}` (SHA-256 `{meta["source_checkpoint_sha256"]}`).
- `config.json` - architecture, label order, preprocessing. `experiment.json` - provenance.

{LIMITS}"""


def readme_s1(meta: dict, exp: dict) -> str:
    h = exp["holdout_evaluation"]
    return f"""# RibMap-X SEG-S1 - rib segmentation, **DRR pretrain -> real fine-tune**

Experiment condition **S1** of the RibMap-X ablation (UIT SE374): same U-Net++ / EfficientNet-B0 as SEG-S0 (`rib-seg-no-drr`), but first **pretrained on DRRs** rendered from RibSeg v2 CT (PA cone-beam projection, 20 rib channels), then **fine-tuned on the same VinDr-RibCXR split** with settings identical to S0. S1 was **not** initialised from any S0 checkpoint.

- **Task:** 20-channel rib segmentation and numbering (`R1..R10, L1..L10`), independent sigmoid per channel.
- **Run:** `{exp["run_id"]}`, seed `{exp["seed"]}`.
- **Stage A (DRR pretrain):** ImageNet init, 516 train / 130 val DRR images, max 60 epochs, AdamW lr 3e-4; best val macro Dice `0.7609` (on DRR validation, epoch index 59), code commit `cf3c83e7b36d2d74801d8c3d1b08296e821d4a32`; stage-A best checkpoint SHA-256 `a976b812748129a11447beee237846c71b53aa9c1f9c888345a4aac59ca9e3bc`.
- **Stage B (real fine-tune, this release):** loads Stage-A `best.pt` weights only (fresh AdamW), max 100 epochs, lr 1e-4, otherwise identical to S0. **Released checkpoint = Stage-B best validation macro Dice `{meta["best_val_macro_dice"]:.4f}` at epoch index {meta["best_epoch_zero_based"]} (zero-based).**
- **Data (Stage B):** VinDr-RibCXR split SHA-256 `{exp["real_split_sha256"]}` (156 / 40 / 49). DRR manifest SHA-256 `1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b`.
- The Stage-B checkpoint metadata does not record a Git commit; only Stage A's commit is recorded above.

## Evaluation (49 official holdout images, threshold 0.50) - PROVISIONAL
| Metric | Value (from PR #16, not yet reproduced) |
|---|---|
| Macro Dice | {h["macro_dice"]:.4f} |
| Macro IoU | {h["macro_iou"]:.4f} |
| Rib-identification recall | {h["rib_id_recall"]:.4f} |

Comparison with S0 is a **single-seed** paired result and is only valid once PR #16 is verified.

## Usage
{COMMON_LOAD}
## Files
- `model.safetensors` - weights only (SHA-256 `{meta["safetensors_sha256"]}`); derived from `{meta["source_checkpoint_file"]}` (SHA-256 `{meta["source_checkpoint_sha256"]}`).
- `config.json` - architecture, label order, preprocessing. `experiment.json` - provenance.

{LIMITS}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s0-checkpoint", default="experiments/runs/SEG-S0-42-001/best.pt")
    ap.add_argument(
        "--s1-checkpoint", default="models/checkpoints/SEG-S1-42-001_finetune_best.pt"
    )
    ap.add_argument("--out", default="outputs/hf_release")
    a = ap.parse_args()
    out = Path(a.out)
    specs = [
        {
            "checkpoint": a.s0_checkpoint,
            "repo_name": "rib-seg-no-drr",
            "experiment_id": "SEG-S0",
            "run_id": "SEG-S0-42-001",
            "experiment": {
                "training_stages": ["real_cxr_training"],
                "initialization": "imagenet (EfficientNet-B0 encoder; decoder/head random, seed 42)",
                "github_commit": "2964c213aa25b5187a8662cad6c0948e7adcc144",
                "protocol_version_of_run": "1.0 (hyper-parameters equal to protocol 1.1 s0.yaml)",
                "gpu": "NVIDIA H200 MIG 2g.35gb, torch 2.5.1+cu121, 5.995 GPU-h (21582.66 s)",
            },
            "readme": readme_s0,
        },
        {
            "checkpoint": a.s1_checkpoint,
            "repo_name": "rib-seg-drr-ft",
            "experiment_id": "SEG-S1",
            "run_id": "SEG-S1-42-001",
            "experiment": {
                "training_stages": ["drr_pretraining", "real_cxr_finetuning"],
                "initialization": "imagenet -> DRR pretrain (stage A best.pt weights) -> real fine-tune; NOT from SEG-S0",
                "github_commit": "cf3c83e7b36d2d74801d8c3d1b08296e821d4a32 (stage A; stage B commit not recorded in checkpoint)",
                "protocol_version_of_run": "1.1",
                "stage_a_best_checkpoint_sha256": "a976b812748129a11447beee237846c71b53aa9c1f9c888345a4aac59ca9e3bc",
                "drr_manifest_sha256": "1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b",
                "gpu": "NVIDIA H200 MIG 2g.35gb, torch 2.5.1+cu121",
            },
            "readme": readme_s1,
        },
    ]
    print(json.dumps([release(s, out) for s in specs], indent=2))


if __name__ == "__main__":
    main()
