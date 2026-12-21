"""Validate completed FRAC-03 runs and export weights-only Hub packages locally."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from ribmapx.detection.data import prepare, restore
from ribmapx.detection.model import FractureDetector
from ribmapx.detection.release import file_sha, read_json, require
from ribmapx.detection.trainer import load_state, save_json
from ribmapx.drr.renderer import canonical_digest
from scripts.compare_fracture import compare

ORG = "ribmap-x-team"
REPOS = {"F0": "rib-frac-det-f0", "F1": "rib-frac-det-f1-projected"}
SOURCE_REPO = "https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x"


def _card(repo: str, stage: dict, experiment: dict, metrics: dict) -> str:
    name = f"{ORG}/{repo}"
    ctx = experiment["training"]
    condition = ctx["condition"]
    description = (
        "COCO_V1 initialization followed by direct fine-tuning on real X-Raydar radiographs."
        if condition == "F0"
        else "COCO_V1 initialization, RibFrac PA DRR pretraining with projected boxes, then fine-tuning on the identical real X-Raydar cohort used by F0."
    )
    precision = (
        f"{metrics['precision']:.5f}"
        if metrics["precision"] is not None
        else "Undefined (no emitted boxes at score 0.5)"
    )
    drr_source = (
        "\n- F1 pretraining used [RibFrac](https://zenodo.org/records/3893508) and [RibSeg v2](https://github.com/HINTLab/RibSeg). The pretraining boxes mark geometric projections. Visibility on the DRR was never independently confirmed."
        if condition == "F1"
        else ""
    )
    return f"""---
pipeline_tag: object-detection
library_name: pytorch
tags:
  - rib-fracture
  - chest-xray
  - faster-rcnn
  - research
datasets:
  - dnamodel/xraydar-multimodal
---

# {name}

Single-class Faster R-CNN ResNet-50 FPN v2 for exploratory rib-fracture detection. {description} The input is a 2048 × 2048 grayscale chest radiograph repeated into three channels. Class ID 1 is `rib_fracture`.

## Checkpoint selection and results

Run `{ctx["run_id"]}` used seed 42. This release candidate contains the fine-tuned weights from zero-based epoch **{stage["best_epoch"]}**, selected by mean FROC on the shared real-image validation set. That set has **149 radiographs, 15 positive radiographs and 23 reference boxes**. The reserved real-image test set has 188 images and has yet to be evaluated.

| Validation metric | Value |
|---|---:|
| Mean FROC | {metrics["froc_mean"]:.5f} |
| AP50 | {metrics["ap50"]:.5f} |
| AP75 | {metrics["ap75"]:.5f} |
| mAP@0.50–0.95 | {metrics["map_50_95"]:.5f} |
| Precision at score 0.5 | {precision} |
| Recall at score 0.5 | {metrics["recall"]:.5f} |
| False positives per image at score 0.5 | {metrics["fp_per_image"]:.5f} |
| TP / FP / FN at score 0.5, IoU ≥ 0.5 | {metrics["tp"]} / {metrics["fp"]} / {metrics["fn"]} |

`metrics.json` gives sensitivity at each false-positive budget, raw counts and recall by box size. F1 improved AP50 and mAP, while F0 had higher mean FROC. X-Raydar exposes exam IDs and the experiment checks exact-image duplicates. Patient-level independence remains unverified. The validation set has zero reference boxes in either size bin below 32 px, so these results cannot establish performance on tiny fractures.

## Load the weights

Use the RibMap-X source at commit `{ctx["environment"]["git_commit"]}`. Training used Torch 2.5.1 and TorchVision 0.20.1. Load the custom detector with `pretrained=False` to avoid fetching COCO weights. [Training source]({SOURCE_REPO}/tree/{ctx["environment"]["git_commit"]}).

```python
import json

import torch
from safetensors.torch import load_file

from ribmapx.detection.data import prepare, restore
from ribmapx.detection.model import FractureDetector

with open('config.json', encoding='utf-8') as stream:
    config = json.load(stream)

model = FractureDetector(config, pretrained=False).eval()
model.load_state_dict(load_file('model.safetensors'), strict=True)
# image is a finite H × W grayscale array in original image orientation.
# prepare applies P1/P99 scaling and aspect-preserving resize with zero padding.
x, _, geometry = prepare(image, (), (), config, train=False)
with torch.inference_mode():
    detections = restore(model([x])[0], geometry)
# detections contains native-image xyxy boxes and scores. No rib IDs are predicted.
```

## Use and data provenance

These weights are intended for non-commercial academic evaluation by the research team. Detection and association performance on independent patients, score calibration and clinical suitability remain unverified. Do not use for diagnosis, triage or patient-care decisions. The X-Raydar release terms and applicable source terms govern sharing and reuse. Confirm permissions before publishing the Hub repository.

- Real images and radiologist annotations: [X-Raydar Multimodal](https://huggingface.co/datasets/dnamodel/xraydar-multimodal).{drr_source}
- `model.safetensors` contains the state dict only. `config.json` is the verified resolved detector config. `experiment.json` records hashes, stage provenance and publication status. Check `SHA256SUMS` after transfer.
"""


def _write_model(stage_dir: Path, stage: dict, out: Path, condition: str) -> None:
    config = read_json(stage_dir / "resolved_config.json")
    ctx = stage["identity"]
    require(
        canonical_digest(config) == ctx["config_sha256"],
        "Resolved config differs from the run",
    )
    if condition == "F1":
        require(
            ctx["drr"]["label_source"] == "projection_only",
            "The F1 Hub package expects projection-only pretraining",
        )
    state = load_state(stage_dir / "best.pt", ctx, stage["best_sha256"])
    validation = read_json(stage_dir / "best_validation.json")
    require(
        state["validation"] == validation,
        "Validation file differs from the selected checkpoint",
    )
    weights = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in state["model"].items()
    }
    model = FractureDetector(config, pretrained=False).eval()
    model.load_state_dict(weights, strict=True)
    g = torch.Generator().manual_seed(42)
    image = torch.rand((407, 513), generator=g).numpy()
    x, _, geometry = prepare(image, (), (), config, train=False)
    with torch.inference_mode():
        reference = restore(model([x])[0], geometry)
    require(
        len(reference["boxes"]) > 0
        and torch.isfinite(reference["scores"]).all().item(),
        "Smoke inference returned no finite detections",
    )

    out.mkdir()
    artifact = out / "model.safetensors"
    save_file(weights, artifact, metadata={"format": "pt"})
    checked = load_file(artifact)
    require(
        set(checked) == set(weights)
        and all(torch.equal(checked[k], v) for k, v in weights.items()),
        "Weights changed after serialization",
    )
    model.load_state_dict(checked, strict=True)
    with torch.inference_mode():
        replay = restore(model([x])[0], geometry)
    require(
        all(torch.equal(reference[k], v) for k, v in replay.items()),
        "Round-trip inference changed",
    )

    experiment = {
        "repo_id": f"{ORG}/{out.name}",
        "hf_revision": None,
        "publication_status": "local_candidate_pending_team_publication",
        "source_checkpoint_sha256": stage["best_sha256"],
        "pretrained_from_sha256": ctx["source_sha256"],
        "safetensors_sha256": file_sha(artifact),
        "best_epoch_zero_based": stage["best_epoch"],
        "training": ctx,
        "scope": "selected_validation_only",
        "reserved_test_status": "not_evaluated",
        "verification": {
            "strict_load": True,
            "same_2048_cpu_predictions_after_roundtrip": True,
        },
    }
    save_json(out / "config.json", config)
    save_json(out / "experiment.json", experiment)
    save_json(out / "metrics.json", validation)
    (out / "README.md").write_text(
        _card(out.name, stage, experiment, validation), encoding="utf-8", newline="\n"
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_sha(path)}  {path.name}\n" for path in sorted(out.iterdir())),
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"Verified {condition} release: {out.name} {experiment['safetensors_sha256']}",
        flush=True,
    )


def package(f0: Path, f1: Path, output: Path) -> None:
    require(not output.exists(), "Output already exists; select a new folder")
    results = compare(f0, f1)
    require(
        results["scope"] == "selected_validation_only",
        "Release requires real-data runs",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="hf-fracture-", dir=output.parent) as temp:
        staged = Path(temp) / "release"
        staged.mkdir()
        for condition, run in (("F0", f0), ("F1", f1)):
            stage = run / "finetune"
            meta = read_json(stage / "run_metadata.json")
            require(
                meta["identity"]["condition"] == condition,
                "Unexpected fine-tune condition",
            )
            _write_model(stage, meta, staged / REPOS[condition], condition)
        save_json(staged / "paired_validation.json", results)
        staged.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f0", type=Path, required=True)
    parser.add_argument("--f1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    package(args.f0, args.f1, args.out)


if __name__ == "__main__":
    main()
