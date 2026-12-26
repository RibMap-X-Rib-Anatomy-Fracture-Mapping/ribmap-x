---
license: other
license_name: academic-research-only-pending-dua-review
pipeline_tag: image-segmentation
library_name: pytorch
tags:
  - rib-segmentation
  - chest-xray
  - drr-pretraining
  - unetplusplus
  - medical-imaging
  - research
---

# RibMap-X `SEG-S1` — Rib Segmentation & Numbering (DRR Pretrain -> Real Fine-tune)

Experiment condition **S1** of the RibMap-X ablation (UIT SE374, Protocol v1.1): `U-Net++` with `EfficientNet-B0` encoder producing **20 independent sigmoid channels** (`R1..R10, L1..L10`, patient-centric convention, zero softmax/argmax so overlapping ribs are preserved).

`SEG-S1` starts from **ImageNet** weights, pretrains on **PA cone-beam DRRs** derived from RibSeg v2 CT (`646` valid: `516 train / 130 val`), and then fine-tunes on the **identical VinDr-RibCXR split** (`156 train / 40 val / 49 holdout`) used by `SEG-S0`. It was **never** initialized from any `SEG-S0` checkpoint.

## Training & Checkpoint Provenance

- **Run ID:** `SEG-S1-42-001` · **Seed:** `42` (single locked seed per Protocol v1.1)
- **Stage A (DRR pretrain):** ImageNet init, `516` train / `130` val DRR images, max `60` epochs, AdamW `lr=3e-4`; best val macro Dice **`0.7609`** (epoch index `59`, `1.158 GPU-h`), code commit `cf3c83e7b36d2d74801d8c3d1b08296e821d4a32`, DRR manifest SHA-256 `1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b`, Stage-A `best.pt` SHA-256 `a976b812748129a11447beee237846c71b53aa9c1f9c888345a4aac59ca9e3bc`.
- **Stage B (real VinDr-RibCXR fine-tune — this release):** loads Stage-A `best.pt` weights only (fresh AdamW), max `100` epochs, `lr=1e-4`, loss `0.5 * BCEWithLogits + 0.5 * SoftDice`, effective batch `16`, identical to `SEG-S0`. Best validation macro Dice **`0.6899`** at zero-based epoch **`34`** (`3.591 GPU-h`; total `4.749 GPU-h`).
- **Real Split SHA-256:** `e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6` (`156 train / 40 val / 49 official holdout`).
- **Released Weights:** `model.safetensors` (`26,519,296 B`, SHA-256 `40a204175555ebb1f0cedbf47722c936c63d43b63f83c13c816c910a96ba3660`), converted from `SEG-S1-42-001_finetune_best.pt` (SHA-256 `14c1bbe553091b0199f046e359e28425a0b84e3d9eedcb88c901bb9f396a6af8`).
- **Pinned Revision:** `28a3dd4c6cb47fb5022f6031c2227f8e145c3029`

## Official Evaluation — 49 VinDr-RibCXR Holdout Images (One-Shot, Threshold `0.50`)

Results from the locked Protocol v1.1 ablation evaluation (`docs/eval_ablation_handoff.md`, `2026-12-12`):

| Metric | `SEG-S0` (Real-only) | `SEG-S1` (DRR -> Real) | Delta (`S1 - S0`) |
|---|---:|---:|---:|
| **Macro Dice** *(primary)* | `0.4871` | **`0.6797`** | **`+0.1926`** |
| **Macro IoU** | `0.3599` | **`0.5512`** | **`+0.1913`** |
| **Precision** | `0.5911` | `0.7366` | `+0.1455` |
| **Recall** | `0.4485` | `0.6571` | `+0.2086` |
| **HD95** (historical, scale unverified) | `53.3614` | `27.4659` | `-25.8955` |
| **ASSD** (historical, scale unverified) | `16.1871` | `6.0908` | `-10.0963` |
| **Rib ID Recall** | `0.1776` | **`0.6071`** | **`+0.4296`** |

- **Paired Bootstrap (`2,000` image-level resamples, `N = 49`):** `Delta Macro Dice = +0.1926`, **95% CI `[+0.1650, +0.2186]`**. The reported count was `0/2000` resamples with Δ ≤ 0. This tail count does not establish a calibrated two-sided p-value.
- **Distance scale.** The old summary used a 512-grid label. The current code restores native pixels. Keep the two distances out of comparisons until the archived evaluation output and producing code establish their units.
- **Evaluation provenance:** `ablation_report.json` SHA-256 `be313d74a671c3caf179e7ad53d0c1724b0687bac61663318eab41fb2c9ddab5`, `s1_holdout/evaluation_full.json` SHA-256 `fcbe5b627c01fd676c5931c34eb28ccf07fffdc900a79a1f24f32f7c2810bd72`.

## Unified Inference Usage (RibMap-X v1.0.0)

```python
from ribmapx.pipeline import RibMapXPipeline, read_radiograph

engine = RibMapXPipeline.from_registry(
    seg_model="SEG-S1",
    det_model=None,  # or "F1-PROJECTED" for full FRAC-04 mapping
    device="auto",
)
image_hw = read_radiograph("chest-pa.png")
result = engine.run_inference(image_hw, image_id="chest-pa", return_probs=True)
```

Or launch the interactive workstation: `ribmapx-viewer --seg-model SEG-S1 --det-model F1-PROJECTED --device auto`.

## Governance, Distribution Rights & Limitations

- **Research prototype only — NOT a medical device.** Do not use for clinical diagnosis, triage, or treatment decisions.
- **Keep this repository Private.** Redistribution terms for VinDr-RibCXR, RibSeg v2, and RibFrac derivatives must be confirmed before any public release.
- **Single-seed limitation:** Only seed `42` was trained per Protocol v1.1; the paired bootstrap quantifies test-set sampling variability (`N = 49`), not training stochasticity across seeds.
- **No patient IDs in VinDr-RibCXR holdout manifest:** Internal split and bootstrap resampling operate at the `image_id` level; multi-image patient correlation cannot be excluded.
- **Protocol/commit drift:** `SEG-S0-42-001` ran under Protocol v1.0 (`2964c21`), whereas `SEG-S1-42-001` ran under v1.1 (`cf3c83e`) with identical `s0.yaml` / `s1_finetune.yaml` real-data hyperparameters. Stage B ran for 55 epochs. Its training `finetune/run_metadata.json` records `environment.git.commit_sha=cf3c83e7b36d2d74801d8c3d1b08296e821d4a32`.
- **Weak S0 baseline & domain shift:** `SEG-S0` scored `0.4871` Macro Dice (`0.1776` Rib ID Recall), and on DRR-domain `val/val` (`11` CTs), Stage-B `SEG-S1` retains lower rib-ID transfer (`5/14` assigned correctly, `14/77` coverage) than pre-FT Stage-A `SEG-S1-PRETRAIN` (`42/52` assigned correctly, `52/77` coverage) using reference boxes.
- Do not upload patient images, DICOM tags, or credentials to this repository.
