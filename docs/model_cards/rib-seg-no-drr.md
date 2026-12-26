---
license: other
license_name: academic-research-only-pending-dua-review
pipeline_tag: image-segmentation
library_name: pytorch
tags:
  - rib-segmentation
  - chest-xray
  - baseline
  - unetplusplus
  - medical-imaging
  - research
---

# RibMap-X `SEG-S0` — Rib Segmentation & Numbering (Real-Only Baseline)

Experiment condition **S0 (Baseline)** of the RibMap-X ablation (UIT SE374, Protocol v1.1): `U-Net++` with `EfficientNet-B0` encoder producing **20 independent sigmoid channels** (`R1..R10, L1..L10`, patient-centric convention, zero softmax/argmax so overlapping ribs are preserved).

`SEG-S0` starts from **ImageNet** weights and trains directly on **VinDr-RibCXR** (`156 train / 40 val / 49 holdout`) with **no DRR pretraining**.

## Training & Checkpoint Provenance

- **Run ID:** `SEG-S0-42-001` · **Seed:** `42`
- **Protocol / Git Commit:** Protocol v1.0 (`2964c21`), preserved intact as the official baseline under Protocol v1.1.
- **Recipe:** ImageNet init, max `100` epochs, AdamW `lr=1e-4`, loss `0.5 * BCEWithLogits + 0.5 * SoftDice`, effective batch `16`, `512x512` letterbox input.
- **Best Validation Macro Dice:** `0.4878` at zero-based epoch **`98`** · **Compute Cost:** `5.995 GPU-h`.
- **Real Split SHA-256:** `e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6` (`156 train / 40 val / 49 official holdout`).
- **Released Weights:** `best.pt` (`76,200,350 B`, SHA-256 `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6`), accompanied by `resolved_config.yaml` and `run_metadata.json` verified by the RibMap-X registry. *(Note: `best.pt` is a PyTorch training checkpoint — always verify SHA-256 before loading; prefer `SEG-S1` `model.safetensors` for runtime deployments.)*
- **Pinned Revision:** `7f1ae11a2f54e14c52eb5da8765a95bc916a16e6`

## Official Evaluation — 49 VinDr-RibCXR Holdout Images (One-Shot, Threshold `0.50`)

Results from the locked Protocol v1.1 ablation evaluation (`docs/eval_ablation_handoff.md`, `2026-12-12`):

| Metric | `SEG-S0` (This Model) | `SEG-S1` (DRR -> Real) | Delta (`S1 - S0`) |
|---|---:|---:|---:|
| **Macro Dice** *(primary)* | `0.4871` | **`0.6797`** | `+0.1926` |
| **Macro IoU** | `0.3599` | **`0.5512`** | `+0.1913` |
| **Precision** | `0.5911` | `0.7366` | `+0.1455` |
| **Recall** | `0.4485` | `0.6571` | `+0.2086` |
| **HD95** (historical, scale unverified) | `53.3614` | `27.4659` | `-25.8955` |
| **ASSD** (historical, scale unverified) | `16.1871` | `6.0908` | `-10.0963` |
| **Rib ID Recall** | `0.1776` | **`0.6071`** | `+0.4296` |

- **Paired Bootstrap (`2,000` image-level resamples, `N = 49`):** `Delta Macro Dice = +0.1926`, **95% CI `[+0.1650, +0.2186]`**. The reported count was `0/2000` resamples with Δ ≤ 0. This tail count does not establish a calibrated two-sided p-value.
- **Distance scale.** The old summary used a 512-grid label. The current code restores native pixels. Keep the two distances out of comparisons until the archived evaluation output and producing code establish their units.
- **Evaluation provenance:** `s0_holdout/evaluation_full.json` SHA-256 `a99bd54c7bb842f9dfe0d1b36c2bdff3e07df782cd1310d8f6a9eef8e820f9ca`, `ablation_report.json` SHA-256 `be313d74a671c3caf179e7ad53d0c1724b0687bac61663318eab41fb2c9ddab5`.

## Unified Inference Usage (RibMap-X v1.0.0)

```python
from ribmapx.pipeline import RibMapXPipeline, read_radiograph

engine = RibMapXPipeline.from_registry(
    seg_model="SEG-S0",
    det_model=None,
    device="auto",
)
image_hw = read_radiograph("chest-pa.png")
result = engine.run_inference(image_hw, image_id="chest-pa", return_probs=True)
```

## Governance, Distribution Rights & Limitations

- **Research prototype only — NOT a medical device.** Do not use for clinical diagnosis, triage, or treatment decisions.
- **License / Visibility:** Replaced prior default `apache-2.0` metadata tag with `license: other` pending formal VinDr-RibCXR DUA redistribution review. **Keep this repository Private.**
- **NEVER initialize `SEG-S1` from this checkpoint:** `SEG-S0` is already fine-tuned on real VinDr-RibCXR data. Reusing it for `SEG-S1` would violate ablation independence.
- **Single seed (`42`) & image-level split:** Training variance across seeds is unmeasured and patient-level independence in VinDr-RibCXR is unverified.
- **Low standalone baseline performance:** `SEG-S0` achieved `0.4871` Macro Dice and `0.1776` Rib ID Recall on the 49-image holdout.
- Do not upload patient images, DICOM tags, or credentials to this repository.
