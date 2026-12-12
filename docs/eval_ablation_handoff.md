# S0 vs S1 Holdout Ablation Evaluation — Handoff

- **Task / Track:** `S0-S1-Ablation`
- **Date:** 2026-12-12 (UTC+7)
- **Protocol:** `docs/RibMap-X_experiment_protocol.md` v1.1, locked seed `42`, sigmoid threshold `0.50`
- **Status:** `DONE` (49-image official holdout evaluation completed)

---

## 1. TL;DR & Scope Boundaries

Evaluated `SEG-S0-42-001` (ImageNet → VinDr-RibCXR) against `SEG-S1-42-001` (ImageNet → PA DRR Pretrain → VinDr-RibCXR Fine-tune) on the **49 official holdout images** of VinDr-RibCXR under identical preprocessing, architecture (`U-Net++ / EfficientNet-B0`, 20 independent sigmoid channels `R1..R10, L1..L10`), and evaluation protocol.

> **Single-Seed Caveat:** Single seed (`42`) only per Protocol v1.1; `mean ± SD` across seeds is not computed and no claim of multi-seed training stability is made.

---

## 2. Locked Checkpoints & Provenance

| Model | Run ID | Best Epoch | Val Macro Dice | GPU Cost | Checkpoint SHA-256 |
|---|---|---:|---:|---:|---|
| **SEG-S0** | `SEG-S0-42-001` | 98 | `0.4878` | `5.995 GPU-h` | `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6` |
| **SEG-S1** | `SEG-S1-42-001` | 59 (A) / 34 (B) | `0.7609` (A) / `0.6899` (B) | `4.749 GPU-h` (`1.158` A + `3.591` B) | `14c1bbe553091b0199f046e359e28425a0b84e3d9eedcb88c901bb9f396a6af8` |

- **Real Split SHA-256:** `e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6` (identical between S0 and S1 Stage B).
- **Stage B Parity:** `configs/segmentation/s1_finetune.yaml` matches `configs/segmentation/s0.yaml` on data, preprocessing, model, optimizer, loss (`0.5*BCE + 0.5*SoftDice`), and evaluation.

---

## 3. Final 49-Holdout Results & Paired Bootstrap (2,000 Resamples)

| Metric | SEG-S0 | SEG-S1 | Delta (`S1 - S0`) |
|---|---:|---:|---:|
| **Macro Dice** | `0.4871` | `0.6797` | **`+0.1926`** |
| **Macro IoU** | `0.3599` | `0.5512` | **`+0.1913`** |
| **Precision** | `0.5911` | `0.7366` | `+0.1455` |
| **Recall** | `0.4485` | `0.6571` | `+0.2086` |
| **HD95** (px) | `53.3614` | `27.4659` | `-25.8955` |
| **ASSD** (px) | `16.1871` | `6.0908` | `-10.0963` |
| **Rib ID Recall** | `0.1776` | `0.6071` | **`+0.4296`** |

- **Paired Bootstrap (2,000 resamples, image-level, 49 units):**
  - `Delta Macro Dice = +0.1926`, **95% CI: `[+0.1650, +0.2186]`**, `p = 0.0000`.

---

## 4. Repository Files Added & Local Outputs

- **Code & Tests (Git-tracked):**
  - `src/ribmapx/evaluation/ablation.py`: `paired_bootstrap_delta`, `identify_failure_cases`, `evaluate_ablation`, `export_ablation_report`.
  - `scripts/evaluate_ablation.py`: CLI entrypoint (`--synthetic-smoke` or `--s0-eval-json` + `--s1-eval-json`).
  - `tests/test_ablation_eval.py`: 3 unit/integration tests (`pytest -q tests/test_ablation_eval.py`: 3 passed; `ruff check`: passed).
- **Local-Only Outputs (ignored by Git):**
  - `outputs/evaluation/ablation_holdout/ablation_summary.md`
  - `outputs/evaluation/ablation_holdout/ablation_report.json`
  - `outputs/evaluation/ablation_holdout/paired_per_image.csv`
  - `outputs/evaluation/ablation_holdout/overlays/` (side-by-side GT / S0 / S1 overlays for failure & top-delta cases)
