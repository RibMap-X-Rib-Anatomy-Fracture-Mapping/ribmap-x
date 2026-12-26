# RibMap-X · v1.0.0 release candidate

**RibMap-X** (UIT SE374) evaluates whether **CT-derived Digitally Reconstructed Radiograph (DRR) pretraining** improves 20-channel rib segmentation, anatomical numbering (`R1–R10, L1–L10`), and exploratory rib-fracture detection on real chest X-rays compared to direct real-image training.

> **Research Prototype Only — NOT a Medical Device.**  
> RibMap-X has **not** undergone clinical validation and must **not** be used for diagnosis, triage, or treatment decisions. Absence of predicted fracture boxes does **not** exclude rib fractures.

---

## Key Research Results (Protocol v1.1 · Locked Seed `42`)

### 1. Rib Segmentation & Numbering — 49 VinDr-RibCXR Holdout Images (One-Shot)

| Metric | `SEG-S0` (Real-only) | `SEG-S1` (DRR → Real) | Delta (`S1 - S0`) |
|---|---:|---:|---:|
| **Macro Dice** *(primary)* | `0.4871` | **`0.6797`** | **`+0.1926`** |
| **Macro IoU** | `0.3599` | **`0.5512`** | **`+0.1913`** |
| **Precision / Recall** | `0.5911` / `0.4485` | `0.7366` / `0.6571` | `+0.1455` / `+0.2086` |
| **Rib ID Recall** | `0.1776` | **`0.6071`** | **`+0.4296`** |

The reported paired image bootstrap gave **ΔDice +0.1926, 95% CI [+0.1650, +0.2186]**. None of 2,000 resamples had Δ ≤ 0. This describes sampling variability for one pair of checkpoints. The historical HD95 and ASSD pixel scale still needs source verification. See [evaluation provenance](docs/eval_ablation_handoff.md).

### 2. Exploratory Fracture Detection & Anatomical Association (`FRAC-03` / `FRAC-04`)

- **X-Raydar Validation (`149` images, `23` boxes):** `F0` mean FROC `0.08075` / AP50 `0.02574`; `F1-PROJECTED` mean FROC `0.06211` / AP50 `0.05387`.

The [reserved X-Raydar test](docs/pipeline_handoff.md) covered 188 images and 23 boxes in job `482608`. Counts below are **TP / FP / FN**. The last column uses each model's own validation threshold.

| Detector | AP50 | Mean FROC | Default 0.50 | Locked validation threshold |
|---|---:|---:|---:|---:|
| F0 | 0.00092 | 0.00000 | 0 / 46 / 23 | 0 / 83 / 23 at 0.40163 |
| F1-PROJECTED | 0.01477 | 0.04969 | 0 / 0 / 23 | 1 / 12 / 22 at 0.20162 |

The only matched detection was left unassigned because two ribs overlapped. Real-image reference rib IDs are unavailable. Assignment accuracy on these images is unknown.

---

## Quickstart (One-Command Deployment — No Training Required)

Start with Python 3.12 and access to the selected weights. The [deployment guide](docs/DEPLOYMENT_GUIDE.md) covers the no-model viewer, local bundles, cache and offline installation.

### Windows (PowerShell 5.1+)
```powershell
.\scripts\run_app.ps1 -Device auto -OpenBrowser
```

### Bash (Linux)
```bash
bash scripts/run_app.sh --device auto --open-browser
```

### Docker (Minimal Non-Root Runtime Container)
```bash
docker build -t ribmapx-runtime:1.0.0 .
docker run --rm -p 127.0.0.1:8765:8765 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$HOME/.cache/huggingface:/data/hf_cache" \
  ribmapx-runtime:1.0.0
```

### Unified single-image CLI with the package installed
```bash
ribmapx-infer --image data/viewer/chest-pa.png --image-id chest-pa \
  --seg-model SEG-S1 --det-model F1-PROJECTED --device auto
```

The first Hub download for private segmentation repositories requires team read access. Pre-stage the runtime and weights before going offline. Verified full bundles can run with an empty Hub cache.

---

## Historical 2026-12-25 benchmark (`1956×2412` PA CXR)

Measured in **isolated OS subprocesses** on clean runtime venvs (`zero` training/DRR/eval packages) comparing CPU (`torch 2.16.0+cpu`, 4 threads, `n=2` warm runs) vs **NVIDIA GeForce RTX 5060** (`torch 2.11.0+cu128`, `sm_120`, `n=5` warm runs):

| Profile | CPU Direct (med) | GPU Direct (med) | Speedup | HTTP API (CPU → GPU med) | Peak RSS (CPU / GPU) | Peak VRAM (alloc) |
|---|---:|---:|---:|---:|---:|---:|
| `SEG-S1` + `F1-PROJECTED` (`default`) | `13,344.2 ms` | **`482.99 ms`** | **`27.63×`** | `13,508.6 → 765.1 ms` (`17.66×`) | `2,636.9 / 1,847.4 MiB` | `2,153.95 MiB` |
| `SEG-S1` only (`--no-det`) | `411.69 ms` | **`96.45 ms`** | **`4.27×`** | `652.3 → 369.4 ms` (`1.77×`) | `726.6 / 1,445.7 MiB` | `218.58 MiB` |
| `SEG-S0` + `F0` (`val_fp_0.5`, `L5` prediction) | `13,542.1 ms` | **`1,607.45 ms`** | **`8.42×`** | `13,699.1 → 1,977.4 ms` (`6.93×`) | `2,658.4 / 2,476.5 MiB` | `2,153.95 MiB` |

CPU-vs-GPU pixel-wise parity on `chest-pa.png`: **`SEG-S1` mean Dice `0.999360`** (`20/20` ribs), **`SEG-S0` mean Dice `0.999316`** (`19/19` ribs), **`L5` box delta `< 0.18 px`**. See [docs/APP04_BENCHMARK_REPORT.md](docs/APP04_BENCHMARK_REPORT.md).

---

## Architecture & Repository Separation

- **Unified Runtime Entrypoint:** `RibMapXPipeline` (`src/ribmapx/pipeline/inference.py`) powers both research scripts, CLI (`ribmapx-infer`), and web workstation (`ribmapx-viewer` / `GET /api/health` / `POST /api/analyze`).
- **Fail-Closed Artifact Registry:** `src/ribmapx/pipeline/registry.py` pins Hugging Face revisions and verifies SHA-256 digests + metadata contracts before loading.
- **Minimal deployment bundle**. Run `python scripts/build_release_bundle.py --output <new-dir> --archive zip` from a checkout. The build reports file count, size and archive SHA-256. CI delivers a code-only candidate after its checks pass.
- **Privacy & Git Hygiene:** Run `python scripts/audit_repo_privacy.py` before pushing. No medical images, checkpoints, archives, or secrets are tracked in Git.

## Documentation Map

| Guide | Purpose |
|---|---|
| [APP-04 system tests](docs/APP04_SYSTEM_TEST_REPORT.md) | Current release evidence, limitations and reproduction commands |
| [docs/APP04_BENCHMARK_REPORT.md](docs/APP04_BENCHMARK_REPORT.md) | Detailed isolated CPU vs RTX 5060 benchmark, 20-rib Dice parity & methodology |
| [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) | Clean-machine install (CPU/GPU/Docker/bundle), HF auth, benchmarks & troubleshooting |
| [docs/DEMO_RUNBOOK.md](docs/DEMO_RUNBOOK.md) | Timed 10–12 min instructor demo script & Q&A cheat-sheet |
| [docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md) | `v1.0.0` changelog, pinned artifact SHAs, test evidence & limitations |
| [docs/HF_GOVERNANCE_AND_MODEL_CARDS.md](docs/HF_GOVERNANCE_AND_MODEL_CARDS.md) | Live HF repo audit, 4 Model Card sync PRs & licensing summary |
| [docs/viewer.md](docs/viewer.md) | Interactive viewer controls, DICOM W/L, measurements, PACS & exports |
| [docs/RibMap-X_experiment_protocol.md](docs/RibMap-X_experiment_protocol.md) | Locked Protocol v1.1 + `FRAC-XRAYDAR-v1` |
| [docs/HANDOFF_INDEX.md](docs/HANDOFF_INDEX.md) | Cross-track task & off-Git artifact registry |
