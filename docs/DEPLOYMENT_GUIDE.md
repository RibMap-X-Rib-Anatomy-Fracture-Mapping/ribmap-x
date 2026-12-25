# RibMap-X `v1.0.0` — Deployment & Operations Guide

## 1. System Requirements

| Mode | Python | RAM | Storage (cache) | GPU / VRAM |
|---|---|---|---|---|
| **CPU workstation** | `3.11+` (`3.12` recommended) | `>= 4 GB` (`~3.0 GB` peak RSS observed for dual-model) | `~2 GB` (wheels + models) | Not required |
| **NVIDIA CUDA GPU** | `3.11+` (`3.12` recommended) | `>= 4 GB` (`~2.4 GB` peak RSS observed) | `~5 GB` (CUDA wheels + models) | `>= 4 GB` VRAM (`~2.15 GiB` allocated, `~2.9 GiB` reserved) |
| **Docker (CPU)** | Included (`python:3.12-slim`) | `>= 4 GB` | `~2.0 GB` image (`1.94 GB` measured) | N/A |

- **PyTorch wheel selection:**
  - **CPU:** `https://download.pytorch.org/whl/cpu`
  - **RTX 50-series (Blackwell `sm_120`, e.g. RTX 5060):** `https://download.pytorch.org/whl/cu128` (verified with `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`)
  - **Ampere / Ada (`sm_80`/`sm_86`/`sm_89`):** `cu124` or `cu128`
- **Core dependency guard:** Keep `numpy>=1.26,<2` and `opencv-python-headless>=4.9,<4.12` (verified locked versions: `numpy 1.26.4`, `opencv-python-headless 4.11.0.86`).

---

## 2. Authentication (Private Hugging Face Repos)

`F0` and `F1-PROJECTED` are currently public; `SEG-S1` and `SEG-S0` are **Private** and require a Hugging Face read token belonging to `ribmap-x-team`:

```powershell
# Windows PowerShell (session only — never commit tokens!)
$env:HF_TOKEN = "<your_hf_read_token>"
```

```bash
# Linux / macOS
export HF_TOKEN="<your_hf_read_token>"
# or interactive login:
hf auth login
```

---

## 3. Clean-Machine Deployment Options

### Option A — Automated One-Command Launch (Recommended)

**Windows (PowerShell 5.1+):**
```powershell
.\scripts\run_app.ps1 -Device auto -OpenBrowser
# CPU-only forced:
.\scripts\run_app.ps1 -Device cpu -TorchCuda cpu
# Pre-stage & verify models without starting server:
.\scripts\run_app.ps1 -PrepareOnly -Device auto
# Offline launch using cached models:
.\scripts\run_app.ps1 -Device auto -Offline -NoFetchSample
```

**Linux / macOS:**
```bash
bash scripts/run_app.sh --device auto --open-browser
bash scripts/run_app.sh --device cpu --torch-cuda cpu --prepare-only
bash scripts/run_app.sh --device auto --offline --no-fetch-sample
```

### Option B — Minimal Standalone Runtime Bundle (Zero Research Bloat)

Build a portable bundle containing **only** runtime inference, backend, frontend, locked configs, and launchers (**56 files, `465,362 B` uncompressed, `192,817 B` zipped** — zero CT volumes, datasets, DRR, training, or evaluation code):

```bash
python scripts/build_release_bundle.py \
  --output /tmp/ribmapx_bundle \
  --archive zip \
  --overwrite
```

For an air-gapped machine, optionally include SHA-verified local release folders and the CC0 sample **outside Git**:

```bash
python scripts/build_release_bundle.py \
  --output /tmp/ribmapx_offline_bundle \
  --include-seg-dir outputs/hf_release/rib-seg-drr-ft \
  --include-det-dir output/hf_realese_frac/rib-frac-det-f1-projected \
  --include-sample data/viewer/chest-pa.png \
  --archive tar.gz \
  --overwrite
```

Install the bundle in a clean venv:

```bash
python -m venv .venv-runtime
.venv-runtime/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-runtime/bin/pip install -r /tmp/ribmapx_bundle/requirements_runtime.txt
.venv-runtime/bin/pip install --no-deps /tmp/ribmapx_bundle
RIBMAPX_HOME=/tmp/ribmapx_bundle .venv-runtime/bin/ribmapx-setup --prepare-only --device auto --fetch-sample
RIBMAPX_HOME=/tmp/ribmapx_bundle .venv-runtime/bin/ribmapx-viewer --device auto
```

### Option C — Docker Container (Non-Root, Multi-Stage)

```bash
# Build minimal runtime image (1.94 GB measured, uid 10001)
docker build -t ribmapx-runtime:1.0.0 .

# Run with read/write Hugging Face cache mount
docker run --rm -p 127.0.0.1:8765:8765 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$HOME/.cache/huggingface:/data/hf_cache" \
  ribmapx-runtime:1.0.0

# Health check
curl http://127.0.0.1:8765/api/health
```

> **Security note:** Always bind Docker ports to `127.0.0.1:8765:8765` on single-user workstations. `TrustedHostMiddleware` restricts `Host` headers to `127.0.0.1`, `localhost`, and `[::1]`.

---

## 4. Measured CPU vs RTX 5060 GPU Benchmarks (`2026-12-25`, Isolated Subprocesses)

All measurements ran in **isolated OS subprocesses** (`--isolated`, zero cross-profile RSS contamination) on **clean bundle-installed venvs** (`ribmapx==1.0.0`, `numpy==1.26.4`, `opencv-python-headless==4.11.0.86`, zero research packages) against real CC0 radiograph `data/viewer/chest-pa.png` (`1956×2412` native PA CXR). Full methodology, 20-rib pixel-wise Dice table, and threats to validity: [APP04_BENCHMARK_REPORT.md](APP04_BENCHMARK_REPORT.md).

- **CPU environment:** `torch 2.16.0+cpu`, `4` Torch threads (`16` logical CPUs), `1` cold warmup + `2` warm runs/case (`outputs/benchmarks/app04_cpu_isolated.json`).
- **GPU environment:** `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, **NVIDIA GeForce RTX 5060** (`sm_120`, `8,123.8 MiB` VRAM), `1` cold warmup + `5` warm runs/case (`outputs/benchmarks/app04_gpu_isolated.json`).

### CC0 Radiograph (`1956×2412`) — CPU vs RTX 5060 Comparison

| Profile | Startup (CPU / GPU) | Direct Total med (CPU / GPU) | Direct Speedup | Seg / Det / Assoc (GPU med) | HTTP API med (CPU / GPU) | Peak RSS (CPU / GPU) | Peak VRAM (Alloc / Res) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SEG-S1` + `F1-PROJECTED`** (`default`) | `1,092.3 / 1,438.8 ms` | `13,344.2 / 482.99 ms` | **`27.63×`** | `88.62 / 383.45 / 3.94 ms` | `13,508.6 / 765.13 ms` (`17.66×`) | `2,636.9 / 1,847.4 MiB` | `2,154.0 / 2,866.0 MiB` |
| **`SEG-S1` + `F1-PROJECTED`** (`val_fp_0.5`) | `1,015.2 / 1,397.9 ms` | `12,647.0 / 483.24 ms` | **`26.17×`** | `98.25 / 378.55 / 3.45 ms` | `12,950.7 / 742.53 ms` (`17.44×`) | `2,641.7 / 1,896.1 MiB` | `2,154.0 / 2,866.0 MiB` |
| **`SEG-S1` only** (`--no-det`) | `166.1 / 297.6 ms` | `411.69 / 96.45 ms` | **`4.27×`** | `92.57 / — / 3.88 ms` | `652.3 / 369.43 ms` (`1.77×`) | `726.6 / 1,445.7 MiB` | `218.6 / 334.0 MiB` |
| **`SEG-S0` + `F0`** (`val_fp_0.5`, `L5` hit) | `1,124.6 / 1,728.4 ms` | `13,542.1 / 1,607.45 ms` | **`8.42×`** | `95.16 / 375.64 / 1,126.82 ms` | `13,699.1 / 1,977.44 ms` (`6.93×`) | `2,658.4 / 2,476.5 MiB` | `2,154.0 / 2,866.0 MiB` |

*(Note: When `0` boxes pass threshold, `RibMapXPipeline` skips native `1956×2412` 20-channel probability upscaling and centerline extraction, keeping overhead `< 4 ms`. When `>= 1` box exists — as in `SEG-S0 + F0` — CPU-side native 20-channel restoration and Euclidean distance transform take `~1.13 s` on GPU run / `~0.88 s` on CPU run.)*

### RTX 5060 Resolution Scaling (`SEG-S1` + `F1-PROJECTED`, `default`, `n = 5` warm runs/case)

| Resolution | Direct Median | Direct SD / P95 | HTTP API Median | Peak VRAM (Alloc / Res) |
|---|---:|---:|---:|---:|
| `512 × 512` (synth) | `390.47 ms` | `14.28 / 408.20 ms` | `451.68 ms` | `2,153.95 / 2,866.0 MiB` |
| `1024 × 1024` (synth) | `402.82 ms` | `13.07 / 407.06 ms` | `497.45 ms` | `2,153.95 / 2,866.0 MiB` |
| `1956 × 2412` (`chest-pa.png`) | `482.99 ms` | `28.74 / 521.54 ms` | `765.13 ms` | `2,153.95 / 2,866.0 MiB` |
| `3000 × 2500` (synth) | `521.14 ms` | `6.12 / 527.05 ms` | `1,026.00 ms` | `2,153.95 / 2,866.0 MiB` |

### CPU vs RTX 5060 Numerical Parity (`cc0_chest_pa`, `[415, 512]` unpadded grid)

- `SEG-S1`: **`20/20`** active ribs on both CPU and GPU; **mean Dice = `0.999360`**, **min Dice = `0.995846`** (`L10`), max per-channel area diff = **`8 px`**.
- `SEG-S0 + F0 @ val_fp_0.5`: **`19/19`** active ribs (**mean Dice = `0.999316`**, **min Dice = `0.998042`**, max area diff **`5 px`**); **identical `L5` assignment** (`CPU: score=0.566468, bbox=[1940.65, 669.97, 2179.79, 1144.18]` vs `GPU: score=0.566947, bbox=[1940.64, 669.80, 2179.75, 1144.11]`, max box delta **`0.1708 px`**).

---

## 5. Troubleshooting Matrix

| Symptom | Root Cause | Resolution |
|---|---|---|
| `[AUTH ERROR] Authentication required` (`401`/`403`) | Missing/expired `HF_TOKEN` for private `SEG-S1` / `SEG-S0` | Set `$env:HF_TOKEN` / `export HF_TOKEN` or run `hf auth login`, or use `--no-seg` / local `--release`. |
| `[WARN] Detected NVIDIA GPU ... PyTorch does not have CUDA` | Installed CPU-only `torch` wheel | Reinstall with `--index-url https://download.pytorch.org/whl/cu128` (or use `run_app.ps1 -TorchCuda cu128`). |
| `SHA-256 mismatch` | Corrupt or wrong checkpoint file | Delete the cached file / check `--seg-model` / `--det-model` ID; never disable checksum checks. |
| HTTP `413` | File exceeds `32 MiB` | Export uncompressed single-frame DICOM/PNG/JPEG `<= 32 MiB`. |
| HTTP `422` | Corrupt file, alpha channel, EXIF rotation, compressed/multi-frame DICOM, or `> 16 MP` / `> 8192 px` | Convert to opaque, non-rotated PNG/JPEG or uncompressed single-frame PA/AP monochrome DICOM. |
| HTTP `429` | Another request is currently executing | Wait for the single-slot inference call to finish and retry. |
| HTTP `503` | Out of RAM or CUDA VRAM (`MemoryError` / `OutOfMemoryError`) | Close competing GPU apps, try a smaller radiograph, or run with `--device cpu` / `--no-det`. |
| Port `8765` already in use | Existing viewer running | Open `http://127.0.0.1:8765/` or start with `--port 8766`. |
