# RibMap-X v1.0.0 candidate · deployment guide

## 1. Prepare the machine

Use Python **3.12** with venv and pip, on a 64-bit Windows or Linux host. The source package supports Python 3.11+. The launchers prefer 3.12 and use uv if available. Keep the viewer on loopback. It is a single-user research workstation without user authentication.

| Runtime | torch | torchvision | Evidence |
|---|---|---|---|
| CPU | 2.16.0+cpu | 0.29.2+cpu | Windows and Linux container |
| CUDA 12.8 | 2.11.0+cu128 | 0.26.0+cu128 | RTX 5060 on Windows |
| cu121, cu124 | See `runtime_versions.json` | See the same file | Alternative pins, untested in this review |

Reserve headroom above measured process memory (about 3 GiB RAM on CPU and 2.9 GiB reserved VRAM for dual inference on the sample). Large inputs and other programs can increase usage. Allow several GiB for environments, caches and weights. Transitive dependencies use the ranges in `requirements_runtime.txt`. The research `uv.lock` is separate.

## 2. Select model access

For the initial online download of SEG-S1 or SEG-S0, use a team-authorized read token via your secret store (`HF_TOKEN`) or an existing Hub login. Never put the token in source, the bundle, a support log or a screenshot. The viewer and setup command resolve each enabled branch in this order.

1. Explicit flags select a path or model ID. An explicit path and ID must agree. Passing only `--release DIR` retains segmentation-only behavior.
2. Prefer a matching model in the verified bundle. Without overrides, a full S0/F0 package uses S0/F0. A source checkout can also use its local pinned S1 export.
3. Resolve missing enabled models by exact Hub revision, with S1 and F1-PROJECTED as defaults. Offline mode permits only staged files or a populated local cache. When only one branch is bundled, disable the other explicitly for a disconnected machine.

A standalone checkpoint requires an ID and the registered SHA-256. Bundles require pinned weights. An explicit research directory may verify only against its own metadata. Check `verification` in the setup report or model metadata for `registry` versus `local_metadata`. The separate local S0 safetensors export has a different digest from the Hub training checkpoint.

## 3. Launch and verify

### Connected preparation and offline restart

Run from the root of the checkout or an extracted release. For an offline machine with pre-staged models, skip the connected preparation and follow the wheelhouse instructions below.

```powershell
.\scripts\run_app.ps1 -Device cpu -PrepareOnly
.\scripts\run_app.ps1 -Device cpu -Offline -OpenBrowser
```

```bash
bash scripts/run_app.sh --device cpu --prepare-only
bash scripts/run_app.sh --device cpu --offline --open-browser
```

For CUDA replace `cpu` with `cuda` in both steps. Auto probes `nvidia-smi` before selecting wheels. On a failed CUDA or TorchVision NMS probe, select CPU explicitly. The launcher creates a sibling `.<folder>-runtime-<backend>` venv. Choose `-VenvDir` or `--venv-dir` outside the bundle if the parent is read-only. A stamp alone cannot bypass version, hardware and NMS checks.

For a first run **without model credentials**, use `-SegModel none -DetModel none -NoFetchSample` or `--seg-model none --det-model none --no-fetch-sample`. Supply your own permitted synthetic image. Open [the local viewer](http://127.0.0.1:8765/) and check `/api/health` for both readiness flags. A healthy viewer can have both flags false. Stop it with Ctrl+C.

The sample is optional. A checkout uses `data/viewer/chest-pa.png`. A code-only release caches it outside the immutable tree at `~/.cache/ribmapx/chest-pa.png`. A full bundle reads the included, checksum-verified CC0 file. `--offline` suppresses the sample request even when `--fetch-sample` is supplied. Leave optional PACS integration disconnected for offline demos.

### Build a release from a checkout

The default build needs only the Python standard library. Use a new destination and keep the archive SHA-256 returned by the builder.

```bash
python scripts/build_release_bundle.py --output ../ribmapx-code --archive zip
```

For authorized local use, install runtime dependencies first and point both flags to weight-only export directories containing `config.json`, `experiment.json` and `model.safetensors`. Adapt the **source** paths to the machine. The builder chooses the **destination** names by model ID. A Hub cache of symlinks is unsuitable as a source.

```bash
python scripts/build_release_bundle.py --output ../ribmapx-lab \
  --include-seg-dir outputs/hf_release/rib-seg-drr-ft \
  --include-det-dir outputs/hf_release_frac/rib-frac-det-f1-projected \
  --include-sample data/viewer/chest-pa.png --archive zip
```

Compare the archive with a trusted checksum before opening it (`Get-FileHash -Algorithm SHA256` or `sha256sum -c ribmapx.zip.sha256` for the CI artifact). A manifest checks consistency, not publisher identity. Extract into a fresh folder. Launchers check exact inventory, sizes and digests during setup. Do not add caches, logs, scripts, exports or venv files inside the extraction. `--overwrite` only replaces a verified matching bundle. It never replaces an existing archive. Keep new archive and staging space on a filesystem supporting hard links. The file count excludes the manifest and varies with the payload. Build time and archive metadata can change the digest.

For wheel testing, copy the whole extracted folder to a disposable build location before running `python -m pip install --no-deps <copy>` in the prepared environment. Set `RIBMAPX_HOME` to the absolute path of the **pristine** extraction before invoking `ribmapx-setup --device cpu --offline --prepare-only` or `ribmapx-viewer --device cpu --offline` from any directory.

### First installation without internet

On a connected host with the **same Python, OS and architecture**, download the wheels into a new folder. Use the exact backend pins from `runtime_versions.json`. Example for Windows or Linux CPU with Python 3.12 follows.

```bash
python -m pip download --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -d ../wheels torch==2.16.0+cpu torchvision==0.29.2+cpu
python -m pip download --only-binary=:all: --find-links ../wheels -d ../wheels torch==2.16.0+cpu torchvision==0.29.2+cpu -r requirements_runtime.txt
```

Transfer the wheel folder and an authorized bundle separately. With Python installed, run **one** of these commands inside the extraction.

```powershell
.\scripts\run_app.ps1 -Device cpu -Offline -Wheelhouse ..\wheels -PrepareOnly
```

```bash
bash scripts/run_app.sh --device cpu --offline --wheelhouse ../wheels --prepare-only
```

Restart with the same device and venv, drop the wheelhouse and prepare-only flags, and retain offline mode. Missing wheels or a missing environment cause a local error. Supplying the wheelhouse restricts installation to local wheels.

### Docker CPU

Build from the checkout with BuildKit. The image contains code only and runs as UID 10001. The example mounts an authorized, verified full release read-only.

```bash
docker build -t ribmapx-runtime:app04 .
docker run --rm -p 127.0.0.1:8765:8765 \
  --mount "type=bind,source=$PWD/../ribmapx-lab,target=/offline,readonly" \
  -e RIBMAPX_HOME=/offline ribmapx-runtime:app04 \
  ribmapx-viewer --host 0.0.0.0 --port 8765 --device cpu --offline
```

Use a bundle matching the installed version. Keep host forwarding bound to 127.0.0.1. For a code-only smoke check use `docker run --rm --network none ribmapx-runtime:app04 ribmapx-setup --offline --device cpu --no-seg --no-det --prepare-only`.

## 4. Measured CPU vs RTX 5060 GPU Benchmarks (`2026-12-25`, Isolated Subprocesses)

The table records the earlier build, before the native candidate-mask export. For current measurements see the APP-04 system test report in the source checkout. All measurements ran in **isolated OS subprocesses** (`--isolated`, zero cross-profile RSS contamination) on **clean bundle-installed venvs** (`ribmapx==1.0.0`, `numpy==1.26.4`, `opencv-python-headless==4.11.0.86`, zero research packages) against real CC0 radiograph `data/viewer/chest-pa.png` (`1956×2412` native PA CXR). Full methodology, 20-rib pixel-wise Dice table, and threats to validity: [APP04_BENCHMARK_REPORT.md](APP04_BENCHMARK_REPORT.md).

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
| CUDA probe or NMS fails | Driver, device or wheel pair incompatible | Prepare a separate CPU runtime or check the GPU driver and matching pins before retrying. |
| `SHA-256 mismatch` | Corrupt or wrong checkpoint file | Quarantine the suspect file and check `--seg-model` / `--det-model` ID; never disable checksum checks. |
| HTTP `413` | File exceeds `32 MiB` | Export uncompressed single-frame DICOM/PNG/JPEG `<= 32 MiB`. |
| HTTP `422` | Corrupt file, alpha channel, EXIF rotation, compressed/multi-frame DICOM, or `> 16 MP` / `> 8192 px` | Convert to opaque, non-rotated PNG/JPEG or uncompressed single-frame PA/AP monochrome DICOM. |
| HTTP `429` | Another request is currently executing | Wait for the single-slot inference call to finish and retry. |
| HTTP `500` | All enabled AI branches failed | Check weights and server diagnostics. The UI keeps the preceding film. |
| HTTP `503` | Out of RAM or CUDA VRAM (`MemoryError` / `OutOfMemoryError`) | Close competing GPU apps, try a smaller radiograph, or run with `--device cpu` / `--no-det`. |
| Port `8765` already in use | Existing viewer running | Open `http://127.0.0.1:8765/` or start with `--port 8766`. |
