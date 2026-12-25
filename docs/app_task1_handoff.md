# APP Task 1 — Model Integration & Unified Inference Engine (AI & Contributor Handoff)

* **Task ID / Scope:** `APP-01` — Hugging Face model registry/verification, unified `FRAC-04` inference engine (`RibMapXPipeline`), backend API integration, runtime/research separation, and minimal deployment dependencies
* **Date (UTC / Local):** `2026-12-25` (`UTC+7`)
* **Author / AI Agent:** Hữu Nguyên & Antigravity Agent
* **Protocol Version:** `docs/RibMap-X_experiment_protocol.md` **v1.1** + **FRAC-XRAYDAR-v1**
* **Git Branch:** `feat/app-01-inference-engine` (branched from `main @ af68ce1`)
* **Status:** `READY_FOR_HANDOFF` *(All 4 pinned HF models verified live with SHA-256; offline 439/439 tests + live CC0 equivalence + Ruff/`uv lock --check`/CI checks passing)*
* **Upstream Handoffs Read:** [task1_handoff.md](task1_handoff.md), [s1_task3_handoff.md](s1_task3_handoff.md), [frac_task3_handoff.md](frac_task3_handoff.md), [pipeline_handoff.md](pipeline_handoff.md), [viewer_handoff.md](viewer_handoff.md), [app_task2_handoff.md](app_task2_handoff.md)
* **Downstream Consumer(s):** `APP-02` (Interactive CXR Viewer), `APP-03` (Scientific & End-to-End Validation), `APP-04` (System Testing, Deployment & Release)

---

## 1. TL;DR & Scope Boundaries

* **Summary:** Consolidated the experimental desktop viewer backend and the locked `FRAC-04` dual-model research pipeline into a single canonical inference engine (`src/ribmapx/pipeline/inference.py`) backed by a fail-closed Hugging Face / local artifact registry (`src/ribmapx/pipeline/registry.py`). Replaced the legacy 512 px ONNX detector adapter and center-point `associate()` heuristic in `src/ribmapx/app/inference.py` with direct execution of `RibMapXPipeline` (segmentation at `512×512`, fracture detection at `2048×2048`, native-resolution `H×W` coordinate restoration, 20-channel overlap-preserving anatomical association, and fail-closed abstention). Separated runtime imports from training, DRR, evaluation, and ONNX packages, and verified exact inference equivalence between the `FRAC-04` research API, unified CLI, and HTTP `/api/analyze` across all 4 pinned Hugging Face models.
* **In Scope (Completed & Verified):**
  * Audited all 4 pinned Hugging Face model repositories (`SEG-S0`, `SEG-S1`, `F0`, `F1-PROJECTED`), verifying revisions, file layouts, `config.json`/`experiment.json`/`SHA256SUMS`, and LFS SHA-256 digests; pinned `SEG-S1`'s HF `model.safetensors` SHA-256 (`40a20417...`) and `SEG-S0`'s `best.pt` filename in `configs/association/frac04.yaml`.
  * Created `src/ribmapx/pipeline/registry.py` for pinned Hugging Face Hub downloads (always fail-closed with full `config.json`, `experiment.json`, `SHA256SUMS`, `source_checkpoint_sha256`, and `SEG-S0` metadata verification), per-branch SHA isolation (`verify_seg_registry_sha` / `verify_det_registry_sha`), locked operating threshold resolution (`default` vs `val_fp_0.5` from `xraydar_val_locked_v1.json`), and strict `cpu`/`cuda[:N]` device validation.
  * Refactored `src/ribmapx/pipeline/inference.py` into the single unified inference engine + CLI entrypoint (`python -m ribmapx.pipeline.inference`), deduplicating segmentation preprocessing via `ribmapx.preprocessing.vindr.{prepare_grayscale,image_tensor}`, hardening `read_radiograph` (EXIF orientation, DICOM `DICM` magic bytes, `LA`/palette transparency), adding memory-optimized single-pass `predict_segmentation_detailed(restore_native=...)`, zero-allocation `associate_with_context` when masks are absent, 0-detection centerline skip, per-branch timing, provenance metadata in CLI output, and OOM-scoped CUDA cache cleanup while preserving 100% backward compatibility with `FRAC-04` scripts.
  * Refactored `src/ribmapx/app/inference.py` into a thin API adapter emitting the exact `APP-02` response envelope (`associations` unmodified from `FRAC-04`, `boxes=[]` on non-sample requests, consistent `None` metadata on failed branches, `undetermined: no_rib_masks` when detector succeeds without masks).
  * Updated `src/ribmapx/app/server.py`, `src/ribmapx/app/static/app.js` (read `status?.detection_model` before legacy `'ONNX'` fallback), `scripts/viewer.py` (separate `--release` vs `--seg-checkpoint`, per-branch SHA checks), `src/ribmapx/segmentation/__init__.py` (lazy training exports), `src/ribmapx/detection/data.py` (`0 <= scores <= 1` and length-parity checks), `pyproject.toml`, `uv.lock`, `requirements_runtime.txt` (12 runtime packages, `scipy` moved to `[eval]`, `numpy>=1.26,<2`), `.github/workflows/ci.yml`, and `docs/viewer.md`.
  * Added comprehensive unit, integration, parity, CLI routing, and runtime-import-isolation tests in `tests/test_inference_engine.py` and updated `tests/test_viewer.py`, `tests/test_association.py`, and `tests/browser/check_workbench.py`.
* **Out of Scope / Explicitly NOT Done Yet:**
  * No model retraining, threshold retuning, or holdout evaluation (`49` VinDr holdout and `188` X-Raydar test remain untouched).
  * CUDA GPU runtime execution was validated via device-resolution unit tests (including mocked `device_count` bounds) and CPU end-to-end runs only (local host has CPU-only PyTorch `2.15.0+cpu`, `cuda=False`); real GPU benchmark belongs to `APP-04`.
  * Full headless Chrome Playwright suite (`tests/browser/check_*.py`) was not executed on this machine (`playwright` not installed in local `.venv`; `check_workbench.py` updated for `associations` JSON export parity and deferred to `APP-04` packaged build verification).

---

## 2. Locked Decisions & Protocol Invariants (Do Not Alter)

1. **Zero Drift from Locked Research Pipeline:**
   * Canonical label order remains strictly `R1..R10, L1..L10` (`20` independent sigmoid channels, `softmax_used=False`, `mask_threshold=0.50`, anatomical overlaps preserved).
   * Segmentation preprocessing (`1–99` percentile clip, bilinear letterbox to `512×512`, ImageNet mean/std) uses one shared implementation (`vindr.prepare_grayscale` + `vindr.image_tensor`).
   * Fracture detection uses `2048×2048` letterboxing via `detection.data.prepare` and native restoration via `detection.data.restore` (single class `rib_fracture`).
   * Matcher weights and abstention thresholds are loaded verbatim from `configs/association/frac04.yaml`; operating thresholds are read strictly from the SHA-verified immutable snapshot `configs/association/xraydar_val_locked_v1.json` (`8d7694ad...`):
     * `score_mode="default"`: `0.50` for both `F0` and `F1-PROJECTED`.
     * `score_mode="val_fp_0.5"`: `0.40163135528564453` (`F0`), `0.20162290334701538` (`F1-PROJECTED`).
2. **Startup-Once & Fail-Closed Artifact Verification:**
   * Checkpoints and configs are downloaded/resolved, SHA-256 verified, and loaded into memory (`strict=True`, `eval()`) **once at application startup**, never per HTTP request.
   * Legacy `.onnx` detector files are explicitly rejected.
3. **Single Detector Representation in HTTP API (`APP-02` Contract):**
   * On non-sample `/api/analyze` requests with `detection == "ok"`, the backend returns unmodified `FRAC-04` `associations` and `boxes: []` (never two nonempty collections).
   * On `/api/sample`, `sample: true`, `detection: "illustration"`, `boxes` contains the two illustrative regions, `associations: []`, and `detection_model / detector / detector_device / detector_sha256` are `null`.
   * If segmentation fails or is unavailable while detection succeeds, detections are still returned in `associations` with `status: "undetermined"`, `rib_id: null`, `reason: "no_rib_masks"`, `rib_candidates: []`.
4. **Runtime vs Research Separation & Display Mask Boundary Note:**
   * Importing `ribmapx.pipeline.inference`, `ribmapx.pipeline.registry`, `ribmapx.app.inference`, and `ribmapx.app.server` is verified by automated test not to import `nibabel`, `scipy`, `onnxruntime`, `pytorch_lightning`, `monai`, `matplotlib`, `pandas`, `albumentations`, `ribmapx.drr`, `ribmapx.evaluation`, `ribmapx.segmentation.trainer`, or `ribmapx.detection.trainer`.
   * **Association vs Display Mask Resolution Note:** `FRAC-04` anatomical association always runs on native `(20, H, W)` probabilities restored via `cv2.INTER_LINEAR` (`restore_prob_mask_to_original`) before thresholding at `0.50`. For compact browser transport (`APP-02` contract), `/api/analyze` encodes the unpadded `512`-grid binary masks (`unpadded_probs >= 0.50`) plus `restore` index vectors (`Pillow NEAREST`). Because of the different resampling filters, edge pixels on the displayed mask may differ by 1–2 px from the `INTER_LINEAR` mask used internally for `associations` (verified IoU `>= 0.95` on non-square fixtures; `associations` itself matches `FRAC-04` bit-for-bit).

---

## 3. Repository Files & Public API Contracts

| File (Repo Path) | Action | Exact Purpose & Key Symbols |
|---|---|---|
| `configs/association/frac04.yaml` | Updated | Added verified HF `hf_filename`, `run_id`, and `SEG-S1` `safetensors_sha256` (`40a20417...`) without altering any threshold, weight, or existing SHA-256. |
| `src/ribmapx/pipeline/registry.py` | Created | `ModelArtifact`, `resolve_model_artifact`, `resolve_operating_threshold`, `resolve_device`, `normalize_model_id`, `verify_segmentation_release_dir`, `verify_detection_release_dir`, `load_locked_val_config`, `verify_sha256`. |
| `src/ribmapx/pipeline/inference.py` | Updated | Single canonical inference entrypoint (`RibMapXPipeline`, `RibMapXPipeline.from_registry`, `predict_segmentation_detailed`, `run_inference`, `predict_image`, `main` CLI). Deduplicated `prepare_seg_image` via `vindr`. |
| `src/ribmapx/pipeline/__init__.py` | Updated | Exports unified pipeline and registry public symbols. |
| `src/ribmapx/segmentation/__init__.py` | Updated | Lazy-loads training symbols (`Trainer`, `MaskedBCESoftDiceLoss`, `seed_everything`) via `__getattr__` so runtime inference stays isolated from training code. |
| `src/ribmapx/detection/data.py` | Updated | Strengthened `restore()` to enforce tensor rank, matching `boxes`/`scores`/`labels` lengths, and `0.0 <= scores <= 1.0`. |
| `src/ribmapx/app/inference.py` | Updated | Thin backend adapter (`Pipeline.from_registry`, `Pipeline.from_engine`, `Pipeline.local`, `Pipeline.analyze`, `load_release`, `restore_indices`). Removed legacy ONNX `load_detector`, `decode_boxes`, and center-only `associate`; filters placeholder `"segmentation"`/`"detector"` names and returns `None` consistently on failed branches. |
| `src/ribmapx/app/server.py` | Updated | Enriched `GET /api/status` with `detection_model`, `detector_info`, and `detector_device` while keeping `detector` (`str \| null` SHA-256) backward compatible with `app.js`. |
| `src/ribmapx/app/static/app.js` | Updated | Reads `status?.detection_model` before legacy `'ONNX'` fallback in `modelInfo()`. |
| `scripts/viewer.py` | Updated | Unified launcher CLI (`build_parser`, `resolve_startup_pipeline`, `main`) with `--seg-model`, `--det-model`, `--score-mode`, `--release`, `--seg-checkpoint`, `--detector/--det-checkpoint`, `--no-seg`, `--no-det`, `--device`, `--det-device`, `--cache-dir`, `--offline`, and per-branch SHA verification. |
| `pyproject.toml`, `uv.lock` | Updated | Minimal runtime core dependencies (added `torchvision`, `huggingface-hub`; pinned `numpy>=1.26,<2`; moved `nibabel` to `[drr]` and `scipy` to `[eval]`; removed legacy `onnxruntime` extra; added `[app]` and `[dev]`; regenerated and verified `uv.lock`). |
| `requirements_runtime.txt` | Created | Minimal deployment-only requirements file (12 runtime packages; zero training/DRR/eval/ONNX packages). |
| `.github/workflows/ci.yml` | Updated | Installs `-e '.[viewer,drr,eval]'` without legacy `onnx`/`onnxruntime`. |
| `docs/viewer.md` | Updated | Replaced legacy `--extra detector` / ONNX instructions with unified FRAC-04/APP-01 `SEG-S1` + `F1-PROJECTED` and `--device auto` documentation. |
| `tests/test_inference_engine.py` | Created | Unit, integration (`TestClient` including `GET /api/status` & detector failure isolation), non-square DICOM/PNG FRAC-04-vs-HTTP equivalence + pixel-level mask parity, `401/403 -> PermissionError`, P0 cross-branch SHA isolation, deferred-upscale / 0-det fast paths, CLI routing, and runtime import-isolation tests. |
| `tests/test_viewer.py`, `tests/test_association.py`, `tests/browser/check_workbench.py` | Updated | Updated detector stubs/assertions from removed ONNX adapter to FRAC-04 `RibMapXPipeline`, restored score `[0, 1]` and length-mismatch regression cases, pinned `SEG-S1` safetensors SHA-256, and aligned `check_workbench.py` JSON export assertions with `associations`. |

### Unified Python & HTTP API Specification (Frontend / APP-03 / APP-04 Reference)

#### Python Entrypoint (`src/ribmapx/pipeline/inference.py`)
```python
from ribmapx.pipeline import RibMapXPipeline, read_radiograph

engine = RibMapXPipeline.from_registry(
    seg_model="SEG-S1",          # "SEG-S1" | "SEG-S0" | None
    det_model="F1-PROJECTED",    # "F1-PROJECTED" | "F0" | None
    score_mode="default",        # "default" (0.50) | "val_fp_0.5" (locked val threshold)
    device="auto",               # "auto" | "cpu" | "cuda" | "cuda:0"
    local_files_only=False,
)
image_hw = read_radiograph("data/viewer/chest-pa.png")
result = engine.run_inference(image_hw, image_id="chest-pa")
```

#### HTTP Endpoints (`src/ribmapx/app/server.py`)
* `GET /api/status` → `200 OK`:
  ```json
  {
    "sample": true,
    "pacs": false,
    "segmentation": {
      "name": "SEG-S1",
      "run": "SEG-S1-42-001",
      "repo_id": "ribmap-x-team/rib-seg-drr-ft",
      "revision": "28a3dd4c6cb47fb5022f6031c2227f8e145c3029",
      "filename": "model.safetensors",
      "sha256": "40a204175555ebb1f0cedbf47722c936c63d43b63f83c13c816c910a96ba3660",
      "source": "huggingface"
    },
    "detector": "ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52",
    "detection_model": "F1-PROJECTED",
    "detector_info": {
      "name": "F1-PROJECTED",
      "run": "XRAYDAR-DET-F1-PROJECTED-42-001",
      "repo_id": "ribmap-x-team/rib-frac-det-f1-projected",
      "revision": "7e85030abf6555418ede050cd6d0e0616dfa74f2",
      "filename": "model.safetensors",
      "sha256": "ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52",
      "source": "huggingface",
      "score_threshold": 0.5,
      "score_mode": "default"
    },
    "device": "cpu",
    "detector_device": "cpu",
    "max_bytes": 33554432
  }
  ```
* `POST /api/analyze` (`Content-Type: application/octet-stream`, raw DICOM/PNG/JPEG `<= 32 MB`, `<= 8192 px/side`, `<= 16 MP`):
  * Success (`200 OK`):
    * Presentation: `width`, `height`, `original_shape_hw` (`[H, W]`), `format`, `view`, `image` (8-bit base64 PNG), `display` (DICOM VOI/calibration or `null`).
    * Segmentation: `segmentation` (`"ok" | "failed" | "unavailable"`), `segmentation_model`, `segmenter`, `labels` (`["R1",..,"R10","L1",..,"L10"]`), `threshold` (`0.5`), `geometry`, `restore` (`{"x": [...], "y": [...]}` or `null`), `masks` (`20` base64 PNGs at `geometry.resized_shape` when `ok`, else `[]`).
    * Detection & Association: `detection` (`"ok" | "failed" | "unavailable"`), `detection_model`, `detector`, `detector_device`, `detector_sha256`, `score_threshold`, `det_geometry`, `boxes` (`[]`), `associations`:
      ```json
      [
        {
          "bbox_xyxy": [1940.7, 670.0, 2179.8, 1144.2],
          "det_score": 0.5665,
          "status": "assigned",
          "rib_id": "L5",
          "side": "L",
          "reason": "assigned",
          "margin": 0.142,
          "rib_candidates": [
            {
              "rib_id": "L5",
              "side": "L",
              "score": 0.7812,
              "overlap_ratio": 0.42,
              "distance_px": 3.1,
              "seg_confidence": 0.88
            }
          ]
        }
      ]
      ```
      *(For abstained findings: `"status": "undetermined"`, `"rib_id": null`, `"side": null`, `"reason"` in `{"ambiguous_overlap", "ambiguous_margin", "insufficient_overlap", "no_candidate_within_reach", "low_association_score", "low_segmentation_confidence", "low_detection_confidence", "no_rib_masks", "out_of_bounds", "geometry_invalid", "invalid_detection_score", "outside_target_20_ribs"}`.)*
    * Timing & Device: `device`, `detector_device`, `inference_ms` (sum of successful model calls only; `null` when neither model succeeded).
  * Error codes: `413` (`> 32 MB`), `415` (wrong content-type), `422` (invalid/corrupt/unsupported DICOM or image), `429` (single-slot inference busy), `500` (sanitized internal error, no paths or patient data).
* `GET /api/sample`: cached checksum-verified CC0 film (`404` if not staged); returns `sample: true`, `detection: "illustration"`, 2 illustrative `boxes`, `associations: []`.
* `POST /api/reference`, `POST /api/pacs/{search,analyze,reference}`: preserved unchanged from `viewer_handoff.md`.

---

## 4. Off-Git External Artifacts, Checksums & Data Provenance

All 4 pinned Hugging Face repositories were audited directly via the HF API on `2026-12-25` and verified end-to-end with SHA-256 downloads:

| Model ID | HF Repository & Pinned Revision | Visibility | Weight File | Size | Exact SHA-256 (Verified Live) | Notes |
|---|---|---|---|---|---|---|
| **`SEG-S1`** *(default)* | `ribmap-x-team/rib-seg-drr-ft @ 28a3dd4c6cb47fb5022f6031c2227f8e145c3029` | Private (`HF_TOKEN` required) | `model.safetensors` | 26,519,296 B | `40a204175555ebb1f0cedbf47722c936c63d43b63f83c13c816c910a96ba3660` | Includes `config.json` & `experiment.json` (`source_checkpoint_sha256 = 14c1bbe5...`). |
| **`SEG-S0`** | `ribmap-x-team/rib-seg-no-drr @ 7f1ae11a2f54e14c52eb5da8765a95bc916a16e6` | Private (`HF_TOKEN` required) | `best.pt` | 76,200,350 B | `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6` | Includes `resolved_config.yaml` & `run_metadata.json` (`SEG-S0-42-001`). |
| **`F1-PROJECTED`** *(app default)* | `ribmap-x-team/rib-frac-det-f1-projected @ 7e85030abf6555418ede050cd6d0e0616dfa74f2` | Public | `model.safetensors` | 173,368,980 B | `ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52` | Includes `config.json`, `experiment.json`, `metrics.json`, `SHA256SUMS`. |
| **`F0`** | `ribmap-x-team/rib-frac-det-f0 @ 46e75daf519bb6fa961cedcd99d2c1aac9d176a9` | Public | `model.safetensors` | 173,368,980 B | `2986375d9424b4d662a2eed8dc66e3c32bdbb6c9b92c7dee1b3627d1d40328ca` | Includes `config.json`, `experiment.json`, `metrics.json`, `SHA256SUMS`. |
| **CC0 Sample CXR** | `data/viewer/chest-pa.png` (staged via `--fetch-sample`) | Public (CC0) | `chest-pa.png` | 4,198,015 B | `a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1` | Native `1956×2412` demo/transport test film only. |

### 1-Command Startup & CLI Inference Commands

```bash
# 1. Install minimal runtime deployment environment
pip install -r requirements_runtime.txt
# or editable package: pip install -e '.[app]'

# 2. Authenticate once for private SEG-S0 / SEG-S1 Hugging Face repos
export HF_TOKEN="<team_read_token>"   # or `hf auth login`

# 3. Launch unified backend + interactive viewer (default: SEG-S1 + F1-PROJECTED @ 0.50)
PYTHONPATH=src python scripts/viewer.py --fetch-sample --device auto

# Optional: run with locked validation FP=0.5 operating threshold (F1: 0.20162, F0: 0.40163)
PYTHONPATH=src python scripts/viewer.py --fetch-sample --seg-model SEG-S1 --det-model F1-PROJECTED --score-mode val_fp_0.5

# 4. Run unified single-image CLI inference (supports --offline once cached)
PYTHONPATH=src python -m ribmapx.pipeline.inference \
  --image data/viewer/chest-pa.png \
  --seg-model SEG-S1 --det-model F1-PROJECTED --score-mode default --device auto
```

---

## 5. Verification Evidence & Known Limitations

* **Automated Offline Test Suite:**
  * `PYTHONPATH=src .venv/Scripts/python.exe -m pytest -q tests` → **`439 passed` in `147.58s`** (0 failed, 0 skipped; 0 warnings under locked `numpy==1.26.4` in CI; 2 upstream `nibabel`/NumPy-2.0 deprecation warnings on local `.venv` with `numpy 2.5.5`), including:
    * `tests/test_inference_engine.py`: registry aliases, locked threshold checks, device type & `cuda:N` index bounds, `verify_detection_release_dir` + `SHA256SUMS` + `SEG-S0` metadata guards, HF `401/403 -> PermissionError` translation, P0 cross-branch SHA isolation, `prepare_seg_image` exact parity with `vindr`, `read_radiograph` EXIF/alpha/DICOM-magic checks, non-square (`240×360`, `360×240`) DICOM/PNG research-vs-HTTP equivalence + mask parity (`IoU >= 0.95`), `GET /api/status` contract, deferred native-mask upscale + 0-det centerline skip + zero-alloc `no_rib_masks`, CLI routing & `main()`, and subprocess runtime import isolation (zero `nibabel`, `scipy`, `onnxruntime`, `trainer`, `drr`, `evaluation`).
    * `tests/test_viewer.py` & `tests/test_association.py`: all viewer boundary, security, DICOM VOI/W-L, PACS, detector score `[0, 1]` & tensor-length mismatch guards, partial-failure (`no_rib_masks`), timing, and FRAC-04 association/abstention tests passing.
* **Lint, Formatting, Lockfile & Syntax:**
  * `ruff check src scripts tests` → `All checks passed!`
  * `ruff format --check src scripts tests` → `103 files already formatted`
  * `uv lock --check` → passed (`66 packages`)
  * `python -m compileall -q src scripts tests` → exit code `0`
* **Live Real-Model End-to-End Equivalence (Windows CPU, Python `3.12.15`, `torch 2.15.0+cpu`, `torchvision 0.29.2`, `huggingface-hub 1.33.0`):**
  * Verified live download + SHA-256 + metadata check for all 4 pinned HF models (`SEG-S1`, `SEG-S0`, `F1-PROJECTED`, `F0`) on native `1956×2412` CC0 `data/viewer/chest-pa.png`:
    * **`SEG-S1` + `F1-PROJECTED` (`default` `0.50`):** `20/20` active ribs, `n_assoc=0`, exact Research-vs-HTTP `associations` parity, `inference_ms=14883.77 ms` (CPU).
    * **`SEG-S1` + `F1-PROJECTED` (`val_fp_0.5` `0.20162`):** `20/20` active ribs, `n_assoc=0`, exact Research-vs-HTTP parity, `inference_ms=12752.63 ms` (HTTP) and `11799.14 ms` (unified offline CLI).
    * **`SEG-S0` + `F0` (`val_fp_0.5` `0.40163`):** `19/20` active ribs, `n_assoc=1` (`status=assigned`, `rib_id=L5`, `det_score=0.5665`, `bbox=[1940.7, 670.0, 2179.8, 1144.2]`), **100% identical** between `RibMapXPipeline.predict_image()` and `POST /api/analyze` (`inference_ms=11479.25 ms`, CPU). *(Technical transport/equivalence check on public CC0 image only — not clinical validation.)*
* **Honest Limitations:**
  * Local verification ran on **CPU only** (`cuda=False`); CUDA inference latency/VRAM telemetry must be measured on an actual GPU host in `APP-04`.
  * On the single public CC0 radiograph (`chest-pa.png`), the default pair **`SEG-S1 + F1-PROJECTED`** produced `n_assoc = 0` at both `0.50` and `0.20162` (and 0 real abstention cases occurred across all 4 models on CC0). Positive (`assigned`) and abstained (`ambiguous_overlap`, `no_rib_masks`) equivalence paths were verified end-to-end via non-square DICOM/PNG integration fixtures in `tests/test_inference_engine.py`, while live real-weight positive association (`L5`) was observed with `SEG-S0 + F0 @ val_fp_0.5`. Full multi-image per-`image_id` equivalence auditing on authorized development/validation cohorts (X-Raydar val / VinDr internal val) is handed off to `APP-03` using the unified CLI (`python -m ribmapx.pipeline.inference --image <dev_image> --output <out>/<image_id>.json`).
  * Headless Chrome Playwright checks (`tests/browser/check_{associations,workbench,viewer}.py`) were not run locally (no Playwright browser binary installed here) and should be run in `APP-04` against the integrated backend.
  * `SEG-S0` on Hugging Face is still stored as a training checkpoint (`best.pt`, `76.2 MB`, loaded via `torch.load(weights_only=False)` after mandatory pinned SHA-256 + `resolved_config.yaml`/`run_metadata.json` verification); `SEG-S1`, `F0`, and `F1-PROJECTED` all load weights-only `model.safetensors`.

---

## 6. Downstream Next Steps & Action Checklist

- [ ] **APP-03 (Scientific & End-to-End Validation):** Use `RibMapXPipeline.from_registry(...)` and `POST /api/analyze` on authorized development/validation images (never re-optimizing on holdouts) to verify application-vs-research parity and compile the official validation & failure-analysis report (`docs/app_task3_handoff.md`).
- [ ] **APP-04 (System Testing, Deployment & Release):**
  - [ ] Test clean-environment installation using `requirements_runtime.txt` (or `pip install -e '.[app]'`) with no training/CT/DRR dependencies or datasets.
  - [ ] Run Playwright browser checks (`tests/browser/check_associations.py`, `check_workbench.py`, `check_viewer.py`) against the integrated backend.
  - [ ] Benchmark CPU and CUDA latency, RAM, and VRAM on target hardware and document deployment + demo runbook in `docs/app_task4_handoff.md`.
- [ ] Keep all downloaded checkpoints, `data/viewer/`, and test outputs outside Git before merging to `main`.
