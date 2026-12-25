# RibMap-X Release Notes — `v1.0.0`

**Release Date:** `2026-12-25` · **Protocol:** `docs/RibMap-X_experiment_protocol.md` v1.1 + `FRAC-XRAYDAR-v1`  
**Scope:** Stable research workstation release (`APP-04`), unified inference runtime, automated setup/deployment, minimal bundle & Docker container, full E2E testing, and Hugging Face governance sync.

> **Disclaimer:** Research prototype only — not clinically validated and not intended for diagnosis or patient care.

---

## Highlights (`v1.0.0`)

1. **Unified Runtime & Packaging:**
   - Single canonical inference engine (`RibMapXPipeline`, CLI `ribmapx-infer`), web workstation (`ribmapx-viewer`), and setup/verification CLI (`ribmapx-setup`).
   - Standardized minimal dependencies (`requirements_runtime.txt` exact parity with `pyproject.toml`, `numpy>=1.26,<2`, `opencv-python-headless>=4.9,<4.12`, `uv.lock` synced).
   - Added `RIBMAPX_HOME` fallback config resolution and explicit `ribmapx.detection` package init.
2. **Resilience, Health Endpoint & Safety:**
   - Added `GET /api/health` and `version: "1.0.0"` in `GET /api/status`.
   - Added sanitized `seg_error_code` / `det_error_code` (`cuda_oom`, `out_of_memory`, `gpu_error`, `inference_error`), `gc.collect()` before CUDA cache clearing, guarded deferred native mask upscaling, and explicit HTTP `503` recovery for `MemoryError` / `torch.cuda.OutOfMemoryError`.
   - Added `--image-id` to `ribmapx-infer` and `--host` to `ribmapx-viewer` (default strictly loopback `127.0.0.1`).
3. **Minimal Deployment Bundle, Launchers & Docker:**
   - Stdlib-only `scripts/build_release_bundle.py` builds a verified **56-file (`465,362 B`, `192,817 B` zip)** runtime-only bundle excluding all training, CT, DRR, evaluation, and dataset files.
   - One-command launchers `scripts/run_app.ps1` (Windows PowerShell 5.1+) and `scripts/run_app.sh` (Linux/macOS).
   - Multi-stage non-root `Dockerfile` (`ribmapx-runtime:1.0.0`, **`1.94 GB`**, `uid 10001`, healthcheck enabled).
4. **CI/CD, Privacy Audit & Model Card Sync:**
   - `scripts/audit_repo_privacy.py` enforces zero tracked datasets, medical images, checkpoints, archives, secrets, and LF endings (`0` violations across `922` tracked files).
   - Upgraded `.github/workflows/ci.yml` to 3 jobs: `quality`, `runtime-packaging`, and `browser-e2e`.
   - Created canonical `docs/model_cards/*.md` and opened 4 HF Model Card sync Pull Requests (`docs/HF_GOVERNANCE_AND_MODEL_CARDS.md`).

---

## Pinned Model Artifacts (SHA-256 Verified)

| Model ID | Hugging Face Repo & Revision | File | SHA-256 | Visibility |
|---|---|---|---|---|
| `SEG-S1` *(default)* | `ribmap-x-team/rib-seg-drr-ft @ 28a3dd4c6cb47fb5022f6031c2227f8e145c3029` | `model.safetensors` | `40a204175555ebb1f0cedbf47722c936c63d43b63f83c13c816c910a96ba3660` | Private |
| `SEG-S0` | `ribmap-x-team/rib-seg-no-drr @ 7f1ae11a2f54e14c52eb5da8765a95bc916a16e6` | `best.pt` | `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6` | Private |
| `F1-PROJECTED` *(app default)* | `ribmap-x-team/rib-frac-det-f1-projected @ 7e85030abf6555418ede050cd6d0e0616dfa74f2` | `model.safetensors` | `ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52` | Public *(review)* |
| `F0` | `ribmap-x-team/rib-frac-det-f0 @ 46e75daf519bb6fa961cedcd99d2c1aac9d176a9` | `model.safetensors` | `2986375d9424b4d662a2eed8dc66e3c32bdbb6c9b92c7dee1b3627d1d40328ca` | Public *(review)* |
| CC0 Sample CXR | `data/viewer/chest-pa.png` | `chest-pa.png` | `a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1` | CC0 |

---

## Known Limitations & Pending Human Decisions

- **Research-only scope:** Single-user local workstation (no auth/RBAC/audit trail/PACS write-back). Not clinically validated.
- **Fracture detector accuracy:** Very low exploratory AP/FROC on X-Raydar test (`n = 23` boxes, Job `482608`); never interpret zero detections as fracture exclusion.
- **Single locked seed (`42`):** Protocol v1.1 ablation does not measure multi-seed training variance.
- **`SEG-S0` format:** Still stored on HF as training checkpoint `best.pt` (`weights_only=False` after mandatory SHA-256 + metadata verification).
- **Pending manual governance actions:** Review/merge the 4 HF Model Card PRs listed in [docs/HF_GOVERNANCE_AND_MODEL_CARDS.md](HF_GOVERNANCE_AND_MODEL_CARDS.md) and confirm whether `rib-frac-det-f0` and `rib-frac-det-f1-projected` should stay Public or become Private.
