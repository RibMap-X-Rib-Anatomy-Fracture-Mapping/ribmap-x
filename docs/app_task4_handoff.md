# APP Task 4 — System Testing, Deployment & Release (AI & Contributor Handoff)

* **Task ID / Scope:** `APP-04` — Dependency standardization, automated setup/verification, minimal runtime bundle, Docker container, resilience & E2E browser testing, CPU vs RTX 5060 GPU benchmarks, CI/CD upgrade, HF model card sync, privacy audit, and `v1.0.0` release docs.
* **Date (UTC / Local):** `2026-12-25` (`UTC+7`)
* **Author / AI Agent:** Hữu Nguyên & Antigravity Agent
* **Protocol Version:** `docs/RibMap-X_experiment_protocol.md` **v1.1** + **FRAC-XRAYDAR-v1**
* **Git Branch:** `feat/app-04-deployment-release` (branched from `main @ a4109e6`)
* **Status:** `DONE` *(Clean CPU & RTX 5060 CUDA venvs, minimal bundle, Docker smoke, 6/6 Chrome E2E checks, privacy audit, 4 HF Model Card PRs, and final verification gates completed)*
* **Upstream Handoffs Read:** [app_task1_handoff.md](app_task1_handoff.md), [app_task2_handoff.md](app_task2_handoff.md), [viewer_handoff.md](viewer_handoff.md), [eval_ablation_handoff.md](eval_ablation_handoff.md), [pipeline_handoff.md](pipeline_handoff.md), [frac_task3_handoff.md](frac_task3_handoff.md)
* **Downstream Consumer(s):** Final SE374 defense/instructor demo, team lead HF PR review, optional `v1.0.0` Git tag & release

---

## 1. TL;DR & Scope Boundaries

* **Summary:** Hardened, benchmarked, packaged, and verified RibMap-X `v1.0.0` as a standalone, minimal-footprint research workstation that runs cleanly on both CPU and NVIDIA CUDA GPUs without retraining, datasets, CT volumes, or research bloat. Added automated environment setup/artifact verification, stdlib-only minimal deployment bundler (`56` files, `465 KB`), multi-stage non-root Docker container (`1.94 GB`), resilience/OOM/GPU fault handling, `/api/health`, 3-job CI/CD, repository privacy/secret scanner, 4 synced Hugging Face Model Card PRs, full offline & live Chrome E2E tests, and instructor demo/deployment guides.
* **In Scope (Completed & Verified):**
  * Packaging & config: `v1.0.0` bump, `ribmapx.detection.__init__`, console scripts (`ribmapx-viewer`, `ribmapx-infer`, `ribmapx-setup`), `opencv-python-headless>=4.9,<4.12` + `numpy>=1.26,<2` parity across `pyproject.toml`, `requirements_runtime.txt`, and `uv.lock`, `RIBMAPX_HOME` resolution.
  * Runtime hardening: `_classify_runtime_error`, `gc.collect()` before CUDA cache flush, guarded deferred native upscale, `seg_error_code` / `det_error_code`, `--image-id`, `--host`, `GET /api/health`, `version` in `GET /api/status`, explicit HTTP `503` for `MemoryError` / `torch.cuda.OutOfMemoryError`, packaged `ribmapx.app.cli` with compatible `scripts/viewer.py` wrapper.
  * Deployment tooling: `deploy.py` / `bootstrap_app.py`, `run_app.ps1`, `run_app.sh`, stdlib-only `bundle.py` / `build_release_bundle.py`, `Dockerfile`, `.dockerignore`, `benchmark_runtime.py`.
  * Security & HF governance: `audit_repo_privacy.py`, 4 canonical `docs/model_cards/*.md`, `sync_hf_model_cards.py` (`--audit`, `--validate-local`, `--create-pr`), 4 live HF Model Card PRs opened without altering weights or visibility.
  * Testing & CI: `tests/test_app04_system_resilience.py`, `tests/test_app04_deployment.py`, `tests/browser/_browser.py`, `tests/browser/check_release_e2e.py`, 3-job `.github/workflows/ci.yml` (`quality`, `runtime-packaging`, `browser-e2e`).
  * Docs: `README.md`, `docs/DEPLOYMENT_GUIDE.md`, `docs/DEMO_RUNBOOK.md`, `docs/RELEASE_NOTES.md`, `docs/HF_GOVERNANCE_AND_MODEL_CARDS.md`, `docs/viewer.md`.
* **Out of Scope / Explicitly NOT Done:**
  * No model retraining, threshold retuning, or holdout evaluation (`49` VinDr holdout and `188` X-Raydar test untouched).
  * Did NOT merge the 4 HF Model Card PRs or change `rib-frac-det-{f0,f1-projected}` visibility (left for team lead review).
  * Pre-existing untracked files `src/ribmapx/detection/kaggle_source.py` and `src/ribmapx/detection/real_staging.py` left untouched and untracked.

---

## 2. Locked Decisions & Protocol Invariants (Do Not Alter)

1. Zero drift from Protocol v1.1 / `FRAC-XRAYDAR-v1`: `seed=42`, `20` independent sigmoid channels `R1..R10, L1..L10`, zero softmax/argmax, fail-closed SHA-256 verification against `configs/association/frac04.yaml` and `configs/association/xraydar_val_locked_v1.json`.
2. Strictly loopback default (`--host 127.0.0.1`); `--host 0.0.0.0` is documented strictly for container networking behind `127.0.0.1:8765:8765` with `TrustedHostMiddleware`.
3. Runtime bundle uses a strict allowlist (zero `drr`, `evaluation`, `visualization`, `trainer.py`, `notebooks`, `experiments`, `tests`, datasets, or unapproved weights).
4. Research source code remains in the Git repository for full paper reproducibility while runtime deployment ships only the minimal allowlisted subset.

---

## 3. Repository Files & Public API Contracts

| File (Repo Path) | Action | Key Symbols / Purpose |
|---|---|---|
| `src/ribmapx/__init__.py`, `pyproject.toml`, `uv.lock`, `requirements_runtime.txt` | Updated | `1.0.0` version, console scripts, `opencv-python-headless>=4.9,<4.12` + `numpy>=1.26,<2` parity |
| `src/ribmapx/detection/__init__.py` | Created | Explicit package marker for runtime wheel/bundle packaging |
| `src/ribmapx/pipeline/registry.py` | Updated | `RIBMAPX_HOME` fallback in `resolve_repo_path` and default config lookup |
| `src/ribmapx/pipeline/inference.py` | Updated | `_classify_runtime_error`, `seg_error_code`/`det_error_code`, guarded upscale, `--image-id` |
| `src/ribmapx/app/server.py`, `src/ribmapx/app/inference.py` | Updated | `GET /api/health`, `version` in `/api/status`, HTTP `503` OOM handler, `resolve_repo_path` |
| `src/ribmapx/app/cli.py`, `scripts/viewer.py` | Created / Updated | Packaged viewer CLI (`--host`) + monkeypatch-compatible wrapper |
| `src/ribmapx/app/deploy.py`, `scripts/bootstrap_app.py` | Created | `inspect_environment`, `prepare_artifacts`, `main` (`--check-env`, `--prepare-only`, `--open-browser`) |
| `src/ribmapx/app/bundle.py`, `scripts/build_release_bundle.py` | Created | Stdlib-only `build_release_bundle`, `verify_bundle_cleanliness`, `DEPLOYMENT_MANIFEST.json` |
| `scripts/run_app.ps1`, `scripts/run_app.sh` | Created | One-command clean venv setup (auto CPU/CUDA), HF verification & launch |
| `scripts/benchmark_runtime.py` | Created | Zero-extra-dep CPU/GPU latency, HTTP API, 64-bit RSS RAM & VRAM profiler |
| `scripts/audit_repo_privacy.py` | Created | Tracked-file medical data, weight, archive, secret & LF line-ending auditor |
| `scripts/sync_hf_model_cards.py`, `docs/model_cards/*.md` | Created | Canonical HF model cards + `--audit` / `--validate-local` / `--create-pr` |
| `Dockerfile`, `.dockerignore` | Created | Multi-stage non-root (`uid 10001`) minimal runtime container |
| `.github/workflows/ci.yml` | Updated | 3 jobs: `quality`, `runtime-packaging`, `browser-e2e` |
| `tests/test_app04_system_resilience.py`, `tests/test_app04_deployment.py` | Created | Abnormal input, OOM/GPU fault, security/PHI, bundle isolation, dependency/privacy/card checks |
| `tests/browser/_browser.py`, `tests/browser/check_release_e2e.py` | Created | Shared Chrome/Chromium launcher + zoom/pan/contrast/W-L/resize/error/live E2E checks |
| `tests/browser/check_{viewer,workbench,associations}.py` | Updated | Use shared `launch_browser(pw)` |
| `README.md`, `docs/{DEPLOYMENT_GUIDE,DEMO_RUNBOOK,RELEASE_NOTES,HF_GOVERNANCE_AND_MODEL_CARDS}.md`, `docs/viewer.md` | Created / Updated | End-user, deployment, instructor demo, release notes & HF governance docs |

---

## 4. Off-Git External Artifacts & Hugging Face PRs

- **Local benchmark evidence (gitignored):** `outputs/benchmarks/app04_cpu_isolated.json`, `outputs/benchmarks/app04_gpu_isolated.json` (plus tracked aggregate summary `docs/app04_benchmark_summary.json` and full report `docs/APP04_BENCHMARK_REPORT.md`).
- **Minimal bundle smoke test (cleaned from `%TEMP%` after verification):** `56` files, `465,362 B` uncompressed, `192,817 B` zip (`SHA-256: d6e719762910323731ecbdcd5692e92d9d43a84ad231c87ba866e9d87c3af621`).
- **Docker image:** `ribmapx-runtime:1.0.0` (`1.94 GB`, image ID `9e9c31669da7`, `uid 10001`, `ISOLATION_OK`).
- **4 Hugging Face Model Card PRs opened (weights & pinned `main` SHAs untouched):**
  - `SEG-S1`: https://huggingface.co/ribmap-x-team/rib-seg-drr-ft/discussions/1
  - `SEG-S0`: https://huggingface.co/ribmap-x-team/rib-seg-no-drr/discussions/1
  - `F0`: https://huggingface.co/ribmap-x-team/rib-frac-det-f0/discussions/1
  - `F1-PROJECTED`: https://huggingface.co/ribmap-x-team/rib-frac-det-f1-projected/discussions/1

---

## 5. Verification Evidence & Honest Limitations

* **Clean CPU venv (`%TEMP%\ribmapx_clean_cpu`, Python `3.12.15`, `torch 2.16.0+cpu`, `numpy 1.26.4`, `opencv-python-headless 4.11.0.86`, `ribmapx 1.0.0`):**
  * `ZERO_FORBIDDEN_PACKAGES`; `bootstrap_app.py --prepare-only --device cpu --fetch-sample` verified `SEG-S1`, `F1-PROJECTED`, and CC0 sample.
* **Clean CUDA GPU venv (`%TEMP%\ribmapx_clean_gpu`, Python `3.12.15`, `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, **NVIDIA GeForce RTX 5060 `sm_120`, `8,123.8 MiB`**):**
  * `bootstrap_app.py --prepare-only --device auto` selected CUDA and verified all 4 pinned HF models (`SEG-S1`, `SEG-S0`, `F1-PROJECTED`, `F0`).
* **Isolated CPU vs RTX 5060 GPU Benchmark (`cc0_chest_pa`, `1956×2412`, fresh OS subprocess per profile; full tables in [APP04_BENCHMARK_REPORT.md](APP04_BENCHMARK_REPORT.md)):**
  * `SEG-S1` + `F1-PROJECTED` (`default`): CPU med `13,344.16 ms` → GPU med **`482.99 ms`** (**`27.63×`**), HTTP `13,508.64 → 765.13 ms` (`17.66×`), Peak RSS `2,636.89 / 1,847.37 MiB`, VRAM `2,153.95 MiB` alloc / `2,866.0 MiB` reserved, `20/20` ribs (**mean Dice `0.999360`**, min `0.995846`, max area diff `8 px`).
  * `SEG-S1` + `F1-PROJECTED` (`val_fp_0.5`): CPU med `12,647.02 ms` → GPU med **`483.24 ms`** (**`26.17×`**), HTTP `12,950.67 → 742.53 ms` (`17.44×`), Peak RSS `2,641.69 / 1,896.08 MiB`, VRAM `2,153.95 MiB` alloc / `2,866.0 MiB` reserved.
  * `SEG-S1` only: CPU med `411.69 ms` → GPU med **`96.45 ms`** (`4.27×`), HTTP `652.34 → 369.43 ms` (`1.77×`), Peak RSS `726.55 / 1,445.68 MiB`, VRAM `218.58 MiB` alloc / `334.0 MiB` reserved.
  * `SEG-S0` + `F0` (`val_fp_0.5`, positive `L5` detection): CPU med `13,542.12 ms` → GPU med **`1,607.45 ms`** (`8.42×`), HTTP `13,699.12 → 1,977.44 ms` (`6.93×`), Peak RSS `2,658.36 / 2,476.45 MiB`, VRAM `2,153.95 MiB` alloc / `2,866.0 MiB` reserved, `19/19` ribs (**mean Dice `0.999316`**, min `0.998042`, max area diff `5 px`), exact `L5` match (`score`: `0.566468` CPU vs `0.566947` GPU, max box delta `0.1708 px`).
* **Automated Verification Gates:**
  * `PYTHONUTF8=1 PYTHONPATH=src .venv/Scripts/python.exe -m pytest -q tests` → **`449 passed, 2 warnings in 133.70s`**.
  * `ruff check src scripts tests` → `All checks passed!`; `ruff format --check src scripts tests` → `118 files already formatted`; `uv lock --check` → `66 packages`; `scripts/audit_repo_privacy.py` → `922 tracked files, 0 violations`; `run_app.ps1` AST parse → `0 errors`; Git Bash `bash -n scripts/run_app.sh` → `exit 0`.
* **Docker Container Smoke Test:** `ribmapx-runtime:1.0.0` (`1.94 GB`, `uid 10001`, `ISOLATION_OK`, `/api/health` `200 OK`, `/api/status` `version: 1.0.0`).
* **Playwright Chrome E2E Suite (`6/6` passed):**
  * Offline: `check_workbench.py`, `check_associations.py`, `check_release_e2e.py` (zoom/pan, contrast/brightness/invert, DICOM W/L, resize/focus, `422`/`413`/`503` recovery).
  * Live real models: `check_viewer.py` (`SEG-S1` local), `check_release_e2e.py --live` (`SEG-S1 + F1-PROJECTED` on RTX 5060), `check_release_e2e.py --live --expect-ai` (`SEG-S0 + F0 val_fp_0.5` live `L5` on RTX 5060).
* **Honest Limitations:**
  * GitHub Actions remote runner (`ubuntu-latest`) has not yet executed the updated 3-job `ci.yml` (verified locally on Windows; push/PR triggers CI).
  * `bash -n scripts/run_app.sh` verified only if `bash` is present on host (see final gate log).
  * Live real-model Docker test ran `--no-seg --no-det` (full model download inside container uses identical code path as clean CPU venv).

---

## 6. Downstream Next Steps & Manual Checklist

- [ ] Review and merge the 4 Hugging Face Model Card PRs linked in Section 4 (`docs/HF_GOVERNANCE_AND_MODEL_CARDS.md`).
- [ ] Decide repository visibility for `ribmap-x-team/rib-frac-det-f0` and `ribmap-x-team/rib-frac-det-f1-projected`.
- [ ] Open PR from `feat/app-04-deployment-release` → `main` (confirm all 3 GitHub Actions jobs turn green), merge, and optionally tag `v1.0.0`.
- [ ] Use [docs/DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) for the SE374 instructor presentation.
