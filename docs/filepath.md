# RibMap-X — Repository Path Map

> **Purpose:** A shared directory map for contributors and coding agents. Use it to decide **where a file belongs**. This is not a coding-rules or agent-instructions document.

## Repository layout

| Path | What belongs here |
| --- | --- |
| `.github/workflows/` | GitHub Actions workflows (CI). |
| `configs/` | Version-controlled experiment, preprocessing, training and inference configurations; no datasets or secrets. |
| `src/ribmapx/preprocessing/` | Image loading, validation, preprocessing and transformations. |
| `src/ribmapx/drr/` | CT-to-DRR projection and label-projection logic. |
| `src/ribmapx/segmentation/` | Rib segmentation, instance labels and rib numbering. |
| `src/ribmapx/detection/` | Rib-fracture detection models and postprocessing. |
| `src/ribmapx/association/` | Mapping detected fractures to rib identity and left/right side. |
| `src/ribmapx/uncertainty/` | Confidence, calibration and abstention logic. |
| `src/ribmapx/pipeline/` | End-to-end orchestration of the preceding modules. |
| `src/ribmapx/evaluation/` | Evaluation metrics and benchmark logic. |
| `src/ribmapx/visualization/` | Rendering masks, bounding boxes and annotated outputs. |
| `src/ribmapx/app/` | Application/UI integration code. |
| `scripts/` | Thin executable entry points for data preparation, DRR, training, evaluation and inference; reusable logic stays in `src/`. |
| `tests/unit/` | Tests for individual functions and modules. |
| `tests/integration/` | Tests for interactions between modules. |
| `notebooks/` | Exploratory analysis and research notebooks; remove embedded outputs before committing. |
| `docs/` | Project documentation, methodology and this path map. |
| `.gitignore` | Patterns excluding private, large or generated local artifacts from Git. |

## Outside GitHub

| Location | What belongs here |
| --- | --- |
| Local/lab storage (`data/`, `datasets/`) | Raw CT/X-ray data, labels, processed images and generated DRRs. |
| Local/lab storage (`models/`, `checkpoints/`) | Training checkpoints and exported weights. |
| Local/lab storage (`outputs/`, `runs/`) | Predictions, logs, figures and experiment artifacts. |
| Hugging Face Hub | Only datasets/models the team is authorized to store or share. |

**Placement rule:** Put reusable implementation in `src/ribmapx/`, commands in `scripts/`, parameters in `configs/`, tests in `tests/`, and explanations in `docs/`. Create extra subfolders only when needed. The local storage names above are **not tracked repository folders**; do not commit medical data, model weights, credentials or generated outputs to GitHub.

## S0 Task 2 — Model & Training (Thành Nguyên)

Task 2 follows the unchanged, locked `configs/segmentation/s0.yaml` and
`docs/RibMap-X_experiment_protocol.md`. It implements segmentation, not fracture
detection; no DRR or final holdout is used for training/checkpoint selection.

| File | Responsibility |
| --- | --- |
| `src/ribmapx/segmentation/model.py` | `build_model(config, pretrained=True)`: U-Net++ / EfficientNet-B0, ImageNet encoder, 20 independent logits ordered R1–R10, L1–L10. |
| `src/ribmapx/segmentation/trainer.py` | Masked BCE + Soft Dice, AdamW, valid-channel-weighted accumulation, validation, scheduler, early stopping, atomic checkpoints and epoch-boundary resume. |
| `tests/test_training.py` | Loss/gradient numerics, missing labels, accumulation, stateful resume, checkpoint selection and data-provenance checks. |
| `tests/unit/test_model.py` | Real architecture forward/backward and raw-logit output, offline without downloading weights. |

### Environment and checks

The verified environment uses Python 3.11, PyTorch 2.5.1, torchvision 0.20.1,
segmentation-models-pytorch 0.3.4, NumPy 1.x and PyYAML 6.x. Until Task 4 adds
project packaging, install explicitly from the repository root:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  'torch==2.5.1' 'torchvision==0.20.1' \
  'segmentation-models-pytorch==0.3.4' 'numpy>=1.24,<2' \
  'PyYAML>=6,<7' 'pytest>=8,<10' 'ruff>=0.14,<1'
PYTHONPATH=src .venv/bin/python -m pytest -q tests
.venv/bin/ruff check --isolated src scripts tests
.venv/bin/ruff format --isolated --check src scripts tests
```

The existing CI installs CPU-only Torch wheels and these model dependencies;
training tests execute without a GPU, medical files or network weight downloads.
Actual new S0 runs use `build_model(config)`; ImageNet download errors propagate.
`pretrained=False` is only an explicit offline architecture check or construction
immediately before restoring a complete checkpoint, not a new S0 initialization.

### Contract with Tasks 1, 3 and 4

Task 1 provides iterable batches with:

| Key | Required value |
| --- | --- |
| `image` | Finite floating tensor `[B,3,H,W]`, already jointly preprocessed/augmented with masks; real S0 uses 512×512. |
| `masks` | Tensor `[B,20,H,W]`; verified entries in `[0,1]`. Invalid channels may contain NaN and are excluded before loss arithmetic. |
| `valid_channels` | Boolean tensor `[B,20]`; a missing/unverified rib is not a confirmed negative. |
| Additional metadata | Preserved for Task 3, including original-size geometry. Explicit `split=test/holdout` batches are rejected by `fit`. |

Task 3 supplies a **required** `metric_factory()` returning a fresh accumulator
with `update(logits, batch)` and `compute() -> {"macro_dice": float, ...}`.
`macro_dice` must average eligible positive ribs within each image, then average
eligible images equally; confirmed absent ribs and unverified ribs are excluded
from this primary score. Task 3 owns original-size restoration and secondary
metrics. The trainer prefixes keys with `val_`; it never invents a replacement
metric. Split guards do not replace Task 1's frozen-manifest/ID-leakage checks.

Task 4 calls `seed_everything(seed)` **before** constructing the model/loaders,
then `Trainer(model, config, seed=seed, device=..., run_dir=...,
metric_factory=..., metadata=...)` and `fit(train_loader, val_loader)`.
Run for locked seed: **42** (Protocol v1.1 locks single seed 42 for primary S0/S1 benchmark; legacy v1.0 initially defined 42, 123, 2026).
Task 4 still owns the entrypoint, dataset/split hashes, resolved config, run ID,
Git/software provenance, logs and controlled release. These modules do not
implement or bypass the other members' dataloader/evaluation/pipeline tasks.

### Loss, checkpoint and resume semantics

- BCE averages pixels per verified image–rib pair. Soft Dice is computed per
  pair; the configured weighted sum averages those valid pairs.
- Accumulation normalizes gradients by the actual valid-pair count in each
  window, including the short last window. Entirely unverified micro-batches do
  not run the network; entirely unverified windows do not apply AdamW decay.
- CUDA uses autocast/GradScaler as configured; CPU runs full precision. Loss
  reductions promote half precision to float32 without narrowing float64.
- `last.pt` saves every completed epoch; `best.pt` saves strict improvements in
  `val_macro_dice`, including a valid first score of zero. Epoch indices and
  `best_epoch` are zero-based. Scheduler/early stopping monitor validation only.
- Full state includes model, optimizer, scheduler, scaler, epoch/step counters,
  best score, early-stopping state, history, config, seed, metadata, Python/NumPy/
  Torch RNG and loader/sampler generators.
- Resume into the same run directory with `load_checkpoint(path,
  train_loader=train_loader)`, then `fit(...)`. `end_epoch=N` pauses after N
  completed epochs without changing the locked maximum. It is not a mid-epoch
  checkpoint. Config/seed and supplied dataset/split hashes must match; Task 4
  must verify data provenance not supplied to the trainer.
- Exact resume requires unchanged data/loaders and `num_workers=0`;
  `persistent_workers=True` is rejected. Cross-hardware/library-version
  bitwise reproducibility is not promised.
- Full-state checkpoints use Python pickle through
  `torch.load(weights_only=False)` and must be **trusted local files**. Do not
  load arbitrary downloaded checkpoints through this training-resume API.

### Verification and remaining integration

Local verification: **29 tests passed**. The actual ImageNet-initialized model
produced `[1,20,512,512]` from `[1,3,512,512]`. Synthetic CPU training for **two
epochs per locked seed** updated the encoder; restoring an epoch-1 checkpoint
and continuing matched uninterrupted weights, history and RNG bit-for-bit.
The smoke used 64×64 synthetic training tensors and a throwaway Dice accumulator,
not medical data or the pending production Task 3 implementation.
Local-only smoke evidence remains in the original working copy; generated
artifacts and checkpoints are not part of this source-code transfer.

**Not verified here:** CUDA AMP on a GPU, real VinDr-RibCXR training, full
100-epoch experiments, Task 1/3/4 integration or final holdout scores.
Synthetic scores are not research results. The spreadsheet, locked protocol and
experiment configuration are unchanged; no code or weights were pushed.

Architecture reference: [authors' model factory at pinned revision](https://github.com/vinbigdata-medical/MIDL2021-VinDr-RibCXR/blob/6bf79f19e3f56f7d3a77c7b90bf6c0af107774bc/cvcore/model/model_zoo.py).

## S1 Task 1 & Task 2 — RibSeg v2 CT Prep & PA DRR Pipeline

Completed under Protocol v1.1 (`docs/RibMap-X_experiment_protocol.md`) with 120 passing offline tests (`tests/test_ribseg_data.py`, `tests/test_drr_renderer.py`) and full 647-CT production rendering verified on UIT-HPC NVIDIA H200 (`job 198225`).

## S0 vs S1 Ablation Evaluation

| File | Responsibility |
| --- | --- |
| `src/ribmapx/evaluation/ablation.py` | `paired_bootstrap_delta`, `identify_failure_cases`, `evaluate_ablation`, `export_ablation_report`. |
| `scripts/evaluate_ablation.py` | CLI entrypoint (`--synthetic-smoke` or `--s0-eval-json` + `--s1-eval-json`) with threshold/split/checkpoint provenance checks. |
| `tests/test_ablation_eval.py` | Unit and integration tests for paired bootstrap, JSON loading, and metadata validation. |

| File | Responsibility |
| --- | --- |
| `src/ribmapx/drr/ribseg_data.py` | Task 1: NIfTI loader (local dir, `.zip`, Zenodo HTTP Range, Hugging Face stream), canonical `LPS` reorientation, author-verified `24 -> 20` rib mapping (`R1..R10, L1..L10`), 3D QA gate, frozen 80/20 split manager (`seed=42`), `RibSegVolume`, `RibSegCTDataset`, `load_ct_and_rib_masks`. |
| `src/ribmapx/drr/renderer.py` | Task 2: Perspective PA cone-beam Beer-Lambert DRR ray-caster (CPU & deterministic CUDA), synchronous 20-channel binary mask projection (zero argmax/softmax), 2D QA gate (`evaluate_drr_qa`), 4-panel visual QA overlays (`save_drr_qa_overlay`). |
| `src/ribmapx/drr/dataset.py` | Task 2: Lossless 16-bit PNG + compressed 20-channel `.npz` exporter, SHA-256 manifest builder/merger/validator, `DRRSegmentationDataset` + `collate_drr` (100% preprocessing/augmentation parity with `VinDrDataset` and `Trainer`). |
| `configs/drr/pa_calibrated_v1.yaml` | Locked PA camera configuration (`SDD=1800mm`, `SOD=1600mm`, `detector=460x460mm`, `512x512`, `ray_step=1.0mm`, `centering_mode=ribcage_center`, `mask_hit_threshold=0.5mm`, `camera_config_sha256=b1c5a7bc029d69f156d9a4b1d0a2613e9d27f43d88b7a2d1d08356b2911452a6`). |
| `configs/segmentation/s1_pretrain.yaml` | Locked `SEG-S1` DRR pretraining configuration (`max_epochs=60`, `lr=3e-4`, `patience=12`, `seed=42`, `init_from_s0_checkpoint=false`). |
| `configs/splits/ribseg_ct_v1.json` | Git-tracked copy of the frozen 80/20 RibSeg v2 CT split (`517 train`, `130 val`, `13 excluded`, `seed=42`, `core_partitions_sha256=a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b`) so every team member has the exact split immediately upon `git pull`. |
| `docs/s1_drr_hpc_run_report.json` | Git-tracked structured telemetry report from the full 647-CT NVIDIA H200 run (`job 198225`: `646 valid = 516 train + 130 val`, `1 excluded = RibFrac439`, `drr_manifest_sha256=1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b`). |
| `docs/s1_task1_handoff.md` | Full technical AI handoff specification for S1 Task 1 -> S1 Task 2 / Task 3. |
| `docs/s1_task2_handoff.md` | Full technical AI handoff specification for S1 Task 2 -> S1 Task 3 (DRR Pretraining & VinDr Fine-tuning). |
| `docs/HANDOFF_INDEX.md` | **Mandatory Session-Start Registry**: central index of all `docs/*handoff*.md` files, track dependencies, and off-Git Drive/HF/HPC artifact SHA-256s. |
| `docs/HANDOFF_TEMPLATE.md` | Standardized 6-section full-context handoff template every contributor/agent must fill upon completing any task. |
| `.github/copilot-instructions.md` | GitHub Copilot entry instructions pointing to `AGENTS.md`, `docs/HANDOFF_INDEX.md`, and `docs/HANDOFF_TEMPLATE.md`. |
| `.github/pull_request_template.md` | Pull Request checklist enforcing Protocol v1.1 invariants, handoff authoring, and CI checks. |
| `docs/ribseg_v2_data_guide.md` | Cloud/HPC/Colab data acquisition, calibration findings, and standalone handover instructions. |
| `scripts/inspect_ribseg.py` | Task 1 CLI for local/remote CT audit, split generation, and manifest verification. |
| `scripts/render_drr_dataset.py` | Task 2 CLI for camera calibration, local/remote/hybrid DRR rendering, sharding, and SHA-256 verification. |
| `scripts/run_hpc_drr.sh` & `scripts/stage_hpc_dataset_tmp.sh` | Self-contained 1-command UIT-HPC Slurm runner and ephemeral compute-node `/tmp` staging utility. |

## S1 Task 3 — Two-stage Training (Thành Nguyên)

| File | Responsibility |
| --- | --- |
| `configs/segmentation/s1.yaml` | Orchestration links to locked S0, DRR pretrain and real fine-tune configs. |
| `configs/segmentation/s1_finetune.yaml` | Real Stage B settings identical to S0; S1 experiment/DRR origin and approved HF tracking. |
| `src/ribmapx/segmentation/s1.py` | `load_stage_configs`, `run_pipeline`: DRR best full-model transfer, fresh Stage B training state, dataset hashes, immutable completed stages and same-directory epoch resume. Reuses existing model/Trainer/preprocessing/metrics. |
| `scripts/train_s1.py` | Production or offline synthetic CLI; explicit stage selection, resume and absolute exclusive pause boundary. |
| `scripts/run_hpc_s1.sh` | UIT-HPC Slurm runner: `/home`-safe caches, DRR archive SHA-256 verification & `$SLURM_TMPDIR` extraction, GPU smoke test, live `stderr` epoch streaming, `RUN_SUMMARY.md`, and non-overwriting checkpoint export. |
| `tests/test_s1_pipeline.py` | Behavioral cases covering transfer, optimizer reset, resume (including cross-dir `$SLURM_TMPDIR` resume), CWD resolution, live logging, interruption recovery, and provenance/config/overwrite rejection. |
| `docs/s1_task3_handoff.md` | Full API, locked decisions, artifact provenance, exercised commands, verification limits and production-run checklist. |

Also updated `src/ribmapx/preprocessing/vindr.py`: directory aliases differing
only by `Data`/`data` deduplicate by device/inode on case-insensitive filesystems.
The existing regression failed before this fix and passed afterward.

Verification: **154 tests passed**; Ruff lint/format and syntax checks passed.
Native U-Net++/EfficientNet-B0 CLI smoke completed 2 epochs in each stage on CPU.
A native-model epoch-1 pause/resume matched uninterrupted model/optimizer,
scheduler/scaler, history and RNG state exactly. Compact local-only evidence:
`experiments/runs/s1-task3-smoke-summary.json`; temporary synthetic checkpoints
were removed. **No production S1 training, CUDA verification, HF upload or final
holdout result is claimed.** See the handoff before running production.

## FRAC-01

- `src/ribmapx/preprocessing/fracture_data.py` inventories RibFrac CT volumes, fracture masks and S1 geometry.
- `scripts/frac01/fetch_ct_headers.py` and `verify_ct_headers.py` reproduce the CT header audit. Historical real-image audit tooling is documented through the archived handoff linked from [FRAC-01](frac_task1_handoff.md).
- `tests/test_fracture_data.py` exercises the CT intake contract.

## FRAC-02 — Projection & reader QA

- `scripts/prepare_frac02_inputs.py`: select verified official train/val cases from the FRAC-01 audit.
- `scripts/generate_fracture_drr.py`: CLI for `ribmapx.drr.generate_fracture_dataset`; `src/ribmapx/drr/fracture_pipeline.py` owns review validation, provenance and detector export.
- `scripts/generate_fracture_drr.py --raw-root ... --projected-labels --threshold-mm 0`: verifies staged CT sources and writes `detector_projected.json` for the exploratory F1 run. `src/ribmapx/preprocessing/fracture_data.py:audit_ct` can take explicit S1 manifest paths and limit the inventory to train/validation.
- `src/ribmapx/drr/fracture_inputs.py`, `fracture_projection.py`, `fracture_overlay.py`: verified S1 sources, exact per-instance projection and reviewer visualization.
- `src/ribmapx/drr/ribfrac_staging.py`: `eligible_records` and `stage_sources` select the locked CT roster, verify remote CTs and annotation assets, and yield temporary inputs for `generate_fracture_drr.py --fetch-ribfrac`.
- `tests/test_frac02_inputs.py`, `test_fracture_projection.py`, `test_fracture_drr_pipeline.py`, `test_fracture_overlay.py`: intake, geometry, review/export and overlay coverage.
- [FRAC-02 handoff](frac_task2_handoff.md): portable artifact contract, known pilot hashes and separate clinical review/release gates.

## FRAC-03 — Independent one-class fracture detector

| Path | Role |
| --- | --- |
| [Design](frac03_design.md), [handoff](frac_task3_handoff.md) | Evidence, decision, approval boundaries and UIT-HPC commands. |
| `configs/detection/frac03.yaml`, `approval.json` | Shared seed-42 detector recipe and separate, approved X-Raydar F0 manifest and separate DRR release approval. |
| `src/ribmapx/detection/release.py` | `approval`, `finalize_real`, `read_real_release`, `load_real`, `load_drr` and pinned release validation. |
| `src/ribmapx/detection/xraydar.py` | `build_plan`, `fetch_plan`, `validate_plan` and `stage_development` pin source labels, reader boxes, partitions and native PNG hashes. |
| `src/ribmapx/detection/data.py` | `Sample`, `FractureDataset`, `prepare`, `restore`, `EpochSampler`, `make_loader` and synthetic fixtures. |
| `src/ribmapx/detection/model.py` | `FractureDetector`, COCO digest check, multi-scale RPN and ignore handling before background sampling in both stages. |
| `src/ribmapx/evaluation/fracture.py` | `evaluate_detections` on original pixel boxes, AP, FROC, FP/image and size-stratified recall. |
| `src/ribmapx/detection/trainer.py`, `pipeline.py` | `train_epoch`, `validate`, `fit`, `load_state`, `run_pipeline` and best-only F1 transfer. |
| `requirements_frac03.txt`, `scripts/run_hpc_fracture.sh`, `scripts/train_fracture.py` | Detector dependencies and downloader SDKs, automatic HPC environment and submission, gated production and epoch resume. |
| `scripts/run_hpc_fracture.sh MODE=full-f1` | One exploratory F1 job. Reuses or creates the projected DRR release, pretrains on DRR and fine-tunes on the approved real F0 cohort. `MODE=prepare-drr` can publish projected labels by itself. |
| `scripts/finalize_fracture_release.py` | Publishes the locked X-Raydar metadata release after checking selected native PNGs. Training also creates this manifest on first use. |
| `scripts/audit_fracture_anchors.py`, `scripts/compare_fracture.py` | Synthetic anchor geometry and paired validation summaries. |
| `scripts/prepare_hf_fracture_release.py --f0 RUN --f1 RUN --out NEW_DIR` | Verifies paired completed runs and selected checkpoints. Exports and verifies weight-only model packages, with aggregate validation metrics and provenance. See [Hub packaging](huggingface.md#bộ-phát-hành-detector-frac-03). |
| `tests/test_fracture_{detector,metrics,release,training}.py` | Offline model, geometry, label intake, metrics, stage and comparison tests. |

## FRAC-04 — Anatomical association and integrated evaluation

| Path | Role |
| --- | --- |
| [Handoff contract](frac_task4_handoff.md), [Implementation handoff](pipeline_handoff.md) | Upstream inputs, locked `.pt` & HF `.safetensors` SHAs, API contracts, UIT-HPC `small` results (Jobs `482472` & `482608`), and blind DRR re-evaluation. |
| `configs/association/frac04.yaml`, `configs/association/xraydar_val_locked_v1.json` | Pinned model/dataset SHAs, matcher weights, abstention thresholds, evaluation FP budgets, and immutable validation-locked threshold snapshot. |
| `src/ribmapx/uncertainty/abstention.py` | Ordered fail-closed abstention checks (`undetermined`) and `summarize_abstentions`. |
| `src/ribmapx/association/matcher.py` | Overlap-preserving 20-channel geometric matcher (`prepare_rib_context`, `associate_with_context`, `associate_box`, `associate_detections`, `extract_rib_centerline`) and `evaluate_association_cohort`. |
| `src/ribmapx/pipeline/inference.py` | `resolve_repo_path`, `expected_weight_sha256`, SHA-verified `.pt`/`.safetensors` loaders, symlink-safe `read_radiograph`, shape-checked `restore_prob_mask_to_original`, and `RibMapXPipeline`. |
| `src/ribmapx/visualization/overlay.py` | Headless native-resolution PNG overlay renderer (`render_overlay`, `save_overlay`) with safe box clamping and X-Raydar GT labeling. |
| `scripts/evaluate_frac04.py` | CLI for blind `--mode drr` (`val/val` vs `val/train` 2x3 matrix), `--mode xraydar-val` (`O(N log N)` val-only threshold sweep), and fail-closed `--mode xraydar-test`. |
| `scripts/run_hpc_frac04.sh` | UIT-HPC Slurm script (`small`, `1g.18gb`, `envs/frac03` + `python_ready`, `/datastore` caches, `MODE=dev`/`test`/`final` workflows). |
| `tests/test_association.py` | **16** offline unit and integration tests covering geometry, L/R convention, R5–R6 overlap, blind non-target rejection, FRAC-03 ignore parity, `pred_boxes` denominator, edge cases, `.pt`/`.safetensors` loaders & SHA checks, pipeline, overlay, and `xraydar-test` negative guards. |

## APP — Local reading workstation

| File | Responsibility |
| --- | --- |
| [docs/viewer.md](viewer.md) | Vietnamese startup, controls, formats, model integration and export instructions. |
| [docs/viewer_handoff.md](viewer_handoff.md) | Release hashes, data boundaries, verification and next steps. |
| [docs/app_task2_handoff.md](app_task2_handoff.md) | APP-02 viewer API expectations, local checks and APP-01 integration boundary. |
| [docs/app_task1_handoff.md](app_task1_handoff.md) | APP-01 unified inference engine, HF pinned model registry, HTTP API spec, equivalence checks and minimal runtime dependencies. |
| `src/ribmapx/pipeline/registry.py` | Pinned Hugging Face/local model artifact resolver (`ModelArtifact`, `resolve_model_artifact`), fail-closed SHA-256 + release metadata verification, locked operating thresholds (`resolve_operating_threshold`), and `auto`/`cpu`/`cuda` device resolution. |
| `src/ribmapx/pipeline/inference.py` | Single canonical runtime/research inference engine (`RibMapXPipeline`, `from_registry`, `predict_segmentation_detailed`, `run_inference`, `predict_image`, CLI `python -m ribmapx.pipeline.inference`) sharing `vindr` preprocessing. |
| `src/ribmapx/app/static/layers.js`, `findings.js` | Per-film independent layer filters; FRAC-04 association and detector display, including abstention. |
| `tests/browser/check_associations.py` | Synthetic PNG/JPEG, FRAC-04 matcher, both API representations, empty channels, partial failures, overlap, review, draft and export in Chrome. |
| `scripts/viewer.py` | Unified localhost launcher (`--seg-model`, `--det-model`, `--score-mode`, `--release/--seg-checkpoint`, `--detector/--det-checkpoint`, `--no-seg`, `--no-det`, `--device`, `--det-device`, `--cache-dir`, `--offline`, `--fetch-sample`, `--port`). |
| `src/ribmapx/preprocessing/vindr.py` | Shared `dicom_pixels`, `prepare_grayscale` and `image_tensor`. The existing training API is unchanged. |
| `src/ribmapx/app/imaging.py`, `display.py` | `decode`, `Film`, `sample_bytes`, `png`, `preview`, `presentation`, `dicom_display` and `spacing` for bounded decoding, pinned example, modality and VOI tables and calibration metadata. |
| `src/ribmapx/app/pacs.py` | Optional `Archive.configured()`, `search(query)` and `retrieve(handle)` for a fixed read-only DICOMweb endpoint. No live server is needed for tests. |
| `src/ribmapx/app/inference.py` | Thin backend adapter (`Pipeline.from_registry`, `Pipeline.from_engine`, `Pipeline.local`, `Pipeline.analyze`, `load_release`, `restore_indices`) delegating directly to `RibMapXPipeline` (legacy ONNX & center-only association removed). |
| `src/ribmapx/app/server.py` | `create_app(pipeline, sample_path, *, archive=None)` serves local assets, enriched `/api/status`, `/api/sample`, `/api/analyze`, `/api/reference` and `/api/pacs/*`. |
| `requirements_runtime.txt` | Minimal runtime deployment dependency list (inference engine + Starlette/Uvicorn backend only; no training/DRR/eval/ONNX packages). |
| `tests/test_inference_engine.py` | Unit, integration (`TestClient`), FRAC-04-vs-HTTP equivalence (DICOM/PNG), CLI routing, and runtime import-isolation tests. |
| `src/ribmapx/app/static/` | `index.html`, `desk.css`, `mark.svg`, local Manrope files and OFL. `app.js` handles interactions, `film.js` renders and exports, `atlas.js` draws an illustrative rib selector, `motion.js` controls the sample tour. |
| `src/ribmapx/app/static/annotations.js`, `measurement.js` | `BoxHistory` keeps one history for geometry, lines, calibration and review decisions. `handleAt`, `adjustBox`, `distance`, `calibrated` and `paintLines` operate in original coordinates. |
| `src/ribmapx/app/static/windowing.js`, `tone.js`, `comparison.js` | VOI functions, per-film display controls and linked or independent viewports. |
| `src/ribmapx/app/static/library.js`, `reports.js`, `workbench.css` | Local and PACS selection, draft and per-region notes, JSON summary and print layout, desktop panel styling. |
| `tests/test_viewer.py`, `tests/browser/check_viewer.py`, `tests/browser/check_workbench.py` | Offline service and geometry cases, S0 or S1 Chrome check with CC0 (`--timeout` in ms), and a separate synthetic desktop check with temporary loopback PACS, detector stub, calibrated measurements and PDF rendering. |
| `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml` | `v1.0.0` packaging, console scripts (`ribmapx-viewer`, `ribmapx-infer`, `ribmapx-setup`), pinned `numpy<2` + `opencv-python-headless<4.12`, and 3-job CI (`quality`, `runtime-packaging`, `browser-e2e`). |

## APP-04 — System Testing, Deployment & Release (`v1.0.0`)

| File | Responsibility |
| --- | --- |
| `README.md` | Root repository overview, official Protocol v1.1 & FRAC-04 results, 1-command quickstart, benchmark snapshot & doc map. |
| `src/ribmapx/detection/__init__.py` | Explicit package marker for runtime wheel/bundle installs. |
| `src/ribmapx/app/cli.py` | `startup_models` resolves explicit options, verified bundle and Hub defaults for setup and viewer. Packaged viewer CLI (`--host`, `--port`, `--device`, `--seg-model`, `--det-model`, `--score-mode`, `--offline`). |
| `src/ribmapx/app/deploy.py`, `scripts/bootstrap_app.py` | Environment check (`inspect_environment`), fail-closed HF/local artifact verifier (`prepare_artifacts`), `--check-env`, `--prepare-only`, `--open-browser`. |
| `src/ribmapx/app/bundle.py`, `scripts/build_release_bundle.py` | `build_release_bundle`, `verify_bundle_cleanliness` and `deployment_manifest` stage and check exact payloads. Only the code-only build uses just the standard library. |
| `scripts/run_app.ps1`, `scripts/run_app.sh`, `scripts/runtime_env.py`, `runtime_versions.json` | `select_backend`, `provision`, isolated venv, optional offline wheelhouse, pinned Torch/TorchVision and NMS check before launch. |
| `app/server.py`, `app/inference.py`, `app/static/`, `pipeline/inference.py`, `pipeline/registry.py` under `src/ribmapx/` | HTTP failure and recovery, registry provenance, candidate evidence in `association_masks_native`, export controls and print status. |
| `scripts/benchmark_runtime.py` | Direct and ASGI latency, RSS and CUDA memory. Reject incomplete branch results, including warm-up and parity snapshots. |
| `scripts/audit_repo_privacy.py` | Tracked-file medical data, checkpoint, archive, secret & LF line-ending auditor. |
| `scripts/sync_hf_model_cards.py`, `docs/model_cards/*.md` | Canonical HF model cards + live `--audit`, `--validate-local`, and `--create-pr` sync tool. |
| `Dockerfile`, `.dockerignore` | Multi-stage non-root (`uid 10001`) minimal runtime container with `/api/health` healthcheck. |
| `tests/test_app04_system_resilience.py`, `tests/test_app04_deployment.py` | Corrupt/unsupported/oversized inputs, CUDA/OOM/HTTP 503 fault injection, PHI/security headers, bundle isolation & model-card validation tests. |
| `tests/browser/_browser.py`, `tests/browser/check_release_e2e.py` | Shared Chrome/Chromium launcher + offline invariance & `--live` real-model E2E checks. |
| `docs/APP04_SYSTEM_TEST_REPORT.md`, `docs/app04_release_checks.json` | Review fixes, requirement matrix and compact CPU/GPU measurements for PR #23. |
| `docs/APP04_BENCHMARK_REPORT.md`, `docs/app04_benchmark_summary.json` | Earlier isolated CPU vs RTX 5060 GPU benchmark report, 20-rib Dice parity & structured aggregate JSON summary. |
| `docs/DEPLOYMENT_GUIDE.md`, `docs/DEMO_RUNBOOK.md`, `docs/RELEASE_NOTES.md`, `docs/HF_GOVERNANCE_AND_MODEL_CARDS.md`, `docs/app_task4_handoff.md` | Deployment guide, instructor demo script, `v1.0.0` release notes, HF governance report & APP-04 handoff. |

## APP-03 — Scientific & End-to-End Validation

| File | Responsibility |
| --- | --- |
| `scripts/build_app03_validation_workbook.py` | Self-contained, fail-closed, atomic packager producing `outputs/app03_validation/` (`ribmapx_app03_validation.xlsx` 9 sheets, `01_segmentation/`, `02_error_buckets/`, `03_overlays/`, `04_reports_and_metadata/`, `README.md`, `manifest.json`, `SHA256SUMS.txt`). Uses `openpyxl` from the `[eval]` extra. |
| `tests/test_app03_validation_workbook.py` | Synthetic offline unit/integration tests covering 9-sheet generation, `REGRESSION`/`LOWEST_GAIN`/`UNCHANGED` classification, disjoint error buckets, CWD safety, atomic overwrite, SHA/parity/overlay/missing-file fail-closed guards, and provenance accuracy. |
| `docs/app03_validation_report.md`, `docs/app_task3_handoff.md` | Official APP-03 scientific validation report (metrics, failure analysis, domain shift, Protocol v1.1 §6.3 limits, APP-01/04 synthesis) and handoff doc. |

The local segmentation and detector exports, the public sample under
`data/viewer/` and any recordings under `outputs/viewer/` stay outside Git.
See [the registry](HANDOFF_INDEX.md) for observed local checksums.
