# RibMap-X — Multi-Agent Context & Task Handoff Index

> **Mandatory Entrypoint for All Contributors & AI Agents (Antigravity, Claude Code, Codex, Cursor, Copilot, Gemini CLI, Orca):**
>
> 1. **AT SESSION START (Before coding or planning):** Read `AGENTS.md`, `docs/RibMap-X_experiment_protocol.md` (v1.1), this `docs/HANDOFF_INDEX.md`, `docs/filepath.md`, and **all upstream `docs/*handoff*.md` files** listed below for your track (also scan `docs/` for any newer `*_handoff*.md` files). **Do NOT guess file paths, tensor contracts, label orders, split hashes, or external data links.**
> 2. **AT TASK COMPLETION (Before pushing/merging to `main`):** Create `docs/<track>_task<N>_handoff.md` (or `docs/<scope>_handoff.md`) following `docs/HANDOFF_TEMPLATE.md`, update this `docs/HANDOFF_INDEX.md` and `docs/filepath.md`, and verify CI rules (`LF` line endings, `ruff`, `pytest`, zero committed images/weights/archives).

---

## 1. Track & Task Handoff Registry

| Track / Task ID | Description | Status | Handoff & Context Docs (Read These!) | Upstream Dependencies | Downstream Next Task |
|---|---|---|---|---|---|
| FRAC-01 | CT and fracture-label inventory | CT inventory verified at header and mask level | [FRAC-01](frac_task1_handoff.md) | RibFrac, RibSeg v2, S1 DRRs | FRAC-02/04 |
| FRAC-02 (PR #18) | Per-instance CT → existing PA detector projection, reader QA and portable export | Projected dataset used by job 479260. Independently reviewed release pending. | [FRAC-02](frac_task2_handoff.md) | FRAC-01 CT volumes and labels, frozen S1 PA | FRAC-04 may use geometric references for development. |
| **FRAC-03** | Single-class Faster R-CNN ResNet-50 FPN v2 on X-Raydar, F0/F1 and Slurm | **F0 and F1-PROJECTED training complete**, jobs 477771 and 479260. Validation verified. | [Results and commands](frac_task3_handoff.md), [design](frac03_design.md), [approval](../configs/detection/approval.json) | Pinned X-Raydar and S1 PA DRR | Two local model release candidates for FRAC-04. Reserved test pending. |
| **FRAC-04** | Anatomical association (`matcher.py`, `abstention.py`), dual-model pipeline (`inference.py`), overlays, CLI & HPC `small` runner | `IMPLEMENTED (Offline verified; HPC dev/test runs pending)` | [pipeline_handoff.md](pipeline_handoff.md), [frac_task4_handoff.md](frac_task4_handoff.md) | FRAC-03 detector, S0/S1 rib maps, common native image geometry | Run `sbatch scripts/run_hpc_frac04.sh` (`MODE=dev`), lock val thresholds, then 1-shot `MODE=test`. |
| **S0-Task1** | VinDr-RibCXR DICOM/PNG + polygon loader, frozen 156/40/49 split (`seed=42`) | `DONE` | [task1_handoff.md](task1_handoff.md) | Protocol v1.1, `s0.yaml` | `S0-Task2`, `S0-Task3`, `S0-Task4`, `S1-Task3` |
| **S0-Task2** | `SEG-S0` U-Net++/EfficientNet-B0 (`build_model`, `Trainer`, Masked BCE+SoftDice) | `DONE` | [filepath.md](filepath.md#L39-L145) | `S0-Task1`, `s0.yaml` | `S0-Task4`, `S1-Task3` |
| **S0-Task3 / Eval** | 20-channel spatial & clinical metrics (`ValidationDiceAccumulator`, `evaluate_dataset`, HD95/ASSD) | `IMPLEMENTED` | [metrics.py](../src/ribmapx/evaluation/metrics.py), [evaluate_s0.py](../scripts/evaluate_s0.py) | `S0-Task1`, `S0-Task2` | `S0-S1-Ablation` *(verify inference wiring before holdout test)* |
| **S0-Task4 (Run `SEG-S0-42-001`)** | `scripts/train_s0.py` + `SEG-S0` real-only baseline (`seed=42`) | `DONE (Run Archived)` | [train_s0.py](../scripts/train_s0.py), [RibMap-X_experiment_protocol.md](RibMap-X_experiment_protocol.md#L16) | `S0-Task1..3` | Author `docs/s0_task4_handoff.md` when sharing `SEG-S0-42-001` Drive/HF weights for final ablation |
| **S1-Task1** | RibSeg v2 + RibFrac 660-CT audit, `LPS` alignment, `24->20` mapping, frozen 517/130/13 split (`seed=42`) | `DONE` | [s1_task1_handoff.md](s1_task1_handoff.md), [ribseg_v2_data_guide.md](ribseg_v2_data_guide.md) | Protocol v1.1 | `S1-Task2` |
| **S1-Task2** | PA cone-beam DRR calibration (`pa_calibrated_v1.yaml`), H200 647-CT render (`646 VALID`, `1 EXCLUDED`), `DRRSegmentationDataset` | `DONE` | [s1_task2_handoff.md](s1_task2_handoff.md), [s1_drr_hpc_run_report.json](s1_drr_hpc_run_report.json) | `S1-Task1`, `S0-Task1/2` | **`S1-Task3`** (`SEG-S1` Pretrain + Fine-tune) |
| **S1-Task3** | `SEG-S1` two-stage pipeline: DRR 60 ep / `lr=3e-4` -> S0-parity VinDr 100 ep / `lr=1e-4`, seed 42; exact stage resume + UIT-HPC Slurm runner | `DONE` | [s1_task3_handoff.md](s1_task3_handoff.md), [train_s1.py](../scripts/train_s1.py), [run_hpc_s1.sh](../scripts/run_hpc_s1.sh), [s1.yaml](../configs/segmentation/s1.yaml) | `S1-Task2`, `S0-Task1/2/3` | `S0-S1-Ablation` |
| **S0-S1-Ablation** | Paired bootstrap (`2000` resamples, 95% CI, $\Delta\text{Dice}$) on **49 VinDr official holdout** (ONE final test only) | `DONE` | [eval_ablation_handoff.md](eval_ablation_handoff.md), [RibMap-X_experiment_protocol.md](RibMap-X_experiment_protocol.md) | `S0-Task4`, `S1-Task3`, `S0-Task3` | `FRAC / ASSOC / APP` |
| **FRAC / ASSOC / APP** | Fracture detection, rib-fracture geometric association, uncertainty & demo pipeline | `PENDING` | [RIBMAP_X_ROADMAP.md](RIBMAP_X_ROADMAP.md) | Segmentation + X-Raydar detector | Must author `docs/frac_*_handoff.md` / `docs/pipeline_handoff.md` |

---

## 2. Git-Tracked Splits & Off-Git Shared Team Artifacts

Because `.gitignore` and CI (`.github/workflows/ci.yml`) block binaries, medical images, and checkpoints from GitHub, large artifacts are distributed off-Git and **always verified by SHA-256**:

| Artifact | Availability / Storage Location | Size | Canonical SHA-256 / Hash | Purpose |
|---|---|---|---|---|
| FRAC-03 initialization | [TorchVision COCO_V1](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth) under `$TORCH_HOME/hub/checkpoints/` | 175,221,657 B | `dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf` | Identical external starting weights for F0 and DRR pretraining. |
| FRAC-03 synthetic verification | Local `experiments/runs/SMOKE-DET-F{0,1}-42-006/` | 3 synthetic stages | [Per-stage SHA-256](frac_task3_handoff.md) | Full-size CPU smoke only. Historical synthetic checkpoints. |
| FRAC-03 UIT-HPC smoke job 470566 | Downloaded stdout/stderr under local `logs/` | 2 synthetic stages | [Log SHA-256 and CUDA telemetry](frac_task3_handoff.md#xác-minh-smoke-2048-trên-uit-hpc) | 2048 px F1 smoke completed on H200 MIG 2g.35gb. |
| FRAC-02 historical train pilot (off Git) | `outputs/frac02-pilot-train-02/`; no approved shared URI | 4 CTs, 29 candidate lesions | `manifest.json` **file**: `50aac8d5f32f88b5e98b45fc34b6e85169c6b0891f766304a874ceaee5f41258` | [Pilot vs release, sources and verification](frac_task2_handoff.md); not detector training labels |
| FRAC-02 v2 replay (off Git) | `outputs/frac02-pilot-train-03/`; no approved shared URI | Same 4 train CTs, 29 candidates, 0 released boxes | `manifest.json` **file**: `7f841188cf820713bf3d6dced8c3bc86c1a768531114511830c54926a500d92f` | [Reader QA](frac_task2_handoff.md); do not pool with the historical pilot |
| FRAC-02 round 2 replay (off Git) | `outputs/frac02-pilot-train-04/`; no approved shared URI | Same 4 train CTs, 29 unchanged candidates, 0 released boxes | `manifest.json` **file**: `e1ae0d772af853d11372b8d5909e74b2ac9c062eeb51d37798e9bd8791a12fae` | [Reader QA](frac_task2_handoff.md); new review keys, not a dataset release |
| FRAC-02 projected labels | HPC `/datastore/khanhnd/vixray/data/fracture/releases/drr_projected/detector_projected.json` | 488 images, 4,415 boxes | `6ce6d042d36deaca06f69baf565ca5a7a13a60944380b485dd294e5bf31f8eb3` from job 479260 provenance | [HPC release evidence](frac_task2_handoff.md#9-bản-chiếu-dùng-cho-f1-trên-uit-hpc). Full JSON and QA file remain on HPC. |
| FRAC-02 automatic source staging | [Pinned CT mirror, official RibFrac label archives and RibSeg v2](frac_task2_handoff.md#8-tải-nguồn-và-tạo-nhãn-tự-động-trên-uit-hpc) | 489 S1-linked train/validation CTs | All CT LFS hashes and anatomy member hashes matched to the S1 manifest | Node scratch only. Release labels stay in the fracture data directory. |
| FRAC-01 CT geometry inventory | `outputs/frac01_v1/ct_geometry.json` | 500 CT headers | `7682f328185c5283f149c99d4cae48e3c5161d9c34692efdef9ed3c08df04fd9` | [FRAC-01 CT handoff](frac_task1_handoff.md) |
| X-Raydar real detector cohort | [Hugging Face pinned dataset](https://huggingface.co/datasets/dnamodel/xraydar-multimodal/tree/ef4ba6ff8cbaca02d835b51a10380e31ba3250fa), HPC `data/fracture/releases/xraydar_v1.json` | 598 train, 149 val, 188 reserved test, 44 excluded | Manifest `7233fa34abf6ae384c9ef2759fb5874318432f8da87e8101207e3bf3665a0635` | [Data and HPC commands](frac_task3_handoff.md) |
| FRAC-03 F0 release candidate | Local `output/hf_realese_frac/rib-frac-det-f0/model.safetensors` | 173,368,980 B | `2986375d9424b4d662a2eed8dc66e3c32bdbb6c9b92c7dee1b3627d1d40328ca` | [Hub package and source checkpoints](huggingface.md#bộ-phát-hành-detector-frac-03). Hub revision pending. |
| FRAC-03 F1-PROJECTED release candidate | Local `output/hf_realese_frac/rib-frac-det-f1-projected/model.safetensors` | 173,368,980 B | `ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52` | X-Raydar fine-tune. [Hub package and source checkpoints](huggingface.md#bộ-phát-hành-detector-frac-03). Hub revision pending. |
| RibFrac and RibSeg geometry | [Staging and hashes](frac_task1_handoff.md) *(reproducible via `scripts/frac01/fetch_ct_headers.py` + `verify_ct_headers.py`)* | 500 CT headers (`500 → 490 → 489` PA-valid) | `7682f328185c5283f149c99d4cae48e3c5161d9c34692efdef9ed3c08df04fd9` (`ct_geometry.json`) | Pre-projection geometry & S1 split linkage |
| **Frozen CT 80/20 Split (`517 train / 130 val / 13 excluded`)** | **Tracked on `main`:** [configs/splits/ribseg_ct_v1.json](../configs/splits/ribseg_ct_v1.json) *(copy to `data/splits/ribseg_ct_v1.json`)* | ~60 KB | `core_partitions_sha256 = a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b` *(Git file SHA: `96c4b038...`; HPC audit SHA: `c6d48e84...` — both equivalent)* | Required for `DRRSegmentationDataset` & split checks |
| **Full 647-CT PA DRR Archive (`drr_pa_v1.tar.gz`)** | Team Google Drive: `gdrive:1LTO4ELAECco3quqZMWm8-qeJ-uCM2B9m` ([view](https://drive.google.com/file/d/1LTO4ELAECco3quqZMWm8-qeJ-uCM2B9m/view)) *(HPC archive: `/datastore/khanhnd/vixray/data/drr_pa_v1.tar.gz`)* | `224.38 MiB` (`235,283,680 B`) | Archive: `15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685` *(embedded `drr_manifest.json` canonical JSON SHA: `1e75441f...`, raw-file SHA: `a9edd6fc...`)* | **Mandatory input for `S1-Task3` DRR Pretraining (`646 VALID`: `516 train`, `130 val`, `1 excluded`)** |
| **S1 Task 1 + Pilot Verification Bundle (`ribseg_task1_handoff_bundle.zip`)** | Team Google Drive: `<PENDING_UPDATE_FILE_ID>` | `29.96 MiB` (`31,420,573 B`) | *(Local bundle; contains `ribseg_ct_manifest.json`, `drr_pa_pilot_v1/`, `ribseg_qa/`, `drr_qa/`)* | Optional audit, 12-CT pilot debugging & visual QA inspection |
| **VinDr-RibCXR Real CXR Dataset (`Data.zip`, `Annotations.zip`)** | Team local/Colab/Drive/HPC storage *(see [HPC_VINDR_DEPLOYMENT_GUIDE.md](HPC_VINDR_DEPLOYMENT_GUIDE.md))* | ~2.5 GB | Frozen split manifest `e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6` (`156 train / 40 val / 49 holdout`) | Used in `SEG-S0`, `SEG-S1` Stage 2 fine-tune, and ONE final holdout evaluation |
| **`SEG-S0-42-001` Checkpoint (`best.pt`)** | `experiments/runs/SEG-S0-42-001/best.pt` *(off-Git; Drive/HF URI pending)* | ~TBD | `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6` | Baseline comparison only (**NEVER initialize `SEG-S1` from this!**) |
| **`SEG-S1-42-001` Stage B Checkpoint (`best.pt`)** | `experiments/runs/SEG-S1-42-001/stage_b/best.pt` *(off-Git; Drive/HF URI pending)* | ~TBD | `14c1bbe553091b0199f046e359e28425a0b84e3d9eedcb88c901bb9f396a6af8` | Final `SEG-S1` holdout evaluation (`S0-S1-Ablation`) |

> **Tip:** Once a file (such as `drr_pa_v1.tar.gz` or `SEG-S1` checkpoints) is uploaded to the shared Google Drive or Private Hugging Face Hub, replace `<PENDING_UPDATE_FILE_ID>` in this table and inside the corresponding `docs/*_handoff.md` and push to `main` so every teammate's AI agent knows the exact `gdrive:<FILE_ID>` automatically.

---

## 3. Handoff Authoring Checklist (When You Finish a Task)

1. Copy [docs/HANDOFF_TEMPLATE.md](HANDOFF_TEMPLATE.md) to `docs/<track>_task<N>_handoff.md`.
2. Fill **every** section honestly: scope boundaries, locked invariants, API/tensor contracts, exact external URIs + SHA-256s + staging commands, tested `pytest`/`ruff` outputs, and downstream action checklist.
3. Add or update the row in Section 1 (and Section 2 if any external asset/checkpoint changed) of this `docs/HANDOFF_INDEX.md`.
4. Update [docs/filepath.md](filepath.md) with any newly added modules, configs, scripts, tests, or docs.
5. Verify LF line endings (`0` `\r` bytes on `.sh/.py/.yaml/.json/.md`), run `ruff check`, `ruff format --check`, and `pytest -q tests`, then commit and push/merge to `main`.
