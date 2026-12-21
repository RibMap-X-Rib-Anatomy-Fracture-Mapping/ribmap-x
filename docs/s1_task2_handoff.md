# SEG-S1 Task 2 — PA-Calibrated DRR Simulation & 647-CT Production Dataset (AI Handoff Specification)

* **Task ID / Scope:** `SEG-S1 Task 2` — Perspective PA Cone-Beam Beer-Lambert DRR Camera Calibration, Synchronous 20-Channel Mask Renderer, Pilot 12-CT QC, Full 647-CT Production Rendering (`drr_pa_v1`), & S1 PyTorch Dataset Parity
* **Date:** `2026-11-29`
* **Author:** Team Member 1 (`feat/drr-simulation`, merged into `main`)
* **Protocol Version:** `docs/RibMap-X_experiment_protocol.md` **v1.1** (§2, §3.1–§3.5, §4)
* **Git Branches & Reference Commits:**
  * Full 647-CT NVIDIA H200 Production Run (`job 198225`): commit `9313bcd75bc9670b6f8e8942b457292e716fc68e` (telemetry saved in `docs/s1_drr_hpc_run_report.json`)
  * Team Distribution, Equivalent v1 Split Compatibility & GDrive Fetch Hardening: `main` >= `8378451` (`feat/drr-simulation` >= `8beaa0f`)
* **Status:** `DONE` (Ready for immediate handoff to **`SEG-S1 Task 3`** — DRR Pretraining & VinDr Fine-tuning)
* **Upstream Handoffs Read:** `docs/s1_task1_handoff.md`, `docs/ribseg_v2_data_guide.md`, `docs/filepath.md` (`S0 Task 2`), `docs/task1_handoff.md` (`S0 Task 1`)
* **Downstream Consumer(s):** Team Member 2 (`SEG-S1 Task 3`: Stage 1 DRR Pretraining + Stage 2 VinDr-RibCXR Fine-tuning), Evaluation (`S0-S1` Ablation), Future Multi-View Experiments (`SEG-S1-MULTIVIEW`, separate auxiliary run only)

---

## 1. TL;DR & Scope Boundaries

### Completed & Verified
1. **Perspective PA Cone-Beam Beer-Lambert DRR Renderer (`src/ribmapx/drr/renderer.py`):**
   * Supports both CPU (NumPy/PyTorch) and deterministic CUDA execution, verified mathematically to **`max_abs_diff = 7e-7`** (image) and **`mask_macro_dice = 1.0`, `masks_exact_cuda_vs_det = True`** (masks).
   * Empirically calibrated and locked (`configs/drr/pa_calibrated_v1.yaml`) across 6 maximally diverse real RibSeg v2 CTs (`RibFrac1`, `138`, `147`, `164`, `491`, `639`) — **ZERO contact with the 49 official VinDr-RibCXR holdout images**.
   * Synchronously ray-casts all **20 independent binary rib channels** (`R1..R10, L1..L10`) using `mask_hit_threshold_mm = 0.5` with **zero `argmax`/`softmax`**, preserving 100% of anatomical rib overlap.
2. **Exporter, Checksum Manifest & `SEG-S1` Dataset (`src/ribmapx/drr/dataset.py`):**
   * Exports lossless 16-bit MONOCHROME2 PNGs (`uint16`) + compressed `[20, 512, 512]` `uint8` `.npz` archives with per-file SHA-256 verification and strict anti-leakage checks.
   * Implements `DRRSegmentationDataset` + `collate_drr`, reusing `ribmapx.preprocessing.vindr.preprocess` verbatim so preprocessing and train-only augmentations have **100% parity** with `VinDrDataset` and `Trainer`.
3. **12-CT Pilot QC & Full 647-CT Production Dataset (`drr_pa_v1.tar.gz`):**
   * Pilot (`12/12 VALID`) + Full H200 Production (`job 198225`): rendered all **`647/647`** eligible RibSeg v2 CTs (`1.775 s/CT` avg), yielding **`646 VALID`** (`516 train`, `130 val`) and **`1 EXCLUDED`** (`RIBSEG-0439_pa_00` / `RibFrac439`, excluded by automated QA due to anomalous medial fragment).
   * Packed into **`drr_pa_v1.tar.gz` (`224.38 MiB` / `235,283,680 bytes`, SHA-256 `15efa73f...1e685`)** for effortless download on Local, Google Colab, or any HPC without downloading the 78 GB raw CTs.
4. **Locked `SEG-S1` Pretrain Config (`configs/segmentation/s1_pretrain.yaml`):**
   * Matches Protocol v1.1 §4 (`max_epochs: 60`, `lr: 3e-4`, `early_stopping.patience: 12`, `seed: 42`, `init_from_s0_checkpoint: false`, identical preprocessing/augmentations/loss/architecture to `s0.yaml`).

### Explicitly NOT Done Yet (Left for S1 Task 3 & Ablation)
* Stage 1 (`SEG-S1` DRR Pretraining training script/run) and Stage 2 (`SEG-S1` VinDr-RibCXR Fine-tuning config `configs/segmentation/s1_finetune.yaml` & run) have **NOT** been executed yet.
* Real VinDr-RibCXR fine-tuning & 49-image holdout evaluation / paired bootstrap ablation against `SEG-S0-42-001` have **NOT** been run (holdout remains completely untouched).

---

## 2. Locked Decisions & Protocol Invariants (Do Not Alter)

1. **PA Camera Geometry (`configs/drr/pa_calibrated_v1.yaml`, locked SHA-256 `b1c5a7bc029d69f156d9a4b1d0a2613e9d27f43d88b7a2d1d08356b2911452a6`):**
   * `projection_mode: perspective_pa` (Posterior -> Anterior rays), `centering_mode: ribcage_center` (CRITICAL: `volume_center` clips `R1/L1` on tall chest-abdomen scans such as `RibFrac138`), `sdd_mm: 1800.0`, `sod_mm: 1600.0`, `detector: 460.0 x 460.0 mm`, `output_size: [512, 512]` (`0.8984 mm/px`), `ray_step_mm: 1.0`, `mask_hit_threshold_mm: 0.5`, `hu_min: -1000.0`, `hu_max: 2000.0`, `mu_water_per_mm: 0.02`.
2. **Independent S0 Initialization (`SEG-S1` Ablation Independence):**
   * Stage 1 (`SEG-S1-PRETRAIN`) starts strictly from **ImageNet EfficientNet-B0 encoder weights** (`init_from_s0_checkpoint: false`, enforced by `build_model(cfg)` in `src/ribmapx/segmentation/model.py`). **NEVER load any `SEG-S0` checkpoint into `SEG-S1`.**
3. **20-Channel Overlap Preservation & Channel Ordering:**
   * Fixed channel order `("R1", ..., "R10", "L1", ..., "L10")`. Mean overlap preserved in `drr_pa_v1` is **`14,262.2 px/image` (`27.15%` of rib union)**. Never convert to argmax/softmax.
4. **Stage 1 -> Stage 2 Transfer Trap (CRITICAL FOR `Trainer`):**
   * **Do NOT call `Trainer.load_checkpoint(drr_best_pt)` when starting Stage 2 VinDr fine-tuning!** `Trainer.load_checkpoint()` asserts identical config, seed, dataset/split hashes, and restores Stage 1 optimizer/scheduler/epoch counters.
   * Instead, load **only** `model.load_state_dict(torch.load(drr_best_pt, map_location="cpu", weights_only=False)["model"])` into a freshly constructed `build_model(..., pretrained=False)` (after validating `ckpt["config"]["experiment"]["id"] == "SEG-S1-PRETRAIN"`), then create a **new** `Trainer(model, s1_finetune_cfg, seed=42, ...)` with reset AdamW (`lr=1e-4`), fresh `ReduceLROnPlateau`, `max_epochs=100`, `patience=20`.
5. **Equivalent Locked v1 CT Split SHA-256 Compatibility:**
   * Git-tracked `configs/splits/ribseg_ct_v1.json` has file SHA-256 `96c4b038...`, whereas the HPC-generated split inside `drr_pa_v1` has `ct_split_sha256 = c6d48e84...` (`vindr_cross_audit.checked=True, overlaps=0`). Both share identical `core_partitions_sha256 = a92c5232...` (`517 train / 130 val / 13 excluded`). `validate_drr_manifest()` accepts both via `_LOCKED_V1_EQUIVALENT_SPLIT_SHAS` (`commit 8378451`).

---

## 3. Repository Files & Public API Contracts

| File | Action | Purpose & Key Symbols |
|---|---|---|
| `src/ribmapx/drr/renderer.py` | Created | `DRRCameraConfig`, `DRRQAConfig`, `DRRRenderResult`, `render_pa_drr()`, `evaluate_drr_qa()`, `save_drr_qa_overlay()`, `compute_overlap_statistics()`, `load_drr_camera_config()` |
| `src/ribmapx/drr/dataset.py` | Created | `export_drr_sample()`, `write_drr_manifest()`, `validate_drr_manifest()`, `merge_drr_manifests()`, `load_resumable_drr_records()`, `DRRSegmentationDataset`, `collate_drr` (`= collate_vindr`) |
| `src/ribmapx/drr/__init__.py` | Updated | Exports all Task 1 + Task 2 DRR classes & helpers |
| `configs/drr/pa_calibrated_v1.yaml` | Created | Locked calibrated PA camera & 2D QA thresholds |
| `configs/segmentation/s1_pretrain.yaml` | Created | Locked Protocol v1.1 §4 config for `SEG-S1-PRETRAIN` |
| `configs/splits/ribseg_ct_v1.json` | Created | Git-tracked frozen 80/20 RibSeg v2 split (`seed=42`) |
| `scripts/render_drr_dataset.py` | Created | CLI for `--calibrate`, `--remote`, local `.zip`, sharding (`--shard-index`/`--num-shards`), `--merge-only`, `--verify-manifest --verify-checksums`, auto-fallback to `configs/splits/ribseg_ct_v1.json` |
| `scripts/stage_hpc_dataset_tmp.sh` | Created | Ephemeral staging/cleanup utility supporting local paths, `https://`, `gdrive:<FILE_ID>`, `rclone:`, `--mode drr-archive` / `ribseg-tmp` / `vindr` / `check-net` / `cleanup` |
| `scripts/run_hpc_drr.sh` | Created | 1-command Slurm runner on UIT-HPC (`DATA_MODE=stream_tmp` default) |
| `docs/s1_drr_hpc_run_report.json` | Created | Structured telemetry & SHA-256 report from full H200 `job 198225` |
| `tests/test_drr_renderer.py` | Created | Offline unit & parity tests for camera math, `LPS->PA` projection, 20-ch overlap, 2D QA gates, exporter/checksums, `DRRSegmentationDataset` + `Trainer` smoke fit |

### `DRRSegmentationDataset` Tensor & Trainer Contract (`100% Parity with VinDrDataset`)

```python
import yaml
from torch.utils.data import DataLoader
from ribmapx.drr.dataset import DRRSegmentationDataset, collate_drr
from ribmapx.evaluation.metrics import ValidationDiceAccumulator
from ribmapx.preprocessing.vindr import seed_worker
from ribmapx.segmentation.model import build_model
from ribmapx.segmentation.trainer import Trainer, seed_everything
import torch

with open("configs/segmentation/s1_pretrain.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

seed_everything(42)

train_ds = DRRSegmentationDataset(
    dataset_root="data/processed/drr_pa_v1",
    manifest="data/processed/drr_pa_v1/drr_manifest.json",
    config=cfg,
    split="train",
    # Optional if verifying against Git-tracked split:
    # split_manifest=json.loads(Path("configs/splits/ribseg_ct_v1.json").read_text(encoding="utf-8")),
)
val_ds = DRRSegmentationDataset(
    dataset_root="data/processed/drr_pa_v1",
    manifest="data/processed/drr_pa_v1/drr_manifest.json",
    config=cfg,
    split="val",
)
# Each batch via collate_drr:
#   batch["image"]:          float32 Tensor [B, 3, 512, 512] (P1/P99 clipped, [0,1], 3-ch, ImageNet norm)
#   batch["masks"]:          float32 Tensor [B, 20, 512, 512] (independent 0/1 channels; overlap preserved)
#   batch["valid_channels"]: bool Tensor    [B, 20]
#   batch["split"]:          list[str]      ("train" or "val"; "test" disallowed)
#   batch["metadata"]:       list[dict]     (sample_id, ct_id, shape, padding, split_sha256, drr_manifest_sha256, ...)

train_loader = DataLoader(
    train_ds,
    batch_size=cfg["training"]["micro_batch_size"],  # 1
    shuffle=True,
    num_workers=0,  # Required by Trainer exact epoch-boundary resume
    generator=torch.Generator().manual_seed(42),
    collate_fn=collate_drr,
    worker_init_fn=seed_worker,
)
val_loader = DataLoader(
    val_ds,
    batch_size=cfg["training"]["micro_batch_size"],
    shuffle=False,
    num_workers=0,
    generator=torch.Generator().manual_seed(42),
    collate_fn=collate_drr,
)
model = build_model(cfg, pretrained=True)  # ImageNet EfficientNet-B0 (never S0)
trainer = Trainer(
    model=model,
    config=cfg,
    seed=42,
    device="cuda" if torch.cuda.is_available() else "cpu",
    run_dir="experiments/runs/SEG-S1-PRETRAIN-42-001",
    metric_factory=ValidationDiceAccumulator,
    metadata={
        "ct_split_sha256": train_ds.ct_split_sha256,
        "drr_manifest_sha256": train_ds.manifest_sha256,
    },
)
```

---

## 4. Off-Git External Artifacts, Checksums & Data Provenance

| Artifact | Location | Size | Exact SHA-256 | Notes |
|---|---|---|---|---|
| **Full PA DRR Dataset (`drr_pa_v1.tar.gz`)** | Team Google Drive (`<PENDING_UPDATE_FILE_ID>`) & HPC `/datastore/khanhnd/vixray/data/drr_pa_v1.tar.gz` | `224.38 MiB` (`235,283,680 B`) | `15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685` | Extracts to `drr_pa_v1/`: `647` PNG+NPZ pairs + `drr_manifest.json` (`646 VALID = 516 train + 130 val`, `1 EXCLUDED`) |
| **Unpacked DRR Manifest (`drr_manifest.json`)** | Inside `drr_pa_v1.tar.gz` | 5,811,930 B | Canonical JSON `1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b` | Matches the [render report](s1_drr_hpc_run_report.json) and [FRAC-02 audit](frac_task2_handoff.md). |
| **Frozen CT Split (`configs/splits/ribseg_ct_v1.json`)** | Tracked on Git `main` | ~60 KB | `core_partitions_sha256 = a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b` | `517 train`, `130 val`, `13 excluded` (`seed=42`) |
| **S1 Task 1+Pilot Verification Zip (`ribseg_task1_handoff_bundle.zip`)** | Team Google Drive (`<PENDING_UPDATE_FILE_ID>`) | `29.96 MiB` (`31,420,573 B`) | — | Contains `ribseg_ct_manifest.json`, `drr_pa_pilot_v1/`, `ribseg_qa/`, `drr_qa/` |

* **Excluded Case in `drr_pa_v1`:** `RIBSEG-0439_pa_00` (`RibFrac439`, train split) -> `qa_status="excluded"`, reason `dropped_3d_ribs_in_projection` (anomalous medial fragment labeled `R4` near `R2` fails 2D component check). Automatically skipped by `DRRSegmentationDataset`.

### 1-Command Staging Snippets (Choose Your Environment)

**Local Linux / WSL / Git Bash (download from Google Drive + extract + verify all 647 SHA-256 pairs):**
```bash
bash scripts/stage_hpc_dataset_tmp.sh \
    --mode drr-archive \
    --source gdrive:<FILE_ID> \
    --split-manifest configs/splits/ribseg_ct_v1.json \
    --verify-checksums \
    --allow-persistent \
    --dest data/processed
```

**Google Colab (mount Drive & unpack to fast local SSD `/tmp/ribmapx_colab` in ~3 seconds):**
```python
from google.colab import drive
drive.mount("/content/drive")
!git clone https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x.git /content/ribmap-x
%cd /content/ribmap-x
!pip install -q -e .
!bash scripts/stage_hpc_dataset_tmp.sh \
    --mode drr-archive \
    --source "/content/drive/MyDrive/<TEAM_DRIVE_FOLDER>/drr_pa_v1.tar.gz" \
    --split-manifest configs/splits/ribseg_ct_v1.json \
    --verify-checksums \
    --dest /tmp/ribmapx_colab
```

---

## 5. Verification Evidence & Known Limitations

* **Automated Offline Tests (`pytest -q tests`):** **`120 passed in 67.05s`** across `test_data.py`, `test_metrics.py`, `test_training.py`, `test_model.py`, `test_ribseg_data.py`, and `test_drr_renderer.py`.
* **Lint & Format:** `ruff check src scripts tests` and `ruff format --check src scripts tests` pass cleanly.
* **Full 647-CT Production Run (`docs/s1_drr_hpc_run_report.json`):**
  * Slurm `job 198225` on `h200node01` (`NVIDIA H200 MIG 1g.18gb`, `torch 2.5.1+cu121`, `Python 3.12.16`): `status="SUCCEEDED"`, `exit_code=0`.
  * CUDA vs CPU deterministic parity: `max_abs_diff_cuda_vs_cpu=7e-7`, `max_abs_diff_cuda_vs_det=0.0`, `mask_macro_dice=1.0`, `masks_exact_cuda_vs_det=True`.
  * Throughput & Quality: `647/647` rendered (`mean 1.775s/CT`), `646 VALID` (`516 train`, `130 val`), `1 EXCLUDED` (`RibFrac439`), `skipped_ct_qa_count=0`, `file_checksums_verified=True`.
* **Known Limitations / Not Verified Here:**
  * Full 60-epoch DRR pretraining convergence and subsequent 100-epoch VinDr fine-tuning have not been executed yet.
  * `scripts/evaluate_s0.py` checkpoint-inference wiring should be audited/verified before running final holdout comparisons (`S0` vs `S1`).

---

## 6. Action Checklist for Downstream Member (`SEG-S1 Task 3`)

- [ ] `git pull origin main` and read `docs/HANDOFF_INDEX.md`, `docs/filepath.md`, `docs/task1_handoff.md`, `docs/s1_task1_handoff.md`, and this `docs/s1_task2_handoff.md`.
- [ ] Download `drr_pa_v1.tar.gz` from shared Google Drive (`sha256` must match `15efa73f...1e685`) and verify with `stage_hpc_dataset_tmp.sh --verify-checksums`.
- [ ] Create/run Stage 1 DRR Pretraining (`configs/segmentation/s1_pretrain.yaml`, `seed=42`, `max_epochs=60`, `lr=3e-4`, `patience=12`, ImageNet init only) using `DRRSegmentationDataset` + `collate_drr` + `Trainer` + `ValidationDiceAccumulator`. Save Stage 1 `best.pt` + run metadata + SHA-256 off-Git.
- [ ] Create `configs/segmentation/s1_finetune.yaml` matching `configs/segmentation/s0.yaml` 100% on real VinDr split/architecture/preprocessing/hyperparameters (`lr=1e-4`, `max_epochs=100`, `patience=20`, `seed=42`), setting `experiment.id: SEG-S1`, `model.drr_pretraining: true`, `model.init_from_s0_checkpoint: false`.
- [ ] Load ONLY `model.load_state_dict(drr_best_ckpt["model"])` (do NOT call `Trainer.load_checkpoint()` across Stage 1 -> Stage 2 and NEVER initialize from `SEG-S0`), then run Stage 2 fine-tuning on VinDr (`156 train / 40 val`). Keep **49 holdout images** locked until Stage 2 finishes and `best.pt` is frozen.
- [ ] Upon finishing Stage 1+2 (and before final holdout evaluation or merging to `main`), author `docs/s1_task3_handoff.md` from `docs/HANDOFF_TEMPLATE.md`, update `docs/HANDOFF_INDEX.md` and `docs/filepath.md`, and run `ruff` + `pytest`.
