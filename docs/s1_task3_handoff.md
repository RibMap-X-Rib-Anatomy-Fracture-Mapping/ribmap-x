# SEG-S1 Task 3 — DRR Pretraining & VinDr Fine-tuning (AI & Contributor Handoff)

- **Task / owner:** S1 Task 3, Thành Nguyên.
- **Date:** 2026-11-30 (UTC).
- **Protocol:** `docs/RibMap-X_experiment_protocol.md` v1.1, seed 42.
- **Source baseline:** `983acc44024b4c6f53a594619d36ab30a9d782dc`; implementation is uncommitted. Contributor owns commit/push.
- **Status:** `IMPLEMENTED — CPU SYNTHETIC VERIFIED`; no production S1 training checkpoint or final holdout result produced.
- **Upstream read:** `task1_handoff.md`, S0 Task 2 in `filepath.md`, `s1_task1_handoff.md`, `s1_task2_handoff.md`, `s1_drr_hpc_run_report.json`, `HANDOFF_INDEX.md`.
- **Downstream:** production S1 run, then S0/S1 paired holdout ablation.

## 1. TL;DR & Scope Boundaries

`run_pipeline` orchestrates ImageNet → PA DRR pretraining → real VinDr fine-tuning using the existing model, Trainer, preprocessing and `ValidationDiceAccumulator`. Stage B loads **every model parameter/buffer** from completed Stage A's validation-best checkpoint, then creates a fresh optimizer/scheduler/scaler and epoch history. Stage-local full-state resume never transfers optimizer state across stages.

Completed: linked locked configs; production dataset wiring and content provenance; per-epoch artifacts; explicit pause/resume; offline native-model smoke; behavioral integration tests. Also fixed the shared directory loader's `Data`/`data` alias deduplication by file identity, required on case-insensitive macOS/Windows filesystems. Distinct files remain ambiguous; ZIP member matching is unchanged.

Not claimed: production DRR/VinDr training, ImageNet download in the new pipeline, CUDA AMP/VRAM behavior, 60/100-epoch experiments, HF upload, or final 49-image holdout evaluation. Synthetic Dice values are not research results.

## 2. Locked Decisions & Protocol Invariants

- U-Net++ / EfficientNet-B0, 20 independent logits ordered `R1..R10,L1..L10`; sigmoid threshold 0.5 in validation; no argmax/softmax.
- Production Stage A: ImageNet initialization, all layers trainable, DRR `516 train / 130 val`, maximum 60 epochs, AdamW LR `3e-4`, early-stop patience 12.
- Production Stage B: completed A `best.pt` only, all layers trainable, frozen real `156 train / 40 val`, maximum 100 epochs, AdamW LR `1e-4`, patience 20. Data/preprocessing/training/evaluation must match S0 exactly.
- Both: seed 42, microbatch 1, accumulation 16, masked BCE + SoftDice, weight decay `1e-4`, ReduceLROnPlateau and CUDA AMP as already locked. No SEG-S0 initialization.
- No split regeneration. CT partitions are checked through `DRRSegmentationDataset`; real split must be the existing canonical S0 manifest. Holdout annotations are read for integrity, never holdout pixel decoding/training/selection. ZIP provenance hashes compressed source bytes, not decoded holdout pixels.
- Smoke overrides exist only in resolved synthetic configs: 64×64, 2 epochs/stage, accumulation 2, random offline initialization in A. Synthetic artifacts cannot resume as production.
- Exact epoch-boundary resume uses `num_workers=0`, the same absolute run directory, linked config hashes and data/source identity. Moving runs or changing data paths is deliberately rejected; same software/hardware is required for reproducibility.
- Full-state checkpoints use trusted local pickle files (`weights_only=False`). SHA-256 detects inconsistency, not authenticity of attacker-controlled bundles.

## 3. Repository Files & Public API Contracts

| File | Change / responsibility |
|---|---|
| `configs/segmentation/s1.yaml` | Links S0 reference, pretrain config and fine-tune config. |
| `configs/segmentation/s1_finetune.yaml` | S0-parity Stage B config; S1 experiment/DRR initialization/tracking origin. |
| `src/ribmapx/segmentation/s1.py` | `load_stage_configs`, `run_pipeline`, production data/provenance and stage lifecycle. |
| `scripts/train_s1.py` | CLI for all/pretrain/finetune, explicit resume, synthetic smoke and absolute exclusive pause boundary. |
| `tests/test_s1_pipeline.py` | 34 cases: best-vs-last/full-model transfer, fresh AdamW, exact resume, interruption recovery, overwrite/config/data/source rejection. |
| `src/ribmapx/preprocessing/vindr.py` | Deduplicate directory aliases using device/inode rather than differently cased resolved path strings. |
| `docs/HANDOFF_INDEX.md`, `docs/filepath.md` | Register this implementation and its honest production status. |

```python
from ribmapx.segmentation.s1 import load_stage_configs, run_pipeline

pretrain, finetune = load_stage_configs("configs/segmentation/s1.yaml")
summary = run_pipeline(
    "configs/segmentation/s1.yaml",
    run_dir="experiments/runs/SMOKE-SEG-S1-42-example",
    device="cpu", smoke_test=True,
)
```

Stage config links resolve relative to the repository; relative dataset paths resolve from the working directory. Run commands from repository root. Images: float `[B,3,H,W]`; masks: `[B,20,H,W]`; valid channels: boolean `[B,20]`. Existing `collate_vindr` and Trainer contracts are unchanged.

Artifacts: `pipeline_metadata.json` at run root; each `pretrain/` and `finetune/` contains `best.pt`, `last.pt`, `history.json`, `training_history.csv`, `training.log`, `resolved_config.yaml`, `run_metadata.json`. Checkpoint `metadata` is the stable stage `identity`; mutable run metadata records sessions, timing, status and artifact hashes. Epoch indices are zero-based. Errors retain the last complete epoch; resume rechecks original A source even when B already has a checkpoint. Completed stages cannot be overwritten.

## 4. Off-Git Artifacts, Checksums & Provenance

| Artifact | Location | Size / SHA-256 | Scope |
|---|---|---|---|
| Production PA DRR archive (upstream, not downloaded here) | `/datastore/khanhnd/vixray/data/drr_pa_v1.tar.gz` | 235,283,680 B; `15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685` | 647 rendered, 646 valid, `RibFrac439` excluded; see Task 2 handoff. |
| CT split | Tracked `configs/splits/ribseg_ct_v1.json`; runtime falls back here if `data/splits/ribseg_ct_v1.json` is absent | Core partitions `a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b` | 517/130/13 CT split; valid DRRs 516/130. |
| Real data / frozen manifest | Authorized team storage; see `HPC_VINDR_DEPLOYMENT_GUIDE.md` and `task1_handoff.md` | Canonical manifest `e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6` | 156/40/49; not staged locally here. |
| Local synthetic smoke summary | `experiments/runs/s1-task3-smoke-summary.json` (ignored, not a shared download) | 3,030 B; `0a2fb2d560cd78c3077eee68329340d6fcc859d37f3c5d00388f03ccde178556` | CPU synthetic-only verification evidence; temporary checkpoints removed. |

Canonical DRR manifest hash: `1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b`, from `s1_drr_hpc_run_report.json` (use this exact value; Task 2 prose contains a typo). Camera hash: `b1c5a7bc029d69f156d9a4b1d0a2613e9d27f43d88b7a2d1d08356b2911452a6`. Production loading verifies actual DRR image/mask checksums, camera and CT split; real provenance includes image-source bytes, annotations, grouping and split.

No production S1 weights or new Drive/HF links exist from this task. Do not invent a download URI. Stage authorized data using the upstream handoffs; smoke below requires no dataset/network.

## 5. Verification Evidence & Known Limitations

Observed on the uncommitted implementation, 2026-11-30:

- `python -m pytest -q tests`: **154 passed in 68.90s**, including all 34 new S1 cases and the existing extracted-directory alias regression.
- `ruff check src scripts tests`: passed. `ruff format --check src scripts tests`: 27 files already formatted. `python -m compileall -q src scripts tests`: passed.
- Actual CLI smoke: U-Net++/EfficientNet-B0, real Trainer/AdamW/metrics, 2 epochs in each stage, 4 optimizer steps/stage; both stages completed on CPU without pretrained download.
- Actual CLI pause at A `--end-epoch 1`, then `--resume`: completed both stages. `best.pt` and `last.pt` matched the uninterrupted native-model run bit-for-bit in model tensors, optimizer/scheduler/scaler, history/counters, RNG and loader generators. Run-specific provenance/timestamps are intentionally not equal.
- Python 3.11.15, Torch 2.5.1, torchvision 0.20.1, SMP 0.3.4, NumPy 1.26.4, OpenCV headless 4.10.0.84, pydicom 3.0.2. CPU only; CUDA unavailable.
- Limits: production data/weights, CUDA and final holdout not exercised. Production command below is an operational recipe, not an observed production run.

Reproduce the exercised offline path in a fresh directory:

```bash
OMP_NUM_THREADS=1 python scripts/train_s1.py \
  --config configs/segmentation/s1.yaml --smoke-test --device cpu \
  --run-dir experiments/runs/SMOKE-SEG-S1-42-local
```

## 6. Downstream Next Steps & Action Checklist

1. Read this handoff and upstream registry after syncing the team repository. Commit/push remains the contributor's action.
2. Acquire the authorized PA DRR directory, VinDr images/annotations and **existing** S0 real split. The archive's team Drive ID is still absent upstream; use the documented HPC artifact or have its owner publish the authorized URI. Do not regenerate the real split.
3. On an allocated GPU compute node, set `DRR_ROOT`, `VINDR_IMAGES`, `VINDR_ANNOTATIONS`, `REAL_SPLIT` to existing authorized paths, then run from repository root:

   ```bash
   python scripts/train_s1.py --config configs/segmentation/s1.yaml \
     --device cuda --run-dir experiments/runs/SEG-S1-42-001 \
     --drr-root "${DRR_ROOT:?set extracted drr_pa_v1 directory}" \
     --images "${VINDR_IMAGES:?set image directory or Data.zip}" \
     --annotations "${VINDR_ANNOTATIONS:?set annotation directory or Annotations.zip}" \
     --real-manifest "${REAL_SPLIT:?set frozen S0 manifest}"
   ```

4. Resume with **the same command and paths**, adding `--resume`; never reuse a completed run directory. To split jobs, use `--stage pretrain` first, then the same run with `--stage finetune --resume`. `--end-epoch N` pauses a single stage after N completed epochs; it does not change production epoch maxima.
5. Archive best checkpoints + resolved configs, metadata, histories, SHA-256 and GPU telemetry off Git. Register the actual authorized URI/hash here and in `HANDOFF_INDEX.md`; publish only reviewed best weights to approved HF repo `ribmap-x-team/rib-seg-drr-ft`.
6. Only after real S0/S1 best weights are frozen, verify final evaluation inference wiring and perform the one final paired 49-image holdout evaluation under protocol v1.1. Record actual results in the downstream ablation handoff; this task contains none.
