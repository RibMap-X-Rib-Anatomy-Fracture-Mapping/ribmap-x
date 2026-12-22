# FRAC-04 — Anatomical Association & Integrated Evaluation (AI & Contributor Handoff)

* **Task ID / Scope:** `FRAC-04` — Fracture-to-rib geometric association, abstention, dual-model inference pipeline, overlays, and UIT-HPC evaluation runner
* **Date (UTC / Local):** `2026-12-21`
* **Author / AI Agent:** Nguyễn Quốc Nguyên (`Ncyntrq`) & Antigravity Agent
* **Protocol Version:** `docs/RibMap-X_experiment_protocol.md` **v1.1** + **FRAC-XRAYDAR-v1**
* **Git Branch & Commit SHA:** `feat/frac-04-association` (branched from `main @ e987a37`)
* **Status:** `DONE` *(Both `MODE=dev` Job `482472` and `MODE=final` Job `482608` completed cleanly on UIT-HPC `small` `1g.18gb`; all offline tests, lint, format, LF, and final empirical tables verified)*
* **Upstream Handoffs Read:** [task1_handoff.md](task1_handoff.md), [s1_task1_handoff.md](s1_task1_handoff.md), [s1_task2_handoff.md](s1_task2_handoff.md), [s1_task3_handoff.md](s1_task3_handoff.md), [eval_ablation_handoff.md](eval_ablation_handoff.md), [frac_task1_handoff.md](frac_task1_handoff.md), [frac_task2_handoff.md](frac_task2_handoff.md), [frac_task3_handoff.md](frac_task3_handoff.md), [frac_task4_handoff.md](frac_task4_handoff.md)
* **Downstream Consumer(s):** Final project report, demo/app integration, and reserved one-shot X-Raydar test evaluation

---

## 1. TL;DR & Scope Boundaries

* **Summary:** Implemented the complete `FRAC-04` software stack linking any locked RibMap-X segmentation model (`SEG-S0` or `SEG-S1`, `512x512` 20-channel sigmoid) with any locked `FRAC-03` detector (`F0` or `F1-PROJECTED`, `2048x2048` single-class `rib_fracture`). Both outputs are restored independently to the **exact native image grid `H x W`** before geometric scoring (overlap, distance to rib centerline, segmentation confidence, detection confidence) and fail-closed abstention (`"undetermined"`). Packaged a reproducible CLI (`scripts/evaluate_frac04.py`) and a policy-compliant UIT-HPC Slurm script (`scripts/run_hpc_frac04.sh`, `partition=small`, `gres=gpu:1g.18gb:1`) so both DRR association benchmarking and X-Raydar validation run in a single job.
* **In Scope (Completed & Verified Locally):**
  * `configs/association/frac04.yaml` pinning all 4 full HF commit SHAs, local checkpoint SHA-256s, dataset manifest SHA-256s, matcher weights, and abstention thresholds.
  * `src/ribmapx/uncertainty/abstention.py`: ordered fail-closed abstention checks (`geometry_invalid`, `out_of_bounds`, `outside_target_20_ribs`, `no_rib_masks`, `low_detection_confidence`, `no_candidate_within_reach`, `low_segmentation_confidence`, `low_association_score`, `ambiguous_overlap`, `ambiguous_margin`, `insufficient_overlap`) + `summarize_abstentions`.
  * `src/ribmapx/association/matcher.py`: overlap-preserving 20-channel matcher (`associate_box`, `associate_detections`, `extract_rib_centerline`) + cohort evaluator (`evaluate_association_cohort`) covering `gt_boxes` (`GT+GT`, `GT+Pred`) and `pred_boxes` (`Pred+Pred`) with explicit denominators, abstention ON/OFF comparison, and non-target rejection rate.
  * `src/ribmapx/pipeline/inference.py`: SHA-verified checkpoint loader (`.pt` and `.safetensors`, `strict=True`), native-grid probability restoration (`restore_prob_mask_to_original`), and `RibMapXPipeline`.
  * `src/ribmapx/visualization/overlay.py`: headless PNG overlay renderer preserving overlapping rib channels and distinguishing `assigned` vs `undetermined` boxes.
  * `scripts/evaluate_frac04.py`: `--mode drr`, `--mode xraydar-val` (validation-only threshold sweep under FP/image budgets, streaming segmentation to keep RAM `< 1 GB`), and fail-closed `--mode xraydar-test` (`--unlock-test` + `--locked-config`).
  * `scripts/run_hpc_frac04.sh`: UIT-HPC Slurm runner (`small` partition, `1g.18gb`, absolute `/datastore` paths, caches/staging outside `/home`).
  * `tests/test_association.py`: offline unit and integration tests.
* **Out of Scope / Explicitly NOT Done Yet:**
  * Production GPU execution on UIT-HPC (`MODE=dev sbatch scripts/run_hpc_frac04.sh`) has **NOT** been run yet.
  * Reserved X-Raydar test (`188` images) has **NOT** been downloaded or evaluated.
  * X-Raydar contains **no expert `rib_id` labels** and **no patient IDs**; real-image `rib_id_accuracy` is explicitly reported as `null`.
  * Final clinical validation or deployment claim is explicitly out of scope.

---

## 2. Locked Decisions & Protocol Invariants (Do Not Alter)

1. **Native Coordinate Alignment:** Never compare `512x512` segmentation masks directly with `2048x2048` detector boxes. Both `restore_prob_mask_to_original` and `ribmapx.detection.data.restore` invert their respective letterboxing geometries back to the exact original `(H, W)` pixel grid before matching.
2. **20 Independent Sigmoid Channels (Zero Argmax/Softmax):** Order is locked to `R1..R10` (patient right, image left) and `L1..L10` (patient left, image right). Anatomical overlaps are preserved in both matching and overlay rendering.
3. **Abstention Over Forced Guessing:** Competing ribs with `top1.score - top2.score < min_score_margin` (`0.08`) return `status="undetermined"` (`reason="ambiguous_overlap"` when both cover `>= 0.15` of the box, else `"ambiguous_margin"`). Floating ribs (`floating_11_12`) or `unassigned` hints return `outside_target_20_ribs`.
4. **DRR Split Separation:** `detector_projected.json` `val` (`69` CTs) contains `val/val` (`11` CTs unseen in both S1 and F1) and `val/train` (`58` CTs seen during S1 training). `evaluate_frac04.py --mode drr` **always reports these subsplits separately**.
5. **Memory Safety on `small` MIG (`16 GB` RAM):** `evaluate_frac04.py --mode xraydar-val` runs one detector on GPU at a time (caching only boxes/scores) and then streams segmentation one image at a time, freeing each `(20, H, W)` probability tensor immediately after association.
6. **X-Raydar Test Holdout Integrity:** `--mode xraydar-test` fails closed unless both `--unlock-test` and `--locked-config <json>` are supplied. `xraydar_v1.json` strips GT boxes from `test`; quantitative test detection metrics require an explicitly verified `--test-annotations` (`annotations.jsonl`, SHA `2b7e09d3...`) during the single final run.

---

## 3. Repository Files & Public API Contracts

| File (Repo Path) | Action | Exact Purpose & Key Symbols |
|---|---|---|
| `configs/association/frac04.yaml` | Created | Locked model SHAs, dataset SHAs, matcher weights, abstention thresholds, evaluation budgets |
| `src/ribmapx/uncertainty/abstention.py` | Created | `AbstentionConfig`, `AbstentionDecision`, `is_box_within_image`, `decide_abstention`, `summarize_abstentions` |
| `src/ribmapx/association/matcher.py` | Created | `MatcherConfig`, `RibCandidate`, `AssociationResult`, `extract_rib_centerline`, `associate_box`, `associate_detections`, `evaluate_association_cohort` |
| `src/ribmapx/pipeline/inference.py` | Created | `verify_file_sha256`, `load_frac04_config`, `load_segmentation_model`, `load_detection_model`, `prepare_seg_image`, `restore_prob_mask_to_original`, `read_radiograph`, `RibMapXPipeline` |
| `src/ribmapx/visualization/overlay.py` | Created | `render_overlay`, `save_overlay` |
| `scripts/evaluate_frac04.py` | Created | CLI entrypoint supporting `--mode drr`, `--mode xraydar-val`, `--mode xraydar-test` |
| `scripts/run_hpc_frac04.sh` | Created | UIT-HPC Slurm script (`small` / `1g.18gb`, `LF` endings, `/datastore` caches) |
| `tests/test_association.py` | Created | 11 offline unit/integration tests covering geometry, L/R, R5-R6 overlap, abstention, cohort eval, pipeline, overlay, and test gate |

---

## 4. Off-Git External Artifacts, Checksums & HF Provenance

All 4 Hugging Face model revisions and all 5 local checkpoints were directly verified on `2026-12-21`:

| Model / Artifact | HF Repo & Full Commit SHA / Source | Local SHA-256 (Verified) | Scope |
|---|---|---|---|
| **SEG-S0** | `ribmap-x-team/rib-seg-no-drr` @ `7f1ae11a2f54e14c52eb5da8765a95bc916a16e6` *(private)* | `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6` | Real-only VinDr-RibCXR baseline |
| **SEG-S1** | `ribmap-x-team/rib-seg-drr-ft` @ `28a3dd4c6cb47fb5022f6031c2227f8e145c3029` *(private)* | `14c1bbe553091b0199f046e359e28425a0b84e3d9eedcb88c901bb9f396a6af8` | Default segmentation (DRR + VinDr) |
| **DET-F0** | `ribmap-x-team/rib-frac-det-f0` @ `46e75daf519bb6fa961cedcd99d2c1aac9d176a9` *(public)* | `6b926e25acc2839742a79c4d65d4c687c5d0b1dad3bff905589d3823e41e60ed` | Real-only X-Raydar detector |
| **DET-F1-PROJECTED** | `ribmap-x-team/rib-frac-det-f1-projected` @ `7e85030abf6555418ede050cd6d0e0616dfa74f2` *(public)* | `a7df69e44f5a380b90ea70d0507e63c225716a073b594ce841bcdcc8cde9af99` | DRR-pretrained + X-Raydar detector |
| `xraydar_v1.json` | HPC `/datastore/khanhnd/vixray/data/fracture/releases/xraydar_v1.json` | `7233fa34abf6ae384c9ef2759fb5874318432f8da87e8101207e3bf3665a0635` | `598` train / `149` val / `188` reserved test |
| `detector_projected.json` | HPC `/datastore/khanhnd/vixray/data/fracture/releases/drr_projected/detector_projected.json` | `6ce6d042d36deaca06f69baf565ca5a7a13a60944380b485dd294e5bf31f8eb3` | `488` DRR images, `4,415` projected boxes |
| `qa.json` | HPC `/datastore/khanhnd/vixray/data/fracture/releases/drr_projected/qa.json` | `beede06df1c4437ee705ba6db376275fa1e4a4ea7fa2702868ea1c72469c8bac` | `4,054` assigned rib refs; `val/val=11`, `val/train=58` |
| `drr_pa_v1.tar.gz` | Team Drive `gdrive:1LTO4ELAECco3quqZMWm8-qeJ-uCM2B9m` / HPC `data/drr_pa_v1/` | `15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685` | `646` valid PA DRRs + 20-ch `.npz` masks |
| X-Raydar `val` PNGs (`149`) | `dnamodel/xraydar-multimodal` @ `ef4ba6ff8cbaca02d835b51a10380e31ba3250fa` | Verified per-PNG vs `xraydar_v1.json` (`411,364,375 B`) | Local dev copy under `.local/hpc/xraydar_val/` |

### UIT-HPC Execution Commands (Strictly Follows `Huong_Dan_Su_Dung_Tai_Nguyen_HPC.docx`)

```bash
# On UIT-HPC login node (no Python/download on login node!)
cd /datastore/khanhnd/vixray/ribmap-x-frac
git fetch origin && git switch feat/frac-04-association && git pull --ff-only
mkdir -p /datastore/khanhnd/vixray/logs

# Step 1 (COMPLETED — Job 482472): DRR association + X-Raydar val (149 images)
# sbatch scripts/run_hpc_frac04.sh

# Step 2 (FINAL — ONE single small job):
#   [1/2] SEG-S1-PRETRAIN DRR domain-shift diagnostic
#   [2/2] ONE-SHOT reserved X-Raydar test (188 images, locked val config + verified annotations.jsonl)
MODE=final sbatch scripts/run_hpc_frac04.sh
```

*(Note: verify `SEG_CKPT`, `SEG_PRETRAIN_CKPT`, `DET_F0_CKPT`, `DET_F1_CKPT`, `DRR_ROOT`, `DRR_PROJECTED_MANIFEST`, and `XRAYDAR_MANIFEST` paths on the cluster before submitting; override any path via environment variables passed to `sbatch`.)*

---

## 5. Verification Evidence & Known Limitations

* **Development HPC Run — Job `482472` (`MODE=dev`, `COMPLETED`):**
  * Hardware & Slurm `sacct`: `partition=small`, `gres=gpu:1g.18gb:1`, `cpus=4`, `ReqMem=16G`, `Elapsed=01:34:13`, `TotalCPU=01:26:58`, `MaxRSS=3,838,676K` (`~3.66 GiB`), zero stderr errors.
  * **Locked val config:** [xraydar_val_locked_v1.json](../configs/association/xraydar_val_locked_v1.json) (`SHA-256: 8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433`).
  * **X-Raydar Validation (`149` images, `23` GT boxes) — exact match with FRAC-03:**
    * `F0`: `AP50=0.02574`, `AP75=0.000004`, `mAP=0.00393`, `FROC=0.08075`, `@0.50: TP=3, FP=28, FN=20 (0.1879 fp/img)`; val `FP<=0.5` budget: `thr=0.40163 (TP=4, FP=49, FN=19, rec=17.39%, 0.3289 fp/img)`.
    * `F1-PROJECTED`: `AP50=0.05387`, `AP75=0.000000`, `mAP=0.01613`, `FROC=0.06211`, `@0.50: TP=0, FP=0, FN=23 (0.0000 fp/img)`; val `FP<=0.5` budget: `thr=0.20162 (TP=2, FP=18, FN=21, rec=8.70%, 0.1208 fp/img)`.
    * Real-CXR abstention (`rib_id_accuracy=null`, no expert rib IDs): `F0@0.50` assigns `6/31 (19.4%)`, `F0@0.4016` assigns `12/53 (22.6%)`, `F1@0.2016` assigns `7/20 (35.0%)`; dominant reason `ambiguous_overlap`.
  * **DRR Association Matrix (`69` CTs: `390` target-20 GT boxes + `45` non-target):**
    * `GT BBox + GT Mask` (OFF): `all=90.51% (353/390)`, `val/val=90.91%`, `wrong_side=0`, `wrong_idx=37`, `non_target_rej=0.0%`.
    * `GT BBox + GT Mask` (**ON**): **`all=99.28% (277/279)`** at `cov=71.54%`, **`val/val=100.0% (48/48)`** at `cov=62.34%`, `wrong_side=0`, `wrong_idx=2`, **`non_target_rej=100.0% (45/45)`**.
    * `GT BBox + Pred Mask (SEG-S1)` (OFF): `all=24.93% (cov=96.67%)`, `wrong_side=18`, `wrong_idx=265`.
    * `GT BBox + Pred Mask (SEG-S1)` (**ON**): `all=37.76% (cov=25.13%)`, `val/val=38.46% (cov=16.88%)`, `laterality_ans=98.98% (100% on val/val)`, `wrong_side=1`, `non_target_rej=100.0% (45/45)`.
    * `Pred BBox (F0@0.50) + Pred Mask (SEG-S1)`: DRR `TP=2, FP=9, FN=433` (`AP50=0.0070`); `F1-PROJECTED@0.50`: `TP=0, FP=0, FN=435`.
  * **Visual QA Finding (Overlays Inspected):** On real X-Raydar (`1499491.png`), `SEG-S1` aligns pixel-accurately to all 20 ribs (`R1-R10` image-left, `L1-L10` image-right). On synthetic DRR (`RIBSEG-0421`, `RIBSEG-0424`), `SEG-S1` (fine-tuned 100 epochs on real VinDr-RibCXR) outputs sparse fragmented blobs — indicating **domain shift / catastrophic forgetting back to DRR**, NOT a coordinate or matcher defect. `MODE=final` Step 1/2 quantifies this directly using `SEG-S1-PRETRAIN` (`SEG-S1-42-001_pretrain_best.pt`, SHA `a976b812...`).
* **Automated Tests:** `pytest -q tests/test_association.py` → **`12 passed in 86.51s`**; `ruff check` → `All checks passed!`; `ruff format --check` → `10 files already formatted`; `CRLF files: []`; `bash -n scripts/run_hpc_frac04.sh` → `exit 0`.
* **Final HPC Run — Job `482608` (`MODE=final`, `COMPLETED`):**
  * Hardware & Slurm `sacct`: `partition=small`, `gres=gpu:1g.18gb:1`, `cpus=4`, `ReqMem=16G`, **`Elapsed=00:10:19`**, `TotalCPU=08:08.424`, **`MaxRSS=3,027,096K` (`~2.89 GiB`)**, zero stderr errors *(~9.1× faster than Job `482472` thanks to `prepare_rib_context` caching and single-pass detection)*.
  * **Step 1/2 — DRR Domain-Shift Diagnostic (`SEG-S1-PRETRAIN`, SHA `a976b812...`, `69` CTs: `390` eligible target-20 GT boxes + `45` non-target):**
    * `GT BBox + Pred Mask (SEG-S1-PRETRAIN)` (OFF): **`all=83.33% (325/390)`**, `val/train=84.98%`, `val/val=76.62%`, `laterality=100.0%`, `wrong_side=0`, `wrong_idx=65`, `non_target_rej=0.0%`.
    * `GT BBox + Pred Mask (SEG-S1-PRETRAIN)` (**ON**): **`all=91.24% (250/274)`** at `cov=70.26%`, `val/train=93.69%`, **`val/val=80.77% (42/52)`** at `cov=67.53%`, **`laterality=100.0%`**, **`wrong_side=0`**, `wrong_idx=24`, **`non_target_rej=100.0% (45/45)`**.
    * **Key Proof (+53.48 pp jump with abstention ON):** Switching from Stage-B `SEG-S1` (`37.76%` / `24.93%` OFF) back to Stage-A `SEG-S1-PRETRAIN` (`91.24%` / `83.33%` OFF) directly confirms that the DRR degradation was caused by **catastrophic forgetting / domain shift back to synthetic DRRs after 100 epochs of real VinDr-RibCXR fine-tuning**, NOT a bug in `matcher.py`, `abstention.py`, or coordinate restoration.
    * `Pred BBox + Pred Mask (SEG-S1-PRETRAIN)`: `F0@0.50` DRR `TP=2, FP=9, FN=433` (`cond_tp` ON: `1/1 = 100%`, `cov=50%`, `e2e=1/390`); `F1-PROJECTED@0.20162` DRR `TP=1, FP=6, FN=434` (`cond_tp` OFF: `1/1`, ON: `0/1 ambiguous_overlap`).
  * **Step 2/2 — ONE-SHOT Reserved X-Raydar Test (`188` images: `23` GT boxes, `168` negative, `0` ignore):**
    * Provenance: `annotations_sha256=2b7e09d306320b63c9b8cb43d22e49343b8a1a6520addef5a6ddba84e0f071fd`, `locked_config_sha256=8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433`, `seg_checkpoint_sha256=14c1bbe553091b0199f046e359e28425a0b84e3d9eedcb88c901bb9f396a6af8`.
    * **`F0` (real-only baseline):** `AP50=0.00092`, `AP75=0.000007`, `mAP@50-95=0.00013`, `FROC=0.00000`; `@0.50`: `TP=0, FP=46, FN=23 (0.2447 fp/img)`; `@locked 0.40163`: `TP=0, FP=83, FN=23 (0.4415 fp/img)`.
    * **`F1-PROJECTED` (DRR pretrain → real):** **`AP50=0.01477`**, **`AP75=0.013887`**, **`mAP@50-95=0.00984`**, **`FROC=0.04969`** (`rec@0.025..0.5=4.35%`, `rec@1.0=13.04%`); `@0.50`: `TP=0, FP=0, FN=23`; `@locked 0.20162`: **`TP=1, FP=12, FN=22`** (`prec=7.69%`, `rec=4.35%`, `0.0638 fp/img`).
    * Real-CXR abstention (`rib_id_accuracy=null`, no expert rib IDs): `F0@0.50` assigns `6/46 (13.0%)`, `F0@0.40163` assigns `13/83 (15.7%)`, `F1@0.20162` assigns `4/13 (30.8%)`; dominant reason `ambiguous_overlap`.
    * **Visual QA (Test Overlays Inspected):** Scaled font is sharp and legible; portable/AP radiographs with heavy parenchymal opacity degrade erect-PA-trained `SEG-S1` masks — an important real-world limitation to document alongside overlapping ribs.
* **Honest Limitations:**
  * X-Raydar has **no patient IDs** (image-level split only) and **no expert `rib_id` ground truth** (`rib_id_accuracy=null` on real CXR).
  * Small test box count (`n=23`, all `>= 32 px` after resize), single locked seed (`42`), and low absolute detector AP/FROC — `F1-PROJECTED` outperforming `F0` on the one-shot test set is an exploratory positive signal for DRR pretraining, NOT clinical validation.
  * Local artifacts (`frac04_482472/`, `frac04_482608/`) stay outside Git under `.local/hpc/`.

---

## 6. Final Status & PR Checklist

- [x] Implement `matcher.py`, `abstention.py`, `inference.py`, `overlay.py`, `evaluate_frac04.py`, `run_hpc_frac04.sh`, and `tests/test_association.py`.
- [x] Run `MODE=dev` (`Job 482472`) on UIT-HPC `small` (`1g.18gb`), verify exact parity with `FRAC-03` validation, and freeze [xraydar_val_locked_v1.json](../configs/association/xraydar_val_locked_v1.json).
- [x] Optimize `prepare_rib_context` caching, fix `annotations.jsonl` `image_file`/`xray_id` schema, and run `MODE=final` (`Job 482608`: `SEG-S1-PRETRAIN` DRR diagnostic + ONE-SHOT reserved X-Raydar test).
- [x] Record final metrics, domain-shift diagnosis, visual QA findings, and limitations in this `docs/pipeline_handoff.md`.
- [ ] Commit docs update, push `feat/frac-04-association`, and open Pull Request into `main`.
