# FRAC-04 — Anatomical Association & Integrated Evaluation (AI & Contributor Handoff)

* **Task ID / Scope:** `FRAC-04` — Fracture-to-rib geometric association, abstention, dual-model inference pipeline, overlays, and UIT-HPC evaluation runner
* **Date (UTC / Local):** `2026-12-22` (`UTC+7`)
* **Author / AI Agent:** Nguyễn Quốc Nguyên (`Ncyntrq`) & Antigravity Agent
* **Protocol Version:** `docs/RibMap-X_experiment_protocol.md` **v1.1** + **FRAC-XRAYDAR-v1**
* **Git Branch & Run Commits:** `feat/frac-04-association` (branched from `main @ e987a37`; Job `482472` @ `f12fbadd01cef5132983cada8694c1c8a352f0ca`, Job `482608` @ `008fdd590c5050fbcf2aeba4027282861319d478`; post-review fixes applied in subsequent PR #20 commit)
* **Status:** `DONE` *(Both `MODE=dev` Job `482472` and `MODE=final` Job `482608` completed on UIT-HPC `small` `1g.18gb`; P0/P1/P2 PR #20 review fixes verified offline and blind DRR non-target rejection recomputed locally)*
* **Upstream Handoffs Read:** [task1_handoff.md](task1_handoff.md), [s1_task1_handoff.md](s1_task1_handoff.md), [s1_task2_handoff.md](s1_task2_handoff.md), [s1_task3_handoff.md](s1_task3_handoff.md), [eval_ablation_handoff.md](eval_ablation_handoff.md), [frac_task1_handoff.md](frac_task1_handoff.md), [frac_task2_handoff.md](frac_task2_handoff.md), [frac_task3_handoff.md](frac_task3_handoff.md), [frac_task4_handoff.md](frac_task4_handoff.md)
* **Downstream Consumer(s):** Final project report, slide deck, and demo/app integration

---

## 1. TL;DR & Scope Boundaries

* **Summary:** Implemented the complete `FRAC-04` stack linking any locked RibMap-X segmentation model (`SEG-S0` or `SEG-S1`, `512x512` 20-channel sigmoid) with any locked `FRAC-03` detector (`F0` or `F1-PROJECTED`, `2048x2048` single-class `rib_fracture`). Both outputs are restored independently to the **exact native image grid `H x W`** before geometric scoring (overlap, distance to curved rib centerline, segmentation confidence, detection confidence) and fail-closed abstention (`"undetermined"`). Executed development (`Job 482472`), domain-shift diagnostic + one-shot X-Raydar test (`Job 482608`), and blind (`scope_hints=None`) DRR re-evaluation following PR #20 review.
* **In Scope (Completed & Verified):**
  * `configs/association/frac04.yaml` pinning all 4 HF repos/revisions, both `.pt` `checkpoint_sha256` and HF `model.safetensors` `safetensors_sha256` (for public detectors), `SEG-S1-PRETRAIN`, dataset manifest SHA-256s, matcher weights, and abstention thresholds.
  * `configs/association/xraydar_val_locked_v1.json`: immutable validation-locked snapshot committed in `008fdd5` **before** running Job `482608` (`SHA-256: 8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433`).
  * `src/ribmapx/uncertainty/abstention.py`: ordered fail-closed abstention checks (`geometry_invalid`, `out_of_bounds`, `outside_target_20_ribs`, `no_rib_masks`, `invalid_detection_score`, `low_detection_confidence`, `no_candidate_within_reach`, `low_segmentation_confidence`, `low_association_score`, `ambiguous_overlap`, `ambiguous_margin`, `insufficient_overlap`) + `summarize_abstentions`.
  * `src/ribmapx/association/matcher.py`: overlap-preserving 20-channel matcher (`associate_box`, `associate_detections`, `prepare_rib_context`, `associate_with_context`, `extract_rib_centerline`) + cohort evaluator (`evaluate_association_cohort`) with FRAC-03-parity ignore semantics (positives matched first; duplicates stay FP `-1`) and explicit denominators.
  * `src/ribmapx/pipeline/inference.py`: SHA-verified checkpoint loaders (`.pt` and `.safetensors`, `strict=True`), symlink-safe `read_radiograph`, repo-root config resolution, shape-checked `restore_prob_mask_to_original`, and `RibMapXPipeline`.
  * `src/ribmapx/visualization/overlay.py`: headless PNG overlay renderer preserving overlapping rib channels, clamping out-of-bounds/non-finite boxes safely, scaling fonts dynamically, and distinguishing X-Raydar GT (`"GT"`) from FRAC-02 `rib_id`-annotated GT.
  * `scripts/evaluate_frac04.py`: `--mode drr` (blind `scope_hints=None`, `prepare_rib_context` reuse, `val/val` vs `val/train` separated), `--mode xraydar-val` (`O(N log N)` FP-budget sweep, streaming segmentation `< 1 GB` RAM), and fail-closed `--mode xraydar-test` (`--unlock-test`, `--locked-config`, manifest/model/hash/strata/`--limit`/bounds checks).
  * `scripts/run_hpc_frac04.sh`: UIT-HPC Slurm runner (`small` / `1g.18gb`, `envs/frac03` + `python_ready` check, dynamic thresholds read from `$LOCKED_CONFIG`, `/datastore` caches, scratch cleanup trap).
  * `tests/test_association.py`: **16** offline unit and integration tests.
* **Out of Scope / Explicit Limitations:**
  * X-Raydar contains **no expert `rib_id` labels** and **no patient IDs**; real-image `rib_id_accuracy` is explicitly reported as `null` and evaluation is image-level only.
  * Final clinical validation, calibration of detector scores, or deployment claims are out of scope.
  * Private HF repos `rib-seg-no-drr` and `rib-seg-drr-ft` returned HTTP 401 without token; their HF `model.safetensors` hashes should be recorded after read-token check if loading via HF Hub.
  * Detector HF repos (`rib-frac-det-f0`, `rib-frac-det-f1-projected`) are currently **Public** even though their embedded `experiment.json` notes pending publication review — team should confirm visibility per `docs/huggingface.md` §8.6.

---

## 2. Locked Decisions & Protocol Invariants (Do Not Alter)

1. **Native Coordinate Alignment:** Never compare `512x512` segmentation masks directly with `2048x2048` detector boxes. Both `restore_prob_mask_to_original` (with explicit target-grid validation) and `ribmapx.detection.data.restore` invert their respective letterboxing geometries back to the exact original `(H, W)` pixel grid before matching.
2. **20 Independent Sigmoid Channels (Zero Argmax/Softmax):** Order is locked to `R1..R10` (patient right, image left) and `L1..L10` (patient left, image right). Anatomical overlaps are preserved in both matching and overlay rendering.
3. **Blind Evaluation & Abstention Semantics:** Benchmark evaluation (`evaluate_frac04.py --mode drr`) **NEVER** passes GT `scope_hints`. Competing ribs with `top1.score - top2.score < min_score_margin` (`0.08`) return `status="undetermined"` (`ambiguous_overlap` when both cover `>= 0.15` of the box, else `ambiguous_margin`). Duplicate `insufficient_overlap` check was removed; `min_seg_confidence` in `frac04.yaml` is set to `0.50` (noting that `seg_conf` averages pixels `>= mask_threshold=0.50`, so historical Jobs `482472`/`482608` with `0.30` did not trigger `low_segmentation_confidence`; set `> 0.50` to actively gate).
4. **Ignore Semantics Parity (FRAC-03):** `_match_boxes_greedy` matches positive GT boxes first; duplicate detections overlapping an already-matched GT remain FP (`-1`) even inside ignore regions. Only unmatched detections overlapping `ignore_boxes` receive `-2`.
5. **Non-Target Rejection Denominator:** In `mode="gt_boxes"`, `non_target_rejection_rate` divides by `non_target_gt_boxes`. In `mode="pred_boxes"`, it divides by `matched_non_target_tp = non_target_abstained + non_target_forced_assignments` (returning `None` when `0` matched).
6. **DRR Split Separation:** `detector_projected.json` `val` (`69` CTs) contains `val/val` (`11` CTs unseen in both S1 and F1) and `val/train` (`58` CTs seen during S1 training). `val/val` is the primary unbiased DRR diagnostic subsplit.
7. **X-Raydar Test Holdout Integrity:** `--mode xraydar-test` fails closed unless `--unlock-test` and `--locked-config <json>` are supplied, rejects `--limit`, cross-checks `selected_on == "xraydar_val_only"`, `xraydar_manifest_sha256`, `--seg-model`, pinned checkpoint hashes, `label_group` strata parity, and decoded PNG box bounds.

---

## 3. Repository Files & Public API Contracts

| File (Repo Path) | Action | Exact Purpose & Key Symbols |
|---|---|---|
| `configs/association/frac04.yaml` | Created | Locked `.pt` & HF `.safetensors` SHAs, `SEG-S1-PRETRAIN`, dataset SHAs, matcher weights, abstention thresholds, evaluation budgets |
| `configs/association/xraydar_val_locked_v1.json` | Created | Immutable validation-locked snapshot from Job `482472` (`SHA-256: 8d7694ad...`, consumed unchanged by Job `482608`) |
| `src/ribmapx/uncertainty/abstention.py` | Created | `AbstentionConfig`, `AbstentionDecision`, `is_box_within_image`, `decide_abstention`, `summarize_abstentions` |
| `src/ribmapx/association/matcher.py` | Created | `MatcherConfig`, `RibCandidate`, `AssociationResult`, `extract_rib_centerline`, `prepare_rib_context`, `associate_with_context`, `associate_box`, `associate_detections`, `evaluate_association_cohort` |
| `src/ribmapx/pipeline/inference.py` | Created | `resolve_repo_path`, `expected_weight_sha256`, `verify_file_sha256`, `load_frac04_config`, `load_segmentation_model`, `load_detection_model`, `prepare_seg_image`, `restore_prob_mask_to_original`, `read_radiograph`, `RibMapXPipeline` |
| `src/ribmapx/visualization/overlay.py` | Created | `render_overlay`, `save_overlay` |
| `scripts/evaluate_frac04.py` | Created | CLI entrypoint supporting `--mode drr`, `--mode xraydar-val`, `--mode xraydar-test` |
| `scripts/run_hpc_frac04.sh` | Created | UIT-HPC Slurm script (`small` / `1g.18gb`, `envs/frac03`, `MODE=dev`/`test`/`final`, `LF` endings, `/datastore` caches) |
| `tests/test_association.py` | Created | **16** offline unit & integration tests (geometry, L/R, R5–R6 overlap, blind non-target rejection, ignore matching, `pred_boxes` denominator, `NaN`/length guards, `.pt`/`.safetensors` loaders & SHA verification, `xraydar-test` negative guards, overlay edge cases, `annotations.jsonl` schema, Round 2 fail-closed & JSON safety) |

---

## 4. Off-Git External Artifacts, Checksums & HF Provenance

### Models & Checkpoints (5 Local `.pt` + 2 Public HF `model.safetensors` Verified)

| Model | HF Repo & Full Commit SHA | Local `.pt` SHA-256 | HF `model.safetensors` SHA-256 | Scope |
|---|---|---|---|---|
| **SEG-S0** | `ribmap-x-team/rib-seg-no-drr` @ `7f1ae11a2f54e14c52eb5da8765a95bc916a16e6` *(private)* | `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6` | *(private; pending read-token check)* | Real-only VinDr-RibCXR baseline |
| **SEG-S1** | `ribmap-x-team/rib-seg-drr-ft` @ `28a3dd4c6cb47fb5022f6031c2227f8e145c3029` *(private)* | `14c1bbe553091b0199f046e359e28425a0b84e3d9eedcb88c901bb9f396a6af8` | *(private; pending read-token check)* | Default segmentation (DRR + VinDr) |
| **SEG-S1-PRETRAIN** | *(local HPC Stage-A checkpoint; not on HF)* | `a976b812748129a11447beee237846c71b53aa9c1f9c888345a4aac59ca9e3bc` | `n/a` | Diagnostic DRR-domain check only |
| **DET-F0** | `ribmap-x-team/rib-frac-det-f0` @ `46e75daf519bb6fa961cedcd99d2c1aac9d176a9` *(public)* | `6b926e25acc2839742a79c4d65d4c687c5d0b1dad3bff905589d3823e41e60ed` | `2986375d9424b4d662a2eed8dc66e3c32bdbb6c9b92c7dee1b3627d1d40328ca` | Real-only X-Raydar detector |
| **DET-F1-PROJECTED** | `ribmap-x-team/rib-frac-det-f1-projected` @ `7e85030abf6555418ede050cd6d0e0616dfa74f2` *(public)* | `a7df69e44f5a380b90ea70d0507e63c225716a073b594ce841bcdcc8cde9af99` | `ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52` | DRR-pretrained + X-Raydar detector |

### Datasets & Job Output Artifacts (All Off-Git; SHA-256 Verified)

| Artifact | Location | Exact SHA-256 |
|---|---|---|
| `xraydar_v1.json` | HPC `/datastore/khanhnd/vixray/data/fracture/releases/xraydar_v1.json` | `7233fa34abf6ae384c9ef2759fb5874318432f8da87e8101207e3bf3665a0635` |
| `annotations.jsonl` (`X-Raydar`) | HF `dnamodel/xraydar-multimodal @ ef4ba6ff...` | `2b7e09d306320b63c9b8cb43d22e49343b8a1a6520addef5a6ddba84e0f071fd` |
| `detector_projected.json` | HPC `/datastore/khanhnd/vixray/data/fracture/releases/drr_projected/detector_projected.json` | `6ce6d042d36deaca06f69baf565ca5a7a13a60944380b485dd294e5bf31f8eb3` |
| `qa.json` (`FRAC-02`) | HPC `/datastore/khanhnd/vixray/data/fracture/releases/drr_projected/qa.json` | `beede06df1c4437ee705ba6db376275fa1e4a4ea7fa2702868ea1c72469c8bac` |
| `drr_pa_v1.tar.gz` | Team Drive `gdrive:1LTO4ELAECco3quqZMWm8-qeJ-uCM2B9m` | `15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685` |
| `frac04_482472/drr_f0/drr_association_metrics.json` *(historical pre-fix, oracle `scope_hints`)* | Local `.local/hpc/` & HPC `outputs/` | `490fb1c155baae7e443741078aeba4f1670c905b24fe33fc8252deea31873fad` |
| `frac04_482472/drr_f1_projected/drr_association_metrics.json` *(historical pre-fix, oracle `scope_hints`)* | Local `.local/hpc/` & HPC `outputs/` | `1cddd3f948a5c1d5fd9c0506c4c644caa232163af75085c238332e277e40b3e1` |
| `frac04_482472/xraydar_val/xraydar_val_metrics.json` | Local `.local/hpc/` & HPC `outputs/` | `e7398980edc3de2995e89e8b4c43c0e56250626890deaf2e325bad828d51532c` |
| `frac04_482472/xraydar_val/xraydar_val_locked_candidate.json` | Tracked copy: `configs/association/xraydar_val_locked_v1.json` | `8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433` |
| `logs/frac04-482472.out` / `.err` | Local `.local/hpc/` & HPC `logs/` | `794ae88c0381faff85353509c7dec29f2edafc93dee39df25db931e7ec486e8b` / `e3b0c442...b855` (empty) |
| `frac04_482608/drr_pretrain_diag_f0/drr_association_metrics.json` *(historical pre-fix, oracle `scope_hints`)* | Local `.local/hpc/` & HPC `outputs/` | `a0a7ce14a4085eb043c90aa3b250f09c4842f453ea161fc6ea82609fa2d208e1` |
| `frac04_482608/drr_pretrain_diag_f1_projected/drr_association_metrics.json` *(historical pre-fix, oracle `scope_hints`)* | Local `.local/hpc/` & HPC `outputs/` | `1f7c678078fe0ad959e29406f0d6e3847f1e3f213d1baa0d764404a67b7733d6` |
| `frac04_482608/xraydar_test/xraydar_test_metrics.json` | Local `.local/hpc/` & HPC `outputs/` | `1d2a9512ee70e89810f3e1a61cd6d6ea409eab1ea340816dd1aa16ad087e119a` |
| `logs/frac04-482608.out` / `.err` | Local `.local/hpc/` & HPC `logs/` | `79b3a04b1136f6481843a1eba577b596944fdf8d0c3c04a32513cd1598ddd677` / `e3b0c442...b855` (empty) |

### UIT-HPC Execution Commands (Reproducibility)

```bash
cd /datastore/khanhnd/vixray/ribmap-x-frac
git fetch origin && git switch feat/frac-04-association && git pull --ff-only
mkdir -p /datastore/khanhnd/vixray/logs

# Step 1 (Job 482472 @ f12fbad): DRR association + X-Raydar val (149 images)
sbatch scripts/run_hpc_frac04.sh

# Step 2 (Job 482608 @ 008fdd5): SEG-S1-PRETRAIN DRR diagnostic + ONE-SHOT X-Raydar test (188 images)
MODE=final sbatch scripts/run_hpc_frac04.sh
```

---

## 5. Verification Evidence & Known Limitations

* **Automated Checks (post-PR #20 fixes):**
  * `pytest -q tests/test_association.py` → **`16 passed`** (`378 passed, 2 warnings` full suite on CI `51080590988`)
  * `ruff check src/ribmapx/association src/ribmapx/uncertainty src/ribmapx/pipeline src/ribmapx/visualization scripts/evaluate_frac04.py tests/test_association.py` → **`All checks passed!`**
  * `ruff format --check ...` → **`10 files already formatted`**
  * `bash -n scripts/run_hpc_frac04.sh` → **`exit 0`**
* **Development HPC Run — Job `482472` (`MODE=dev`, commit `f12fbad`, `2026-12-21T15:54–17:28 UTC` approx, `COMPLETED`):**
  * `partition=small`, `gres=gpu:1g.18gb:1`, `cpus=4`, `ReqMem=16G`, `Elapsed=01:34:13`, `TotalCPU=01:26:58`, `MaxRSS=3,838,676K` (`~3.66 GiB`), zero stderr errors. *(Most runtime was spent in the pre-fix `O(N²)` threshold sweep inside `_select_operating_thresholds`, now replaced by an `O(N log N)` single-pass sweep.)*
  * **X-Raydar Validation (`149` images, `23` GT boxes) — exact match with FRAC-03:**
    * `F0`: `AP50=0.02574`, `AP75=0.000004`, `mAP=0.00393`, `FROC=0.08075`, `@0.50: TP=3, FP=28, FN=20 (0.1879 fp/img)`; val `FP<=0.5` budget: `thr=0.40163 (TP=4, FP=49, FN=19, rec=17.39%, 0.3289 fp/img)`.
    * `F1-PROJECTED`: `AP50=0.05387`, `AP75=0.000000`, `mAP=0.01613`, `FROC=0.06211`, `@0.50: TP=0, FP=0, FN=23 (0.0000 fp/img)`; val `FP<=0.5` budget: `thr=0.20162 (TP=2, FP=18, FN=21, rec=8.70%, 0.1208 fp/img)`.
    * Real-CXR abstention (`rib_id_accuracy=null`, no expert rib IDs):
      * `F0@0.50` (`31` dets): `6 assigned (19.4%)`, `25 undetermined` (`ambiguous_overlap=15`, `ambiguous_margin=7`, `low_association_score=2`, `no_candidate_within_reach=1`).
      * `F0@0.40163` (`53` dets): `12 assigned (22.6%)`, `41 undetermined` (`ambiguous_overlap=22`, `ambiguous_margin=11`, `low_association_score=4`, `no_candidate_within_reach=3`, `insufficient_overlap=1`).
      * `F1@0.20162` (`20` dets): `7 assigned (35.0%)`, `13 undetermined` (`ambiguous_overlap=9`, `low_association_score=2`, `ambiguous_margin=1`, `no_candidate_within_reach=1`).
* **Final HPC Run — Job `482608` (`MODE=final`, commit `008fdd5`, `2026-12-22T01:38–01:49 UTC` approx, `COMPLETED`):**
  * `partition=small`, `gres=gpu:1g.18gb:1`, `cpus=4`, `ReqMem=16G`, `Elapsed=00:10:19`, `TotalCPU=08:08.424`, `MaxRSS=3,027,096K` (`~2.89 GiB`), zero stderr errors. *(Note: wall-clock is not directly comparable to Job `482472` because `MODE=final` ran a different workload without the `O(N²)` val threshold sweep.)*
* **Blind DRR Association Matrix (`scope_hints=None`, recomputed locally with NO GT leakage, `69` CTs: `390` eligible target-20 + `45` non-target GT boxes):**
  *(Historical Jobs `482472`/`482608` passed oracle `scope_hints=gt_hints`, which artificially inflated `non_target_rejection_rate` to `100.0% (45/45)`. All non-target rejection numbers below are **blind** `scope_hints=None`.)*

| Mask Source | Abstention | Split | Coverage | Selective Rib-ID Acc | Laterality (ans) | Wrong Side / Idx | Blind Non-target Rej |
|---|---|---|---:|---:|---:|---:|---:|
| `GT Mask` *(ceiling)* | OFF | `all (69)` | `100.0%` | `90.51%` (`353/390`) | `100.0%` | `0 / 37` | `0/45` (`0.00%`) |
| `GT Mask` *(ceiling)* | **ON** | `all (69)` | `71.54%` | **`99.28%`** (`277/279`) | `100.0%` | `0 / 2` | `22/45` (`48.89%`) |
| `GT Mask` *(ceiling)* | **ON** | **`val/val (11)`** | `62.34%` | **`100.0%`** (`48/48`) | `100.0%` | `0 / 0` | `3/9` (`33.33%`) |
| `SEG-S1-PRETRAIN` *(pre-VinDr FT)* | OFF | `all (69)` | `100.0%` | `83.33%` (`325/390`) | `100.0%` | `0 / 65` | `0/45` (`0.00%`) |
| `SEG-S1-PRETRAIN` *(pre-VinDr FT)* | **ON** | `all (69)` | `70.26%` | `91.24%` (`250/274`) | `100.0%` | `0 / 24` | `26/45` (`57.78%`) |
| `SEG-S1-PRETRAIN` *(pre-VinDr FT)* | **ON** | **`val/val (11)`** | `67.53%` | **`80.77%`** (`42/52`) | `100.0%` | `0 / 10` | `4/9` (`44.44%`) |
| `SEG-S1` *(after 55 VinDr epochs, best epoch 34)* | OFF | `all (69)` | `96.67%` | `24.67%` (`93/377`) | `95.23%` | `18 / 266` | `4/45` (`8.89%`) |
| `SEG-S1` *(after 55 VinDr epochs, best epoch 34)* | **ON** | `all (69)` | `25.38%` | `37.37%` (`37/99`) | `98.99%` | `1 / 61` | `43/45` (`95.56%`) |
| `SEG-S1` *(after 55 VinDr epochs, best epoch 34)* | **ON** | **`val/val (11)`** | `18.18%` | `35.71%` (`5/14`) | `100.0%` | `0 / 9` | `9/9` (`100.0%`) |

  * **Domain-Shift Diagnosis (use unseen `val/val` as primary evidence):** On the `11` unseen `val/val` CTs (`77` eligible GT boxes), switching from Stage-B `SEG-S1` to Stage-A `SEG-S1-PRETRAIN` lifts selective rib-ID accuracy from `35.71%` (`38.46%` in pre-fix Job `482472`) to **`80.77%`** (**`+45.05 pp`** blind / **`+42.31 pp`** vs Job `482472`, exact `42/52 - 5/14 = +45.0549 pp`), with `0` wrong sides. *(On `val/train` `58` CTs seen during S1 pretraining, `SEG-S1-PRETRAIN` scores `93.69%` vs `80.77%` on `val/val`, a `+12.92 pp` in-sample gap — never cite the pooled `91.24%` without stating that `80.3%` of boxes belong to `val/train`.)*
  * **DRR `Pred BBox + Pred Mask`:** `F0@0.50` (`SEG-S1`): `TP=2, FP=9, FN=433` (`AP50=0.0070`); `F0@0.50` (`SEG-S1-PRETRAIN`): `TP=2, FP=9, FN=433` (`cond_tp` ON: `1/1 = 100%`, `cov=50%`); `F1-PROJECTED@0.20162` (`SEG-S1-PRETRAIN`): `TP=1, FP=6, FN=434` (`cond_tp` ON: `0/1 ambiguous_overlap`).
* **ONE-SHOT Reserved X-Raydar Test (`188` images: `23` GT boxes, `168` negative, `0` ignore, Job `482608`):**
  * **`F0` (real-only baseline):** `AP50=0.00092`, `AP75=0.000007`, `mAP@50-95=0.00013`, `FROC=0.00000`; `@0.50`: `TP=0, FP=46, FN=23 (0.2447 fp/img)`; `@locked 0.40163`: `TP=0, FP=83, FN=23 (0.4415 fp/img)`.
  * **`F1-PROJECTED` (DRR pretrain → real):** `AP50=0.01477`, `AP75=0.013887`, `mAP@50-95=0.00984`, `FROC=0.04969` (`rec@0.025..0.5=4.35%`, `rec@1.0=13.04%`); `@0.50`: `TP=0, FP=0, FN=23`; `@locked 0.20162`: `TP=1, FP=12, FN=22` (`prec=7.69%`, `rec=4.35%`, `0.0638 fp/img`).
  * **Test Abstention Breakdown (`rib_id_accuracy=null`, no expert rib IDs):**
    * `F0@0.50` (`46` dets): `6 assigned (13.0%)`, `40 undetermined` (`ambiguous_overlap=21`, `no_candidate_within_reach=7`, `ambiguous_margin=6`, `low_association_score=6`).
    * `F0@0.40163` (`83` dets): `13 assigned (15.7%)`, `70 undetermined` (`ambiguous_overlap=40`, `ambiguous_margin=14`, `low_association_score=8`, `no_candidate_within_reach=7`, `insufficient_overlap=1`).
    * `F1@0.20162` (`13` dets): `4 assigned (30.8%)`, `9 undetermined` (`ambiguous_overlap=8`, `ambiguous_margin=1`).
  * **Single Test TP Inspection (`F1-PROJECTED@0.20162`):** `image=604802` (`paired_readers`, `IoU=0.8028`, `score=0.3118`) was marked **`undetermined: ambiguous_overlap`** (`margin=0.0155 < 0.08`) between **`R6`** (`score=0.7167, overlap=52.4%, dist=0.83 px`) and **`R3`** (`score=0.7012, overlap=59.2%, dist=25.18 px`).
  * **Visual QA:** On erect PA CXRs (`1499491.png`), `SEG-S1` aligns tightly to all 20 ribs. Portable AP radiographs with heavy parenchymal opacity (`1015023.png`) degrade erect-PA-trained `SEG-S1` masks.
* **Honest Limitations:**
  * X-Raydar has **no patient IDs** (image-level split only) and **no expert `rib_id` ground truth** (`rib_id_accuracy=null` on real CXR).
  * Small test box count (`n=23`, all `>= 32 px` after resize), single locked seed (`42`), and low absolute detector AP/FROC — `F1-PROJECTED` outperforming `F0` on the one-shot test set is an exploratory positive signal for DRR pretraining, **not** clinical validation.
  * The 4 DRR JSON SHA-256s in Section 4 are the **historical pre-fix oracle `scope_hints` outputs** from Jobs `482472`/`482608`; the blind (`scope_hints=None`) DRR matrix above was recomputed directly in memory on local CPU (no separate JSON file written to disk).
  * `extract_rib_centerline` retains integer pixel-index coordinates (no `+0.5` offset). The 1-box difference on `SEG-S1` between local CPU blind re-eval (`37/99` on `all`, `5/14` on `val/val`) and UIT-HPC H200 CUDA Job `482472` (`37/98` on `all`, `5/13` on `val/val`) reflects minor **CPU vs H200 CUDA floating-point drift** in `SEG-S1` inference, not a centerline offset change.
  * `envs/frac03` (from `requirements_frac03.txt`) requires installing `segmentation-models-pytorch`, `pydicom`, and `safetensors` if reproducing `FRAC-04` in that environment.
  * All medical images, overlays, and run artifacts remain outside Git under `.local/hpc/`.

---

## 6. Final Status & PR Checklist

- [x] Implement `matcher.py`, `abstention.py`, `inference.py`, `overlay.py`, `evaluate_frac04.py`, `run_hpc_frac04.sh`, and `tests/test_association.py`.
- [x] Execute `MODE=dev` (`Job 482472`) on UIT-HPC `small` (`1g.18gb`), verify exact parity with `FRAC-03` validation, and freeze [xraydar_val_locked_v1.json](../configs/association/xraydar_val_locked_v1.json).
- [x] Execute `MODE=final` (`Job 482608`: `SEG-S1-PRETRAIN` DRR diagnostic + ONE-SHOT reserved X-Raydar test).
- [x] Address PR #20 review findings (P0 blind DRR evaluation, P1 ignore parity / denominator / HF safetensors SHAs / dead gate cleanup / `xraydar-test` guards / doc contradictions & provenance, P2 edge cases / `O(N log N)` sweep / `envs/frac03` & dynamic thresholds).
- [x] Recompute blind (`scope_hints=None`) DRR tables & inspect `F1-PROJECTED` test TP (`image=604802`), update `docs/HANDOFF_INDEX.md` and `docs/filepath.md`, and reply/resolve PR #20 threads.
