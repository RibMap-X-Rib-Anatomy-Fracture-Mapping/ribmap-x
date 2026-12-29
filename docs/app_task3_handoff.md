# APP Task 3 — Scientific & End-to-End Validation (AI & Contributor Handoff)

* **Task ID / Scope:** `APP-03` — Scientific evidence synthesis, unified 9-sheet Excel workbook, disjoint error/abstention buckets, holdout overlay packaging, and end-to-end validation report
* **Date (UTC / Local):** `2026-12-28` (`UTC+7`)
* **Author / AI Agent:** Quốc Nguyên (`Ncyntrq`) & Antigravity Agent
* **Protocol Version:** `docs/RibMap-X_experiment_protocol.md` **v1.1** + **FRAC-XRAYDAR-v1** (`seed = 42`)
* **Git Branch & Commit SHA:** `feat/app-03-validation` (branched from `main @ 19eb16d`, includes PR #20 `FRAC-04`, PR #21 `APP-02`, PR #22 `APP-01`, PR #23 `APP-04`; PR #24 review fixes applied on this branch)
* **Status:** `DONE` *(Evidence synthesis, self-contained bundle packaging, and review-fix verification completed; see Section 1 for explicit out-of-scope items)*
* **Upstream Handoffs Read:** [eval_ablation_handoff.md](eval_ablation_handoff.md), [s1_task3_handoff.md](s1_task3_handoff.md), [frac_task2_handoff.md](frac_task2_handoff.md), [frac_task3_handoff.md](frac_task3_handoff.md), [pipeline_handoff.md](pipeline_handoff.md), [app_task1_handoff.md](app_task1_handoff.md), [app_task2_handoff.md](app_task2_handoff.md), [app_task4_handoff.md](app_task4_handoff.md)
* **Downstream Consumer(s):** SE374 final report, slide deck, defense presentation, and release QA reviewer

---

## 1. TL;DR & Scope Boundaries

* **Summary:** Consolidated all verified scientific evidence across `SEG-S0` vs `SEG-S1` (VinDr-RibCXR 49-image holdout), `DET-F0` vs `DET-F1-PROJECTED` (X-Raydar val 149 + one-shot test 188), `FRAC-02` projected label QA, blind DRR association & domain shift, `APP-01` HTTP-vs-research parity, and `APP-04` CPU/RTX 5060 benchmarks + PR #23 release checks into a single fail-closed, atomically staged off-Git bundle (`outputs/app03_validation/`).
* **In Scope (Completed & Verified):**
  * **Segmentation (`SEG-S0` vs `SEG-S1`):** Verified SHA-256 of local 49-image holdout JSONs (`980/980` `is_valid_gt=True`, `0` absent GT ribs). `SEG-S1` (stopped at `55/100` VinDr epochs, best epoch `34`) improves `47/49` images, regresses `2/49` (`holdout_041`, `holdout_036`), ties `0/49`, lifts Macro Dice `+0.1926` (`95% CI [+0.1650, +0.2186]`, `0/2000` bootstrap resamples `≤ 0` — not a calibrated two-sided p-value), cures `S0`'s `74` empty-channel collapses (`R3=25, R10=48, R7=1`), cuts `Dice < 0.50` ribs from `415` to `179`, and raises Rib ID Recall from `0.1776` to `0.6071`.
  * **Fracture Detection (`F0` vs `F1-PROJECTED`):** Compiled training, validation (`149` images, Jobs `477771`/`479260`/`482472`), and one-shot reserved test (`188` images, Job `482608`), explicitly connecting Table 2.2 with Table 1.2 (`0/23` true fractures simultaneously detected and assigned a rib ID on X-Raydar test).
  * **Association, Abstention, `FRAC-02` QA & Domain Shift:** Distinguished `GT BBox` oracle matrix vs end-to-end `Pred BBox + Pred Mask` on DRR; recorded `FRAC-02` `projection_only` status (`0/29` pilot boxes reviewed/released); recorded `SEG-S1` `val/val` domain shift (`35.71%` vs `80.77%` for `SEG-S1-PRETRAIN`, `1`-box CPU vs H200 drift).
  * **App Parity & Runtime Benchmarks (`APP-01` & `APP-04`):** Separated the `2026-12-25` isolated resolution-sweep/parity benchmark (`S1` CPU/GPU Dice `0.999360`, `S0` `0.999316`, `L5` bbox drift `0.1708 px`) from the `2026-12-26` PR #23 release checks (`S1+F1` CPU `12.97s/13.17s`, GPU `464ms/791ms`, `S0+F0` GPU `2.10s/2.76s` w/ `1,593 ms` assoc/native-PNG export, browser E2E `2.15s/4.60s`).
  * **Fail-Closed Packager & Tests:** Upgraded `scripts/build_app03_validation_workbook.py` (CWD-safe `Path(__file__).resolve().parents[1]`, canonical input SHA/parity checks, symlink/junction & `eval_dir`/`repo_root`/`cwd`/root/`--overwrite` APP-03 manifest guards before resolve, atomic staging swap, disjoint image outcome CSVs + overlapping `worst_s1` slice, dynamic bootstrap/stats, fixed `F0_SAFETENSORS_SHA` and `S1_CKPT_SHA`, declared `openpyxl>=3.1,<4` in `[eval]`), and added `tests/test_app03_validation_workbook.py` (`7/7` passed).
* **Out of Scope / Explicitly NOT Done Yet:**
  * **Multi-image live Research-vs-HTTP dev-cohort parity** (handed off in `docs/app_task1_handoff.md §6`) and **paired-input dev fixture audit** (`docs/app_task4_handoff.md §6`) were **NOT** executed in this PR; parity evidence cites `APP-01`/`APP-04` synthetic fixtures and single public CC0 `chest-pa.png`.
  * **No expert `rib_id` labels on X-Raydar** (`rib_id_accuracy = N/A`) and **no independent specialist review of `FRAC-02`'s `4,415` projected boxes** (`PENDING_EXPERT_REVIEW`).
  * **Per-image X-Raydar detection JSONs** remain on HPC (only cohort summaries and documented TP `604802` are included here).
  * **No holdout/test rerun, threshold retuning, training, hospital PACS testing, or clinical validation.**

---

## 2. Locked Decisions & Protocol Invariants (Do Not Alter)

1. **Zero Holdout/Test Reuse:** Neither the `49` VinDr-RibCXR holdout images nor the `188` X-Raydar test images were rerun, retuned, or selected on. All metrics trace directly to archived JSONs or committed handoff records.
2. **Historical `HD95`/`ASSD` Unit & Denominator Honesty:** Local `evaluation_full.json` files (`2026-12-12T11:10:10+07:00`) predate commit `03c1abe` (`13:40:05+07:00`) which added unit metadata. Values remain labeled **`historical, scale unverified`**, with explicit survivorship-bias denominator disclosure (`SEG-S0`: `n=906` non-empty ribs vs `SEG-S1`: `n=980`).
3. **Single-Seed Statistical Limits (`Protocol v1.1 §6.3`):** Bootstrap (`2,000` image-level resamples) quantifies test-set sampling variability on 2 fixed checkpoints only — not optimization/algorithmic stochasticity. Tail count `0/2000 resamples <= 0` is never claimed as a calibrated two-sided p-value.
4. **Honest `N/A` vs `—` Semantics:** `"N/A"` (highlighted yellow) is strictly reserved for missing ground truth or unavailable metrics; non-applicable scalar deltas (e.g., `TP/FP/FN` tuples) use `"—"`.
5. **Disjoint Outcome Buckets & Tag Sign Integrity:** `seg_improved_vs_s0_images.csv` (`delta > 0`), `seg_regressed_vs_s0_images.csv` (`delta < 0`), and `seg_unchanged_vs_s0_images.csv` (`delta == 0`) strictly partition all images (`47 + 2 + 0 = 49`). Positive items inside `ablation.py`'s bottom-5 `largest_regressions` receive `LOWEST_GAIN`, never `REGRESSION` or red fill. `seg_worst_s1_images.csv` is labeled explicitly as an overlapping diagnostic slice.
6. **Fail-Closed Packaging & Runtime Isolation:** `openpyxl>=3.1,<4` lives strictly in `[project.optional-dependencies].eval` (keeping `[app]` and `requirements_runtime.txt` clean). Builds stage into a sibling temp directory, verify exact input/provenance SHA-256s, and refuse stale overwrites without `--overwrite`.

---

## 3. Repository Files & Public API Contracts

| File (Repo Path) | Action | Exact Purpose & Key Symbols |
|---|---|---|
| `pyproject.toml`, `uv.lock` | Updated | Added `openpyxl>=3.1,<4` to `[project.optional-dependencies].eval` (`68` locked packages; runtime `[app]`/`requirements_runtime.txt` untouched). |
| `scripts/build_app03_validation_workbook.py` | Created / Updated | `build_package(...)`, `validate_inputs_and_parity(...)`, `build_provenance_sheet(...)`, `main(argv)`. Flags: `--repo-root`, `--eval-dir`, `--output-dir`, `--overwrite`, `--allow-unverified-inputs`, `--allow-mismatch`, `--git-baseline`. |
| `tests/test_app03_validation_workbook.py` | Created | `7` synthetic offline tests verifying 9 sheets, CWD safety, `REGRESSION`/`LOWEST_GAIN`/`UNCHANGED`, `int` rib deltas, `S0_FP`, dynamic bootstrap/formats, disjoint buckets, atomic overwrite + unrecognized/`eval_dir`/`cwd`/root/symlink rejection via `main()`, SHA/provenance/missing-file/overlay/parity fail-closed guards, and `DOCUMENTED_DET_ASSOC_CASES` SHAs. |
| `docs/app03_validation_report.md` | Created | Full Vietnamese scientific validation report (training/val/test/ablation, survivorship bias, conditional Wrong Index, DRR `GT BBox` vs E2E, X-Raydar `0/23` TP+assigned, `FRAC-02` QA, domain gap, `APP-01`/`APP-04` split benchmarks, `Protocol v1.1 §6.3` limits). |
| `docs/app_task3_handoff.md` | Created | This handoff document (all 6 template sections). |
| `docs/HANDOFF_INDEX.md`, `docs/filepath.md` | Updated | Registered `APP-03` (`9 sheets`) in Section 1 & off-Git bundle row in Section 2; added `APP-03` table in `docs/filepath.md`. |

### Minimal Reproducible Command (Run from Any Working Directory)

```bash
# 1. Install [eval] extra (provides openpyxl; runtime [app] stays minimal)
pip install -e '.[eval]'

# 2. Required local off-Git inputs under outputs/evaluation/:
#    s0_holdout/evaluation_full.json        (SHA-256: a99bd54c...f9ca)
#    s1_holdout/evaluation_full.json        (SHA-256: fcbe5b62...bd72)
#    ablation_holdout/ablation_report.json  (SHA-256: be313d74...dab5)
#    ablation_holdout/{ablation_summary.md, paired_per_image.csv, overlays/*.png}

# 3. Build self-contained bundle atomically (fails closed on missing/mismatched files)
python scripts/build_app03_validation_workbook.py --overwrite --git-baseline 19eb16d
```

---

## 4. Off-Git External Artifacts, Checksums & Data Provenance

> **Never commit `.xlsx`, `.csv`, `.png`, `.json` outputs inside `outputs/` to GitHub.** Upload the unified `outputs/app03_validation/` directory only to restricted team storage (Google Drive).

| Artifact Name | Location (Off-Git) | Size | Exact SHA-256 | Contents / Scope |
|---|---|---|---|---|
| `ribmapx_app03_validation.xlsx` | `outputs/app03_validation/` *(Drive: `<PENDING_UPDATE_FILE_ID>`)* | `281,645 B` | `703fceadc707ecc8b6a11f7351bae4f3ce5fc9f4aeea8db63321a62987cd92ec` | 9 sheets (`01_Overview_Metrics` .. `09_Error_Buckets_Abstention`), full 64-char SHAs |
| `manifest.json` & `SHA256SUMS.txt` | `outputs/app03_validation/` *(Drive: `<PENDING_UPDATE_FILE_ID>`)* | Per run (`35` payload files) | Verified via `SHA256SUMS.txt` (`35/35 OK, 0 BAD`) | Regenerated per build alongside the `.xlsx` (timestamps inside `.xlsx` change hashes on rebuild) |
| `s0_holdout/evaluation_full.json` | `outputs/evaluation/` (copied into `01_segmentation/`) | `372,762 B` | `a99bd54c7bb842f9dfe0d1b36c2bdff3e07df782cd1310d8f6a9eef8e820f9ca` | 49 VinDr holdout images, `980/980` valid ribs (`SEG-S0-42-001`) |
| `s1_holdout/evaluation_full.json` | `outputs/evaluation/` (copied into `01_segmentation/`) | `379,800 B` | `fcbe5b627c01fd676c5931c34eb28ccf07fffdc900a79a1f24f32f7c2810bd72` | 49 VinDr holdout images, `980/980` valid ribs (`SEG-S1-42-001`) |
| `ablation_holdout/ablation_report.json` | `outputs/evaluation/` (copied into `01_segmentation/`) | `37,014 B` | `be313d74a671c3caf179e7ad53d0c1724b0687bac61663318eab41fb2c9ddab5` | Paired bootstrap (2,000 resamples, image-level, 49 units) |
| `ablation_holdout/paired_per_image.csv` | `outputs/evaluation/` (copied into `01_segmentation/`) | `10,380 B` | `942d5123566bbcb0c5f408d5b57abee98fba386a84a30ff9a7467ee3cdffdd31` | 49 paired holdout rows |
| `03_overlays/*.png` | `outputs/app03_validation/03_overlays/` | `13` PNGs | Per-file in `overlay_index.csv` & `SHA256SUMS.txt` | Side-by-side `GT \| SEG-S0 \| SEG-S1` on original CXR |

---

## 5. Verification Evidence & Known Limitations

Observed on `feat/app-03-validation` (`Python 3.12.10`, `openpyxl 3.1.5`, `uv 0.12.23`):
* `uv lock` → `Resolved 68 packages` (`Added et-xmlfile v2.0.0`, `Added openpyxl v3.1.5`).
* `ruff check scripts/build_app03_validation_workbook.py tests/test_app03_validation_workbook.py` → **`All checks passed!`**
* `ruff format --check ...` → formatted cleanly.
* `python -m pytest -q tests/test_app03_validation_workbook.py` → **`7 passed in 4.74s`**.
* `python scripts/build_app03_validation_workbook.py --overwrite --git-baseline 19eb16d` → **`35 files + manifest.json + SHA256SUMS.txt`**, **`SHA256SUMS: 35/35 OK, 0 BAD`**, `08_Checksums_Provenance`: `0 MISMATCH, 0 MISSING`.
* Disjoint buckets verified on real 49-image holdout: `improved=47`, `regressed=2`, `unchanged=0` (`47+2+0=49`), `worst_s1=5` (diagnostic slice), `s0_fn=74`, `s1_fn=0`, `seg_fp=0`, `s0_low_dice=415`, `s1_low_dice=179`.
* **Limitations:** See Section 1 (`Out of Scope`) and `docs/app03_validation_report.md §5`.

---

## 6. Downstream Next Steps & Action Checklist

- [ ] Upload the refreshed `outputs/app03_validation/` bundle to restricted team Google Drive and replace `<PENDING_UPDATE_FILE_ID>` in this file and `docs/HANDOFF_INDEX.md`.
- [ ] Review PR #24 updates, merge into `main`, and verify `7/7` CI checks pass.
- [ ] Pull metrics/tables from `docs/app03_validation_report.md` and `ribmapx_app03_validation.xlsx` directly into the SE374 final report and defense slides, keeping all `Protocol v1.1 §6.3` single-seed, `scale unverified`, and `N/A` caveats intact.
- [ ] Optional follow-up: run multi-image live `RibMapXPipeline`-vs-HTTP parity on authorized development cohorts (VinDr internal val / X-Raydar val) and clinical reader review of `FRAC-02` / X-Raydar `rib_id`.
