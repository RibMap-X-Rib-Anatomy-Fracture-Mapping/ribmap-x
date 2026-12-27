# APP-03 — Scientific & End-to-End Validation (Handoff)

- **Task / Owner:** `APP-03`, Quốc Nguyên
- **Date:** 2026-12-27 (UTC+7)
- **Protocol:** `docs/RibMap-X_experiment_protocol.md` v1.1 + `FRAC-XRAYDAR-v1`, locked seed `42`
- **Git Baseline:** `19eb16d` (`main` — includes PR #20 `FRAC-04`, PR #21 `APP-02`, PR #22 `APP-01`, PR #23 `APP-04`)
- **Status:** `DONE` *(Synced with PR #23 `APP-04` corrections, CPU/RTX 5060 benchmarks, and system tests; all official S0/S1, F0/F1 val & one-shot test, blind DRR association, domain-shift, failure analysis, and APP-01/04 evidence compiled)*
- **Upstream Handoffs Read:** `docs/eval_ablation_handoff.md`, `docs/s1_task3_handoff.md`, `docs/frac_task2_handoff.md`, `docs/frac_task3_handoff.md`, `docs/pipeline_handoff.md`, `docs/app_task1_handoff.md`, `docs/app_task2_handoff.md`, `docs/app_task4_handoff.md`

---

## 1. TL;DR & Scope Boundaries

Compiled the complete, evidence-bounded **APP-03** scientific validation package synced with `main @ 19eb16d` (PR #23 `APP-04`):
- **Segmentation (`SEG-S0` vs `SEG-S1`):** Local SHA-256 verified on all 49 VinDr-RibCXR holdout images (`980/980` `is_valid_gt=True`, `0` missing labels). `SEG-S1` (stopped at `55/100` VinDr epochs, best epoch `34`) improves `47/49` images (`+0.1926` Macro Dice, 95% CI `[+0.1650, +0.2186]`, `0/2000` bootstrap resamples `≤ 0` — not a calibrated two-sided p-value), cures `S0`'s `R3`/`R10` collapse (`74 -> 0` undefined HD95), and raises Rib ID Recall from `0.1776` to `0.6071`. Archived `evaluation_full.json` files (`2026-12-12T11:10:10+07:00`) predate commit `03c1abe` (`13:40:05+07:00`), so `HD95`/`ASSD` scale is honestly marked **`historical, scale unverified`** (holdout NOT rerun).
- **Fracture Detection (`F0` vs `F1-PROJECTED`):** Compiled X-Raydar validation (`149` images, Jobs `477771`/`479260`/`482472`) and one-shot reserved test (`188` images, Job `482608`). `F1-PROJECTED` outperforms `F0` on test (`FROC 0.04969 vs 0.00000`, `AP50 0.01477 vs 0.00092`, `1/12/22` vs `0/83/23` at locked thresholds), though absolute scores remain far below clinical readiness.
- **Association, Abstention & Domain Shift:** Integrated blind DRR matrix (`scope_hints=None`, `val/val`: `SEG-S1-PRETRAIN 80.77%` vs `SEG-S1 35.71%`, `+45.05 pp`) and real-CXR abstention audit (single test TP `image=604802` correctly flagged `undetermined: ambiguous_overlap` between `R6` and `R3`).
- **App Parity & Runtime Benchmarks (`APP-01` & `APP-04`):** Recorded `439/439` (`APP-01`) and `473/473` (`APP-04`) passing tests, live CC0 `chest-pa.png` parity, CPU vs RTX 5060 pixel-wise Dice (`S1: 0.999360`, `S0: 0.999316`, `L5` bbox drift `0.1708 px`), latency (`S1+F1` GPU `483 ms` direct / `765 ms` HTTP vs CPU `13.34 s`), and non-root Docker verification.

**Explicitly Marked `N/A` / Unverified:**
- Real-CXR `rib_id_accuracy` on X-Raydar: **`N/A`** (no expert ground-truth rib IDs).
- Historical `HD95`/`ASSD` distance units: **`scale unverified`** (archived JSON predates `03c1abe` unit metadata).
- Hospital PACS, clinical validation, and target demo machine rehearsal remain outside this task.

---

## 2. Repository Files & Local Artifacts

| File | Location | Responsibility |
|---|---|---|
| `scripts/build_app03_validation_workbook.py` | Git-tracked | Builds the self-contained `outputs/app03_validation/` package (9-sheet Excel workbook, `01_segmentation/`, `02_error_buckets/`, `03_overlays/`, `04_reports_and_metadata/`, `README.md`, `manifest.json`, `SHA256SUMS.txt`). |
| `docs/app03_validation_report.md` | Git-tracked | Full APP-03 scientific validation report (training/val/test/ablation, FRAC-02 label QA, abstention table, failure analysis, domain-shift, APP-01/04 parity & benchmarks). |
| `docs/app_task3_handoff.md` | Git-tracked | This handoff document. |
| `outputs/app03_validation/` | Off-Git | Unified self-contained validation bundle ready for restricted team Drive upload (`ribmapx_app03_validation.xlsx` 9 sheets, error-bucket CSVs, 13 holdout overlays, `README.md`, `manifest.json`, `SHA256SUMS.txt`). |

---

## 3. Reproducing the Workbook

```bash
python scripts/build_app03_validation_workbook.py --output-dir outputs/app03_validation
```

Verification: `ruff check` and `ruff format --check` pass, LF line endings (`CR=0`), zero medical images/checkpoints/`.xlsx` tracked in Git.
