# APP-03 — Scientific & End-to-End Validation (Handoff)

- **Task / Owner:** `APP-03`, Quốc Nguyên
- **Date:** 2026-12-26 (UTC+7)
- **Protocol:** `docs/RibMap-X_experiment_protocol.md` v1.1 + `FRAC-XRAYDAR-v1`, locked seed `42`
- **Git Baseline:** `a4109e6` (`main` — includes PR #20 `FRAC-04`, PR #21 `APP-02`, PR #22 `APP-01`)
- **Status:** `DONE` *(All official S0/S1, F0/F1 val & one-shot test, blind DRR association, domain-shift, failure analysis, and APP-01 parity results compiled into the unified Excel workbook and report)*
- **Upstream Handoffs Read:** `docs/eval_ablation_handoff.md`, `docs/s1_task3_handoff.md`, `docs/frac_task2_handoff.md`, `docs/frac_task3_handoff.md`, `docs/pipeline_handoff.md`, `docs/app_task1_handoff.md`, `docs/app_task2_handoff.md`

---

## 1. TL;DR & Scope Boundaries

Compiled the complete, evidence-bounded **APP-03** scientific validation package synced with `main @ a4109e6`:
- **Segmentation (`SEG-S0` vs `SEG-S1`):** Local SHA-256 verified on all 49 VinDr-RibCXR holdout images (980 image×rib rows). `SEG-S1` improves `47/49` images (`+0.1926` Macro Dice, 95% CI `[+0.1650, +0.2186]`, `p < 0.0005`), cures `S0`'s `R3`/`R10` collapse (`74 -> 0` undefined HD95), and raises Rib ID Recall from `0.1776` to `0.6071`.
- **Fracture Detection (`F0` vs `F1-PROJECTED`):** Compiled X-Raydar validation (`149` images, Jobs `477771`/`479260`/`482472`) and one-shot reserved test (`188` images, Job `482608`). `F1-PROJECTED` outperforms `F0` on test (`FROC 0.04969 vs 0.00000`, `AP50 0.01477 vs 0.00092`, `1/12/22` vs `0/83/23` at locked thresholds), though absolute scores remain far below clinical readiness.
- **Association, Abstention & Domain Shift:** Integrated blind DRR matrix (`scope_hints=None`, `val/val`: `SEG-S1-PRETRAIN 80.77%` vs `SEG-S1 35.71%`, `+45.05 pp`) and real-CXR abstention audit (single test TP `image=604802` correctly flagged `undetermined: ambiguous_overlap` between `R6` and `R3`).
- **App Parity (`APP-01`):** Recorded `439/439` passing automated tests and live CC0 `chest-pa.png` parity across all 4 pinned Hugging Face models.

**Explicitly Marked `N/A` / Deferred:**
- Real-CXR `rib_id_accuracy` on X-Raydar: **`N/A`** (no expert ground-truth rib IDs).
- GPU latency/VRAM benchmarking and headless Playwright browser suite on packaged runtime: deferred to **`APP-04`**.

---

## 2. Repository Files & Local Artifacts

| File | Location | Responsibility |
|---|---|---|
| `scripts/build_app03_validation_workbook.py` | Git-tracked | Builds the 8-sheet Excel workbook and SHA-256 manifest from verified local JSONs and committed handoff docs. |
| `docs/app03_validation_report.md` | Git-tracked | Full APP-03 scientific validation report, failure analysis, domain-shift diagnosis, and recommendations. |
| `docs/app_task3_handoff.md` | Git-tracked | This handoff document. |
| `outputs/app03_validation/ribmapx_app03_validation.xlsx` | Off-Git | Unified 8-sheet workbook (`01_Overview_Metrics` .. `08_Checksums_Provenance`). |
| `outputs/app03_validation/manifest.json` | Off-Git | Workbook SHA-256 and verified input JSON digests. |

---

## 3. Reproducing the Workbook

```bash
python scripts/build_app03_validation_workbook.py --output-dir outputs/app03_validation
```

Verification: `ruff check` and `ruff format --check` pass, LF line endings (`CR=0`), zero medical images/checkpoints/`.xlsx` tracked in Git.
