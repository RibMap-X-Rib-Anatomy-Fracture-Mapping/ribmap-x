# <Track> Task <N> — <Short Title> (AI & Contributor Handoff)

> **File Naming Rule:** Save inside `docs/` as `docs/<track>_task<N>_handoff.md`
> (examples: `docs/s0_task3_handoff.md`, `docs/s1_task3_handoff.md`, `docs/frac_task1_handoff.md`)
> or `docs/<scope>_handoff.md` for cross-track milestones (`docs/eval_ablation_handoff.md`, `docs/pipeline_handoff.md`).
> Immediately register this file in `docs/HANDOFF_INDEX.md` and update `docs/filepath.md` before pushing/merging to `main`.

* **Task ID / Scope:** `<e.g. SEG-S1 Task 3 — DRR Pretraining & VinDr Fine-tuning>`
* **Date (UTC / Local):** `<YYYY-MM-DD>`
* **Author / AI Agent:** `<Member Name + Agent if applicable>`
* **Protocol Version:** `docs/RibMap-X_experiment_protocol.md` **v1.1**
* **Git Branch & Commit SHA:** `<branch> @ <short-sha>`
* **Status:** `<IN_PROGRESS | READY_FOR_HANDOFF | DONE | BLOCKED>`
* **Upstream Handoffs Read:** `<e.g. docs/task1_handoff.md, docs/s1_task1_handoff.md, docs/s1_task2_handoff.md>`
* **Downstream Consumer(s):** `<Who / which task depends on this handoff next>`

---

## 1. TL;DR & Scope Boundaries

* **Summary (2–4 sentences):** Explain clearly what problem this task solved, the architectural approach, and the concrete milestone achieved.
* **In Scope (Completed & Verified):**
  * Bullet list of completed modules, scripts, configs, runs, or datasets.
* **Out of Scope / Explicitly NOT Done Yet:**
  * Bullet list of anything downstream members must NOT assume is done (e.g., holdout evaluation not yet run, multi-GPU AMP not tested, fracture head untouched).

---

## 2. Locked Decisions & Protocol Invariants (Do Not Alter)

List every design choice locked in this task that downstream tasks must preserve to stay scientifically comparable under Protocol v1.1 (`seed = 42`, `S0/S1` parity, anti-leakage, `20` independent sigmoid channels `R1..R10, L1..L10`, zero argmax/softmax):

1. `<Decision / invariant 1 + rationale>`
2. `<Decision / invariant 2 + rationale>`
3. `<Known edge cases handled & subtle gotchas downstream code must respect>`

---

## 3. Repository Files & Public API Contracts

| File (Repo Path) | Action (`Created` / `Updated`) | Exact Purpose & Key Symbols |
|---|---|---|
| `src/ribmapx/...` | `<Created / Updated>` | `<Classes, functions, signatures>` |
| `configs/...` | `<Created / Updated>` | `<Config keys locked>` |
| `scripts/...` | `<Created / Updated>` | `<CLI entrypoint & flags>` |
| `tests/...` | `<Created / Updated>` | `<Test coverage summary>` |

### Input / Output & Tensor Contract (Copy-Paste Reference for AI Agents)

Document exact data shapes, dtypes, dictionary keys, normalization rules, or checkpoint keys:

```python
# Example minimal usage / contract snippet verified against actual code
```

---

## 4. Off-Git External Artifacts, Checksums & Data Provenance

> **Never commit `.nii/.nii.gz/.dcm/.png/.npz/.pt/.ckpt/.zip/.tar.gz` or `data/`/`outputs/`/`experiments/runs/` to GitHub.**
> Record external locations, URIs, and SHA-256 hashes here so every teammate can download and verify reproducibly.

| Artifact Name | Location (Google Drive `FILE_ID` / HF Repo / HPC Path) | Size | Exact SHA-256 | Contents / Split Scope |
|---|---|---|---|---|
| `<artifact>` | `<gdrive:... or hf:... or /datastore/...>` | `<MB/GB>` | `<64-hex sha256>` | `<e.g. 516 train, 130 val, best.pt>` |

* **Split / Manifest Hashes (if applicable):**
  * `split_sha256` / `core_partitions_sha256` / `manifest_sha256` / `camera_config_sha256`: `<exact values>`
* **Excluded / Quarantined Cases (if applicable):**
  * List any excluded IDs and verified reasons (`<ID>: <reason>`).
* **1-Command Staging / Verification Commands (Local, Colab, HPC):**

```bash
# Paste exact tested command(s) for teammates to pull/extract/verify external artifacts
```

---

## 5. Verification Evidence & Known Limitations

State **only directly observed** checks run on the final committed state:

* **Automated Tests:** `<e.g. pytest -q tests -> N passed in X.XXs>`
* **Lint & Formatting:** `<e.g. ruff check src scripts tests; ruff format --check src scripts tests; compileall>`
* **Run / Experiment Telemetry (if applicable):**
  * Hardware: `<GPU/CPU, VRAM, CUDA/Torch versions>`
  * Key validation metrics (`val_macro_dice`, `best_epoch`, loss, throughput — never mix validation scores with test holdout scores): `<numbers>`
  * Run artifact path (local/Drive): `<e.g. experiments/runs/<RUN_ID>/`
* **Honest Limitations / Not Yet Verified:**
  * `<Explicitly note anything synthetic-only, CPU-only, or deferred to next task>`

---

## 6. Downstream Next Steps & Action Checklist

Concrete, ordered checklist for the next contributor and their AI agent:

- [ ] Run `git pull origin main` and read `docs/HANDOFF_INDEX.md` + this handoff doc.
- [ ] Download / verify external artifacts listed in Section 4 (confirm SHA-256).
- [ ] `<Step 3 specific to next task>`
- [ ] `<Step 4 specific to next task>`
- [ ] Before finishing the next task: create `docs/<next_track>_task<M>_handoff.md` using `docs/HANDOFF_TEMPLATE.md`, update `docs/HANDOFF_INDEX.md` and `docs/filepath.md`, run `ruff` + `pytest`, and push/merge to `main`.
