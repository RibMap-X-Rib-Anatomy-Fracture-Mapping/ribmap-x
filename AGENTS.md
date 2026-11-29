# AGENTS.md — RibMap-X Multi-Agent Guidelines

Guidelines for AI agents (Antigravity, Codex, Orca, Cursor, Claude Code) working on **RibMap-X** (UIT SE374).

---

## 1. Project Overview & Research Mission

RibMap-X evaluates whether **CT-derived DRR (Digitally Reconstructed Radiograph) pretraining** improves rib segmentation, anatomical numbering (R1–R10, L1–L10), and fracture detection on real chest X-rays compared to direct real-image training.

* **SEG-S0 (Baseline)**: ImageNet initialization → Fine-tune on real VinDr-RibCXR.
* **SEG-S1 (Ablation)**: ImageNet initialization → Pretrain on RibSeg v2 DRR → Fine-tune on identical VinDr-RibCXR.
* **Protocol & Source of Truth**: Follow [RibMap-X_experiment_protocol.md](docs/RibMap-X_experiment_protocol.md) v1.1 and [s0.yaml](configs/segmentation/s0.yaml). Never improvise divergent hyperparameters.

---

## 2. Non-Negotiable Invariants

All agents must strictly uphold these engineering and scientific invariants:

1. **Architecture & Activation**:
   * Architecture: `U-Net++` with `EfficientNet-B0` encoder (ImageNet weights).
   * Output: `20 independent sigmoid channels` for labels `[R1..R10, L1..L10]`.
   * **NEVER use Softmax**: Ribs anatomically overlap in 2D projection; softmax introduces false competition.
2. **Loss Function**:
   * Exact formulation: `0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss`.
3. **Data Isolation (Anti-Leakage) & Test Holdout Integrity**:
   * **49 official holdout images** in VinDr-RibCXR are reserved **strictly for one final test**.
   * Internal validation must use the frozen 80/20 split on the remaining 196 images, grouped by patient ID (seed 42).
   * **NEVER train, validate, tune DRR projection angles/parameters, or select checkpoints using the 49 test holdout images**.
4. **Locked Seed & S0/S1 Parity**:
   * Protocol v1.1 locks **single seed 42** for both S0 and S1 training and evaluation.
   * **S1 Workflow**: ImageNet init → DRR pretrain (seed 42) → VinDr-RibCXR fine-tune (seed 42).
   * **NEVER initialize S1 from S0 checkpoint**: S0 is already fine-tuned on real data; reusing S0 would violate ablation independence.
   * Real split, architecture, preprocessing, augmentations, hyperparameters, and metrics remain 100% identical between S0 and S1.
5. **Data Privacy & Git Cleanliness**:
   * **NEVER commit medical images** (`.dcm`, `.nii`, `.nrrd`, `.png`, `.jpg`).
   * **NEVER commit model checkpoints** (`.pth`, `.ckpt`, `.pt`, `.safetensors`).
   * GitHub stores code, configs, tests, and documentation only.

---

## 3. Skills Routing Table

When assigned specific tasks, read and apply the corresponding skill guide:

| Task / Domain | Skill Location | Key Focus |
|---|---|---|
| **DICOM I/O & CXR Parsing** | `.agents/skills/pydicom/SKILL.md` | Monochrome1 inversion, windowing, pixel scaling |
| **CT DRR Simulation** | `.agents/skills/drr-simulation/SKILL.md` | Ray-casting, Beer-Lambert projection, 20-channel projection |
| **Metrics Calculation** | `.agents/skills/rib-metrics/SKILL.md` | Macro Dice, IoU, HD95, ASSD per channel |
| **PyTorch / Training Loop** | `.agents/skills/pytorch-lightning/SKILL.md` | LightningModule, gradient accumulation (effective batch 16) |
| **GPU & AMP Optimization** | `.agents/skills/optimize-for-gpu/SKILL.md` | CUDA AMP, memory budgeting, gradient scaling |
| **EDA & Dataset Audit** | `.agents/skills/exploratory-data-analysis/SKILL.md` | Split verification, label integrity, missingness audit |
| **Ablation Statistics** | `.agents/skills/statistical-analysis/SKILL.md` | Paired t-test, Wilcoxon, confidence intervals ($\Delta\text{Dice}$) |
| **Paper / Report Writing** | `.agents/skills/scientific-writing/SKILL.md` | Methodology drafting, claim-evidence provenance |
| **Visuals & Overlays** | `.agents/skills/scientific-visualization/SKILL.md` | Publication-ready multi-panel overlays, loss curves |

---

## 4. Code Standards & Git Workflow

* **Code Style**: Python 3.11+, typed annotations, formatted with `ruff format`, checked with `ruff check`.
* **Testing**: Run `pytest tests/` before opening a pull request.
* **Branch Strategy**:
  * `main`: Protected, deployable/reproducible code only.
  * Feature branches: `feat/seg-s0`, `feat/drr-simulation`, `feat/seg-s1`, `feat/fracture-det`.
* **Run Artifacts**: Output run configs, locked seed (`42` under Protocol v1.1; historical S0 runs retain seed provenance), git commit hash, and split SHA-256 to `experiments/runs/`.

---

## 5. Mandatory Multi-Agent Context & Task Handoff Protocol

Every AI agent (Antigravity, Codex, Claude Code, Cursor, Copilot, Gemini CLI, Orca) and contributor **MUST** follow this closed-loop handoff workflow so cross-member sessions never lose context, duplicate work, or guess conventions:

1. **On Session Start — Automatic Context Bootstrap (READ FIRST):**
   Before planning, answering architectural questions, or editing any file, automatically read in order:
   1. [AGENTS.md](AGENTS.md) and [docs/RibMap-X_experiment_protocol.md](docs/RibMap-X_experiment_protocol.md) (`v1.1`).
   2. [docs/HANDOFF_INDEX.md](docs/HANDOFF_INDEX.md) — master registry of completed/active tasks, upstream-to-downstream dependencies, external Google Drive / HF / HPC artifact links, and canonical SHA-256 checksums.
   3. [docs/filepath.md](docs/filepath.md) — module layout, ownership, and data/tensor/checkpoint contracts.
   4. All relevant upstream `docs/*handoff*.md` files (e.g., [docs/task1_handoff.md](docs/task1_handoff.md), [docs/s1_task1_handoff.md](docs/s1_task1_handoff.md), [docs/s1_task2_handoff.md](docs/s1_task2_handoff.md)) and referenced telemetry reports (e.g., [docs/s1_drr_hpc_run_report.json](docs/s1_drr_hpc_run_report.json)). Always scan `docs/` for any newer `*_handoff*.md` files not yet listed in the index.
   * **Zero-Guesswork Rule:** Never invent or re-derive label orders, NIfTI/PA axes, split partitions, SHA-256 hashes, Drive/HPC URIs, or checkpoint loading rules that are already locked in an upstream handoff doc.

2. **On Task Completion — Mandatory Handoff Creation (WRITE BEFORE PUSH/MERGE TO `main`):**
   Whenever finishing a task, milestone, or PR-ready feature, BEFORE declaring the task complete or pushing/merging to `main`, you **MUST**:
   1. Create (or update) a dedicated Markdown handoff file inside `docs/` using [docs/HANDOFF_TEMPLATE.md](docs/HANDOFF_TEMPLATE.md) and naming it:
      `docs/<track>_task<N>_handoff.md` (examples: `docs/s0_task3_handoff.md`, `docs/s1_task3_handoff.md`, `docs/frac_task1_handoff.md`), or `docs/<scope>_handoff.md` for cross-track milestones (`docs/eval_ablation_handoff.md`, `docs/pipeline_handoff.md`).
   2. Fill all template sections honestly with **maximum reproducible context**: scope boundaries (done vs NOT done), locked invariants, modified files + exact Python API / tensor / checkpoint contracts, external off-Git artifact URIs/Drive `FILE_ID`s + SHA-256 checksums + 1-command staging snippets, directly observed `pytest`/`ruff`/GPU telemetry, and an actionable checklist for the next teammate's AI.
   3. Register/update the task row and external artifact table in [docs/HANDOFF_INDEX.md](docs/HANDOFF_INDEX.md), and update [docs/filepath.md](docs/filepath.md) if new files or public APIs were added.
   4. **Keep Git Clean:** NEVER embed or commit images (`.png`, `.nii.gz`, `.dcm`), checkpoints (`.pt`, `.pth`, `.ckpt`), archives (`.zip`, `.tar.gz`), or files inside `data/`, `outputs/`, `models/`, or `experiments/runs/`. Ensure `LF` line endings (per `.gitattributes`), `ruff check`, `ruff format --check`, and `pytest -q tests` pass before committing and pushing/merging to `main`.
