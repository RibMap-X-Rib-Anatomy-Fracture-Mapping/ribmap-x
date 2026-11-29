# GitHub Copilot Instructions — RibMap-X

Follow [`AGENTS.md`](../AGENTS.md) as the single source of truth for all project invariants, code style, and workflows.

## Mandatory Multi-Agent Context & Handoff Protocol

1. **Before starting any task or making code edits:** Read [`docs/HANDOFF_INDEX.md`](../docs/HANDOFF_INDEX.md), [`docs/filepath.md`](../docs/filepath.md), and all upstream `docs/*handoff*.md` files (plus scan `docs/` for any unindexed `*_handoff*.md` files) so you have full verified context without guessing conventions, splits, hashes, or off-Git data URIs.
2. **Before completing any task or pushing/merging to `main`:** Author or update `docs/<track>_task<N>_handoff.md` (or `docs/<scope>_handoff.md`) using [`docs/HANDOFF_TEMPLATE.md`](../docs/HANDOFF_TEMPLATE.md), register it in [`docs/HANDOFF_INDEX.md`](../docs/HANDOFF_INDEX.md), and update [`docs/filepath.md`](../docs/filepath.md).
3. Never commit medical images (`.nii.gz`, `.dcm`, `.png`, `.npz`), weights (`.pt`, `.pth`, `.ckpt`), archives (`.zip`, `.tar.gz`), or files inside `data/`, `models/`, `outputs/`, or `experiments/runs/`. Document off-Git Google Drive / HF / HPC links and SHA-256 checksums inside the handoff Markdown file instead.
