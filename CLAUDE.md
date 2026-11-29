<!-- Single Source of Truth: See AGENTS.md -->
# CLAUDE.md

Please refer to [AGENTS.md](AGENTS.md) for the primary guidelines, non-negotiable invariants, skills routing map, and engineering standards for RibMap-X.

## Mandatory Multi-Agent Context & Task Handoff Rules

1. **At Session Start (Auto-Read):** Before planning or editing code, automatically read [docs/HANDOFF_INDEX.md](docs/HANDOFF_INDEX.md), [docs/filepath.md](docs/filepath.md), and all upstream `docs/*handoff*.md` files (plus scan `docs/` for any newer `*_handoff*.md` files) so you inherit 100% verified project context.
2. **At Task Completion (Auto-Handoff):** Before concluding any finished task or merging to `main`, create/update `docs/<track>_task<N>_handoff.md` (or `docs/<scope>_handoff.md`) following [docs/HANDOFF_TEMPLATE.md](docs/HANDOFF_TEMPLATE.md), update [docs/HANDOFF_INDEX.md](docs/HANDOFF_INDEX.md) and [docs/filepath.md](docs/filepath.md), verify `LF` line endings + `ruff` + `pytest`, and keep all medical data/weights off GitHub (documenting Drive/HPC URIs and SHA-256s in the handoff file).
