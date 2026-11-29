## Summary

* **Track / Task ID:** `<e.g. SEG-S1 Task 3>`
* **Handoff Document Added / Updated:** `docs/<track>_task<N>_handoff.md`
* **Registry Updated:** `docs/HANDOFF_INDEX.md` & `docs/filepath.md`

## Multi-Agent & Protocol v1.1 Checklist

- [ ] Read `AGENTS.md`, `docs/HANDOFF_INDEX.md`, `docs/filepath.md`, and upstream `docs/*handoff*.md` before making changes.
- [ ] Preserved Protocol v1.1 invariants (20 independent sigmoid channels `R1..R10, L1..L10`, zero softmax/argmax, locked `seed=42`, `SEG-S1` never initialized from `SEG-S0`, 49 official VinDr holdout images untouched).
- [ ] Created/updated `docs/<track>_task<N>_handoff.md` using `docs/HANDOFF_TEMPLATE.md` and updated `docs/HANDOFF_INDEX.md` + `docs/filepath.md`.
- [ ] Documented any external Drive / HF / HPC artifacts, `FILE_ID`s, and SHA-256 checksums inside the handoff doc (zero medical images, checkpoints, or archives committed to Git).
- [ ] Passed `ruff check src scripts tests`, `ruff format --check src scripts tests`, and `pytest -q tests`.
