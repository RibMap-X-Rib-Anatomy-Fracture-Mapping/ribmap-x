# RibMap-X — Hugging Face Model Card Sync & Governance Audit

**Date:** `2026-12-25` · **Release:** `v1.0.0` · **Protocol:** `docs/RibMap-X_experiment_protocol.md` v1.1 + `FRAC-XRAYDAR-v1`

## 1. Live Hub Repository Audit (`configs/association/frac04.yaml`)

Audited via `python scripts/sync_hf_model_cards.py --audit` against the pinned revisions used by `RibMapXPipeline.from_registry(...)`:

| Model ID | HF Repository | Visibility | Pinned SHA Matches `main` | Files | Prior Issues Found |
|---|---|---|---|---|---|
| **`SEG-S1`** *(default)* | `ribmap-x-team/rib-seg-drr-ft` | **Private** (`HF_TOKEN`) | Yes (`28a3dd4c...3029`) | `.gitattributes`, `README.md`, `config.json`, `experiment.json`, `model.safetensors` | Model card still marked holdout results as `PROVISIONAL / PR #16 unmerged`. |
| **`SEG-S0`** | `ribmap-x-team/rib-seg-no-drr` | **Private** (`HF_TOKEN`) | Yes (`7f1ae11a...16e6`) | `.gitattributes`, `README.md`, `best.pt`, `last.pt`, `resolved_config.yaml`, `run_metadata.json` | Empty `README.md` with default `license: apache-2.0` tag (inappropriate pending VinDr DUA review). |
| **`F0`** | `ribmap-x-team/rib-frac-det-f0` | **Public** | Yes (`46e75daf...76a9`) | `.gitattributes`, `README.md`, `SHA256SUMS`, `config.json`, `experiment.json`, `metrics.json`, `model.safetensors` | Stated reserved test "has yet to be evaluated" (Job `482608` is completed). |
| **`F1-PROJECTED`** *(app default)* | `ribmap-x-team/rib-frac-det-f1-projected` | **Public** | Yes (`7e85030a...74f2`) | `.gitattributes`, `README.md`, `SHA256SUMS`, `config.json`, `experiment.json`, `metrics.json`, `model.safetensors` | Stated reserved test "has yet to be evaluated" (Job `482608` is completed). |

## 2. Synchronized Model Card Pull Requests (Opened Safely — Weights & Pinned SHAs Unchanged)

To avoid silently moving pinned `hf_revision` SHAs on `main` or changing repository visibility without team review, `python scripts/sync_hf_model_cards.py --create-pr` opened **4 Pull Requests** on Hugging Face Hub backed by Git-tracked sources in `docs/model_cards/`:

| Model ID | Source File (Git) | Hugging Face PR |
|---|---|---|
| `SEG-S1` | [docs/model_cards/rib-seg-drr-ft.md](model_cards/rib-seg-drr-ft.md) | [rib-seg-drr-ft PR #1](https://huggingface.co/ribmap-x-team/rib-seg-drr-ft/discussions/1) |
| `SEG-S0` | [docs/model_cards/rib-seg-no-drr.md](model_cards/rib-seg-no-drr.md) | [rib-seg-no-drr PR #1](https://huggingface.co/ribmap-x-team/rib-seg-no-drr/discussions/1) |
| `F0` | [docs/model_cards/rib-frac-det-f0.md](model_cards/rib-frac-det-f0.md) | [rib-frac-det-f0 PR #1](https://huggingface.co/ribmap-x-team/rib-frac-det-f0/discussions/1) |
| `F1-PROJECTED` | [docs/model_cards/rib-frac-det-f1-projected.md](model_cards/rib-frac-det-f1-projected.md) | [rib-frac-det-f1-projected PR #1](https://huggingface.co/ribmap-x-team/rib-frac-det-f1-projected/discussions/1) |

## 3. Dataset Licensing & Redistribution Summary

| Dataset | Role in RibMap-X | Redistribution / Governance Status | Action Required |
|---|---|---|---|
| **VinDr-RibCXR** | `SEG-S0` & `SEG-S1` Stage B (`156/40/49`) | Academic research agreement (DUA); raw CXR/annotations strictly **off-Git & off-HF**. | Keep `rib-seg-no-drr` and `rib-seg-drr-ft` **Private** until DUA redistribution approval is verified. |
| **RibSeg v2** | `SEG-S1` Stage A CT ribs (`646` valid DRRs) | Academic research dataset; raw CT/DRRs strictly off-Git & off-HF. | Confirm derivative weight terms before any public release. |
| **RibFrac** | `F1-PROJECTED` Stage A DRR fracture boxes | Academic research (Zenodo `3893508`); raw CT/masks strictly off-Git & off-HF. | Confirm derivative weight terms before any public release. |
| **X-Raydar Multimodal** | `F0` & `F1-PROJECTED` real detector (`598/149/188`) | Non-commercial academic research terms (`dnamodel/xraydar-multimodal`). | Review whether **`rib-frac-det-f0`** and **`rib-frac-det-f1-projected`** should remain **Public** or be switched to **Private** (`docs/huggingface.md` §8.6). |
| **CC0 PA Sample** | `data/viewer/chest-pa.png` (`a43431b0...`) | Public domain (CC0, Stillwaterising, Wikimedia Commons). | Safe for live demo and UI tour; **illustrative boxes only**. |

## 4. Team Lead / Manual Follow-Up Checklist

- [ ] Review and merge the 4 Hugging Face Model Card PRs linked in Section 2.
- [ ] **After** merging, if you want `configs/association/frac04.yaml` pinned revisions to point at the merged model-card commits (weights stay byte-identical), update `hf_revision` in a follow-up PR.
- [ ] Decide repository visibility for `ribmap-x-team/rib-frac-det-f0` and `ribmap-x-team/rib-frac-det-f1-projected` (currently **Public**).
- [ ] Optional hardening: convert `rib-seg-no-drr`'s `best.pt` training checkpoint (`76.2 MB`, `weights_only=False`) to weights-only `model.safetensors` matching `SEG-S1`.
