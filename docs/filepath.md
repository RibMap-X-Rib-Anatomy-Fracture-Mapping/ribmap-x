# RibMap-X — Repository Path Map

> **Purpose:** A shared directory map for contributors and coding agents. Use it to decide **where a file belongs**. This is not a coding-rules or agent-instructions document.

## Repository layout

| Path | What belongs here |
| --- | --- |
| `.github/workflows/` | GitHub Actions workflows (CI). |
| `configs/` | Version-controlled experiment, preprocessing, training and inference configurations; no datasets or secrets. |
| `src/ribmapx/preprocessing/` | Image loading, validation, preprocessing and transformations. |
| `src/ribmapx/drr/` | CT-to-DRR projection and label-projection logic. |
| `src/ribmapx/segmentation/` | Rib segmentation, instance labels and rib numbering. |
| `src/ribmapx/detection/` | Rib-fracture detection models and postprocessing. |
| `src/ribmapx/association/` | Mapping detected fractures to rib identity and left/right side. |
| `src/ribmapx/uncertainty/` | Confidence, calibration and abstention logic. |
| `src/ribmapx/pipeline/` | End-to-end orchestration of the preceding modules. |
| `src/ribmapx/evaluation/` | Evaluation metrics and benchmark logic. |
| `src/ribmapx/visualization/` | Rendering masks, bounding boxes and annotated outputs. |
| `src/ribmapx/app/` | Application/UI integration code. |
| `scripts/` | Thin executable entry points for data preparation, DRR, training, evaluation and inference; reusable logic stays in `src/`. |
| `tests/unit/` | Tests for individual functions and modules. |
| `tests/integration/` | Tests for interactions between modules. |
| `notebooks/` | Exploratory analysis and research notebooks; remove embedded outputs before committing. |
| `docs/` | Project documentation, methodology and this path map. |
| `.gitignore` | Patterns excluding private, large or generated local artifacts from Git. |

## Outside GitHub

| Location | What belongs here |
| --- | --- |
| Local/lab storage (`data/`, `datasets/`) | Raw CT/X-ray data, labels, processed images and generated DRRs. |
| Local/lab storage (`models/`, `checkpoints/`) | Training checkpoints and exported weights. |
| Local/lab storage (`outputs/`, `runs/`) | Predictions, logs, figures and experiment artifacts. |
| Hugging Face Hub | Only datasets/models the team is authorized to store or share. |

**Placement rule:** Put reusable implementation in `src/ribmapx/`, commands in `scripts/`, parameters in `configs/`, tests in `tests/`, and explanations in `docs/`. Create extra subfolders only when needed. The local storage names above are **not tracked repository folders**; do not commit medical data, model weights, credentials or generated outputs to GitHub.
