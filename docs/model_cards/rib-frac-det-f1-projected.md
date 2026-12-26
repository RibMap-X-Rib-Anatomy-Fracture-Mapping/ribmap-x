---
license: other
license_name: academic-non-commercial-research-only
pipeline_tag: object-detection
library_name: pytorch
tags:
  - rib-fracture
  - chest-xray
  - faster-rcnn
  - drr-pretraining
  - medical-imaging
  - research
datasets:
  - dnamodel/xraydar-multimodal
---

# `ribmap-x-team/rib-frac-det-f1-projected` — Fracture Detector `F1-PROJECTED` (DRR Pretrain -> Real)

Single-class **Faster R-CNN ResNet-50 FPN v2** for exploratory rib-fracture detection (`class_id = 1`, `rib_fracture`, `2048x2048` letterbox grayscale repeated into 3 channels). `COCO_V1` initialization, pretraining on RibFrac PA DRRs with geometrically projected boxes (`488` images, `4,415` boxes), then fine-tuning on the identical X-Raydar cohort used by `F0` (`598` train / `149` val / `188` reserved test).

## Checkpoint Selection & Official Results

- **Run ID:** `XRAYDAR-DET-F1-PROJECTED-42-001` · **Seed:** `42`
  - Stage A (DRR pretrain): epoch `34` (47 run, `71.4 min`, `4.87 GiB` VRAM), `best.pt` SHA-256 `8035d3f08408056792559b683bfe6d4ef822fcec21f5b9ae59db967f8bf721e6`.
  - Stage B (X-Raydar fine-tune — this release): zero-based epoch **`8`** (29 run, `30.8 min`, `4.38 GiB` VRAM), `best.pt` SHA-256 `a7df69e44f5a380b90ea70d0507e63c225716a073b594ce841bcdcc8cde9af99`.
- **Source Commit:** `98d0ed17a136b0f97ff9e3849a13ffc816bb46a0` · **Weights:** `model.safetensors` (`173,368,980 B`, SHA-256 `ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52`).
- **Pinned Revision:** `7e85030abf6555418ede050cd6d0e0616dfa74f2`

### Validation Set (`149` radiographs, `15` positive, `23` reference boxes, `4` ignore)

| Metric | Value |
|---|---:|
| **Mean FROC** *(selection metric)* | `0.06211` |
| **AP50** | `0.05387` |
| **AP75** | `0.00000` |
| **mAP@0.50–0.95** | `0.01613` |
| `@score=0.50`: TP / FP / FN | `0 / 0 / 23` (`0.0000 fp/img`, Prec undefined) |
| `@locked val_fp_0.5 (0.20162)`: TP / FP / FN | `2 / 18 / 21` (`0.1208 fp/img`, Rec `8.70%`) |

### Official One-Shot Reserved Test Set (`188` radiographs, `23` reference boxes, `168` negative, `0` ignore — Job `482608`)

| Metric | Value |
|---|---:|
| **Mean FROC** | `0.04969` |
| **AP50** | `0.01477` |
| **AP75** | `0.013887` |
| **mAP@0.50–0.95** | `0.00984` |
| `@score=0.50`: TP / FP / FN | `0 / 0 / 23` (`0.0000 fp/img`) |
| `@locked val_fp_0.5 (0.20162)`: TP / FP / FN | `1 / 12 / 22` (`0.0638 fp/img`, Prec `7.69%`, Rec `4.35%`) |

- **FRAC-04 Anatomical Association (with `SEG-S1`, `rib_id_accuracy=null` because X-Raydar lacks expert rib IDs):**
  - `@0.20162` (`13` dets): `4` assigned (`30.8%`), `9` undetermined (`ambiguous_overlap=8`, `ambiguous_margin=1`).
  - Single test TP (`image=604802`, `IoU=0.8028`, `score=0.3118`) was safely flagged `undetermined: ambiguous_overlap` between `R6` and `R3` (`margin=0.0155 < 0.08`).
- **Locked operating thresholds snapshot:** `configs/association/xraydar_val_locked_v1.json` (SHA-256 `8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433`).

## Unified Inference Usage (RibMap-X v1.0.0)

```python
from ribmapx.pipeline import RibMapXPipeline, read_radiograph

engine = RibMapXPipeline.from_registry(
    seg_model="SEG-S1",
    det_model="F1-PROJECTED",
    score_mode="default",  # or "val_fp_0.5" (0.20162)
    device="auto",
)
image_hw = read_radiograph("chest-pa.png")
result = engine.run_inference(image_hw, image_id="chest-pa")
```

## Governance, Distribution Rights & Limitations

- **Research prototype only — NOT for clinical diagnosis, triage, or patient care.** Absence of predicted boxes does NOT rule out rib fractures.
- **Exploratory low absolute metrics:** Outperforming `F0` on the small 188-image reserved X-Raydar test (`n = 23` boxes, all `>= 32 px` after resize) is only an exploratory positive signal for DRR pretraining — **not** clinical validation.
- **Projected DRR pretraining labels:** Pretraining boxes came from geometric CT->PA projections ([RibFrac](https://zenodo.org/records/3893508) + [RibSeg v2](https://github.com/HINTLab/RibSeg)); visibility on 2D DRRs was not independently radiologist-confirmed.
- **Single seed (`42`) & image-level split:** X-Raydar lacks patient identifiers; patient-level independence is unverified.
- **Data terms & visibility review:** Derived from [X-Raydar Multimodal](https://huggingface.co/datasets/dnamodel/xraydar-multimodal) (non-commercial academic terms), RibFrac, and RibSeg v2. Confirm team publication/redistribution approval for keeping this Hub repository **Public** vs switching to **Private** (`docs/huggingface.md` §8.6).
- `model.safetensors` contains weights only. Verify `SHA256SUMS`, `config.json`, and `experiment.json` before use.
