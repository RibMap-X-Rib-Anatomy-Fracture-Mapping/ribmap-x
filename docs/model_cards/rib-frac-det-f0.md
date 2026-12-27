---
license: other
license_name: academic-non-commercial-research-only
pipeline_tag: object-detection
library_name: pytorch
tags:
  - rib-fracture
  - chest-xray
  - faster-rcnn
  - medical-imaging
  - research
datasets:
  - dnamodel/xraydar-multimodal
---

# `ribmap-x-team/rib-frac-det-f0` — Fracture Detector `F0` (Real-Only Baseline)

Single-class **Faster R-CNN ResNet-50 FPN v2** for exploratory rib-fracture detection (`class_id = 1`, `rib_fracture`, `2048x2048` letterbox grayscale repeated into 3 channels). `COCO_V1` initialization followed by direct fine-tuning on real X-Raydar radiographs (`598` train / `149` val / `188` reserved test).

## Checkpoint Selection & Official Results

- **Run ID:** `XRAYDAR-DET-F0-42-001` · **Seed:** `42` · **Best Epoch (0-based):** `28` (49 epochs run, `52.0 min`, `4.37 GiB` peak VRAM on H200 MIG `2g.35gb`).
- **Source Commit:** `83d42c5586c06d8e45a6f521cd46f2d6d42eb563` · **Weights:** `model.safetensors` (`173,368,980 B`, SHA-256 `2986375d9424b4d662a2eed8dc66e3c32bdbb6c9b92c7dee1b3627d1d40328ca`; source `best.pt` SHA-256 `6b926e25acc2839742a79c4d65d4c687c5d0b1dad3bff905589d3823e41e60ed`).
- **Pinned Revision:** `46e75daf519bb6fa961cedcd99d2c1aac9d176a9`

### Validation Set (`149` radiographs, `15` positive, `23` reference boxes, `4` ignore)

| Metric | Value |
|---|---:|
| **Mean FROC** *(selection metric)* | `0.08075` |
| **AP50** | `0.02574` |
| **AP75** | `0.000004` |
| **mAP@0.50–0.95** | `0.00393` |
| `@score=0.50`: TP / FP / FN | `3 / 28 / 20` (`0.1879 fp/img`, Prec `9.68%`, Rec `13.04%`) |
| `@locked val_fp_0.5 (0.40163)`: TP / FP / FN | `4 / 49 / 19` (`0.3289 fp/img`, Rec `17.39%`) |

### Official One-Shot Reserved Test Set (`188` radiographs, `23` reference boxes, `168` negative, `0` ignore — Job `482608`)

| Metric | Value |
|---|---:|
| **Mean FROC** | `0.00000` |
| **AP50** | `0.00092` |
| **AP75** | `0.000007` |
| **mAP@0.50–0.95** | `0.00013` |
| `@score=0.50`: TP / FP / FN | `0 / 46 / 23` (`0.2447 fp/img`) |
| `@locked val_fp_0.5 (0.40163)`: TP / FP / FN | `0 / 83 / 23` (`0.4415 fp/img`) |

- **FRAC-04 Anatomical Association (with `SEG-S1`, `rib_id_accuracy=null` because X-Raydar lacks expert rib IDs):**
  - `@0.50` (`46` dets): `6` assigned (`13.0%`), `40` undetermined (`ambiguous_overlap=21`, `no_candidate_within_reach=7`, `ambiguous_margin=6`, `low_association_score=6`).
  - `@0.40163` (`83` dets): `13` assigned (`15.7%`), `70` undetermined (`ambiguous_overlap=40`, `ambiguous_margin=14`, `low_association_score=8`, `no_candidate_within_reach=7`, `insufficient_overlap=1`).
- **Locked operating thresholds snapshot:** `configs/association/xraydar_val_locked_v1.json` (SHA-256 `8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433`).

## Unified Inference Usage (RibMap-X v1.0.0)

```python
from ribmapx.pipeline import RibMapXPipeline, read_radiograph

engine = RibMapXPipeline.from_registry(
    seg_model="SEG-S1",
    det_model="F0",
    score_mode="default",  # or "val_fp_0.5" (0.40163)
    device="auto",
)
image_hw = read_radiograph("chest-pa.png")
result = engine.run_inference(image_hw, image_id="chest-pa")
```

## Governance, Distribution Rights & Limitations

- **Research prototype only — NOT for clinical diagnosis, triage, or patient care.** Absence of predicted boxes does NOT rule out rib fractures.
- **Very low absolute test performance:** On the 188-image reserved X-Raydar test (`n = 23` boxes, all `>= 32 px` after resize), `F0` achieved `0` TP at both operating thresholds. Treated strictly as an exploratory academic benchmark.
- **Single seed (`42`) & image-level split:** X-Raydar lacks patient identifiers; patient-level independence is unverified.
- **Data terms & visibility review:** Derived from [X-Raydar Multimodal](https://huggingface.co/datasets/dnamodel/xraydar-multimodal) (non-commercial academic terms). Confirm team publication/redistribution approval for keeping this Hub repository **Public** vs switching to **Private** (`docs/huggingface.md` §8.6).
- `model.safetensors` contains weights only. Verify `SHA256SUMS`, `config.json`, and `experiment.json` before use.
