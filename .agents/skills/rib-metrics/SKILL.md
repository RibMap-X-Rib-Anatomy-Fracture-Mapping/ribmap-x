---
compatibility: Requires Python 3.10+, PyTorch >= 2.0, NumPy >= 1.24, and SciPy >= 1.10. Runs locally with zero external network access.
description: Computes clinical and spatial evaluation metrics for 2D multi-channel rib segmentation and fracture association. Implements Macro Dice, IoU, 95% Hausdorff Distance (HD95), Average Symmetric Surface Distance (ASSD), and per-rib identification recall across 20 independent sigmoid channels (R1-R10, L1-L10) following RibMap-X protocol v1.0.
license: MIT
metadata:
    github-path: skills/rib-metrics
    last-reviewed: "2026-11-17"
    skill-author: RibMap-X Core Team
    version: "1.0"
name: rib-metrics
---
# Rib Metrics & Clinical Evaluation Suite

Use this skill when evaluating rib segmentation performance on real chest X-rays (VinDr-RibCXR) and DRR test sets for both baseline **SEG-S0** and ablation **SEG-S1**.

## Mandatory Evaluation Invariants

1. **Primary Endpoint**: **Macro Dice** across all 20 anatomical rib channels (`R1..R10, L1..L10`).
2. **Channel-Independent Thresholding**: Apply a fixed sigmoid threshold of `0.50` independently per channel. Do not apply softmax or mutual exclusion.
3. **Spatial Metrics in Native Millimeter Space**: Always provide the original pixel spacing $(dy, dx)$ from DICOM metadata when computing HD95 and ASSD so metrics reflect physical millimeter distances rather than arbitrary pixel sizes.
4. **Missing Channel Protection**: In images where lower ribs (e.g., R10/L10) are outside the field-of-view and unannotated, exclude the unverified channel from the macro mean rather than penalizing as false positives.
5. **No Peeking on Test Holdout**: Never evaluate checkpoints on the 49 official holdout images during hyperparameter tuning or model selection; holdout is reserved for final model evaluation only.

## Mathematical Formulations

### 1. Macro Dice & IoU
For each channel $k \in \{1, \dots, 20\}$:

$$\text{Dice}_k = \frac{2 \sum_{u, v} p_{k}(u, v) \, y_{k}(u, v)}{\sum_{u, v} p_{k}(u, v) + \sum_{u, v} y_{k}(u, v) + \epsilon}$$

$$\text{Macro Dice} = \frac{1}{20} \sum_{k=1}^{20} \text{Dice}_k$$

### 2. Boundary Distance Metrics (HD95 & ASSD)
* **HD95**: The 95th percentile of bidirectional Euclidean surface distances $d(S(P_k), S(Y_k))$. Replaces maximum to prevent single-pixel outlier distortion.
* **ASSD**: The average symmetric surface distance between prediction boundary $S(P_k)$ and ground truth boundary $S(Y_k)$.

## Usage Example

```python
import torch
from scripts.calculate_rib_metrics import evaluate_rib_predictions

# Model predictions: (20, 512, 512) raw logits or sigmoid probabilities
logits = model(input_tensor) # shape: [20, 512, 512]
ground_truth = target_tensor # shape: [20, 512, 512] binary

# Pixel spacing from DICOM (e.g., 0.143 mm/pixel)
pixel_spacing = (0.143, 0.143)

metrics = evaluate_rib_predictions(
    preds_logits_or_probs=logits,
    targets=ground_truth,
    threshold=0.50,
    spacing=pixel_spacing,
)

print(f"Validation Macro Dice: {metrics['macro_dice']:.4f}")
print(f"Validation Macro IoU:  {metrics['macro_iou']:.4f}")
print(f"Validation HD95:       {metrics['macro_hd95']:.2f} mm")
print(f"Validation ASSD:       {metrics['macro_assd']:.2f} mm")
print(f"R1 Dice: {metrics['R1_dice']:.4f} | L1 Dice: {metrics['L1_dice']:.4f}")
```
