---
compatibility: Requires Python 3.10+, PyTorch >= 2.0, SimpleITK >= 2.3, and NumPy >= 1.24. Runs locally on CPU or CUDA GPU.
description: Simulates 2D Digitally Reconstructed Radiographs (DRR) from 3D CT volumes and projects 3D anatomical rib segmentations into 2D multi-channel ground truth. Implements Beer-Lambert ray integration, Hounsfield Unit (HU) attenuation conversion, LPS orientation alignment, and collision-free 20-channel projection (R1-R10, L1-L10).
license: MIT
metadata:
    github-path: skills/drr-simulation
    last-reviewed: "2026-11-17"
    skill-author: RibMap-X Core Team
    version: "1.0"
name: drr-simulation
---
# DRR Simulation & Rib Label Projection

Use this skill when generating 2D X-ray projections (Digitally Reconstructed Radiographs) from 3D CT scans (e.g., RibSeg v2, RibFrac) and projecting 3D rib structures onto 2D multi-channel masks to support pretraining for experiment **SEG-S1**.

## Mandatory Safety & Scientific Boundaries

1. **Patient Orientation Invariant**: Always standardize CT volume orientation to **LPS** (Left, Posterior, Superior) before projection. PA projection sums through the Anterior-Posterior axis. Ensure patient Left aligns with viewer's Right (radiological standard).
2. **Multi-Channel Independence (NO Argmax)**: In 2D projection, anterior and posterior ribs overlap. Never collapse projected ribs into a single 2D multiclass label via `argmax`. Each rib ($k \in [1, 20]$) must remain a distinct binary channel.
3. **Traceability & Hashing**: Every rendered DRR must store its source CT volume ID, patient ID, renderer version, and SHA-256 hash in a local JSON manifest.
4. **Data Privacy**: Raw CT scans, generated DRRs, and derived masks must be stored strictly in local project storage (`data/raw/` or `data/processed/`), never committed to Git.

## Physics & Attenuation Formulation

CT values in Hounsfield Units ($\text{HU}$) are converted to linear attenuation coefficients $\mu$:

$$\mu(x, y, z) = \mu_{\text{water}} \times \left(1 + \frac{\text{HU}(x, y, z)}{1000}\right)$$

where $\mu_{\text{water}} \approx 0.02\text{ mm}^{-1}$. The 2D radiograph intensity corresponds to the line integral:

$$P(u, v) = \int_{L(u, v)} \mu(s) \, ds$$

## Production Pipeline

### 1. Rendering DRR and 20 Rib Channels

```python
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from scripts.render_drr import (
    load_ct_volume,
    hu_to_attenuation,
    render_drr_orthographic,
    project_rib_masks,
)

# 1. Load CT volume and orient to LPS
volume, spacing = load_ct_volume("data/raw/ribseg/ct_001.nii.gz")

# 2. Convert HU to physical attenuation
mu = hu_to_attenuation(volume)
mu_tensor = torch.from_numpy(mu)

# 3. Render 2D PA projection (512x512)
drr_image = render_drr_orthographic(mu_tensor, output_size=(512, 512))

# 4. Project 3D rib mask to 20 independent binary channels
mask_vol, _ = load_ct_volume("data/raw/ribseg/mask_001.nii.gz")
rib_masks_2d = project_rib_masks(mask_vol, num_ribs=20, output_size=(512, 512))

print(f"DRR shape: {drr_image.shape}")       # [1, 1, 512, 512]
print(f"Masks shape: {rib_masks_2d.shape}")   # [1, 20, 512, 512]
```

## Quality Assurance (QA) Checklist

Before using a batch of generated DRRs for SEG-S1 pretraining, verify:
* [ ] **Visual Contrast**: Clavicles, vertebrae, and rib cages are distinctly visible against lung fields.
* [ ] **No Inversion Artifact**: High-density bone structures appear bright/white, air fields appear dark.
* [ ] **Channel Mapping**: Channel $0$ corresponds to R1, channel $9$ to R10, channel $10$ to L1, channel $19$ to L10.
* [ ] **Mask Alignment**: Overlaying channel masks onto the DRR perfectly outlines the cortical bone borders.
