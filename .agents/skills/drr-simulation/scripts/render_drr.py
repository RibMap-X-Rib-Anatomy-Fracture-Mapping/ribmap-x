"""Digitally Reconstructed Radiograph (DRR) Renderer and Multi-Rib Projector.

Generates PA-like 2D X-ray projections from 3D CT volumes and projects
3D rib segmentation masks into 20 independent binary channels.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F


def load_ct_volume(ct_path: Path) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Loads a 3D CT volume and extracts voxel spacing."""
    itk_img = sitk.ReadImage(str(ct_path))
    # Ensure standard LPS orientation
    itk_img = sitk.DICOMOrient(itk_img, "LPS")
    spacing = itk_img.GetSpacing()  # (dx, dy, dz)
    volume = sitk.GetArrayFromImage(itk_img).astype(np.float32)  # (D, H, W)
    return volume, spacing


def hu_to_attenuation(volume: np.ndarray, hu_air: float = -1000.0) -> np.ndarray:
    """Converts CT Hounsfield Units (HU) to non-negative linear attenuation coefficients."""
    volume = np.clip(volume, hu_air, 3000.0)
    # mu_water approx 0.02 mm^-1 at diagnostic X-ray energy (~60-80 keV effective)
    mu_water = 0.02
    mu = mu_water * (1.0 + (volume / 1000.0))
    mu[volume <= hu_air] = 0.0
    return np.maximum(mu, 0.0)


def render_drr_orthographic(
    attenuation_volume: torch.Tensor,
    output_size: Tuple[int, int] = (512, 512),
) -> torch.Tensor:
    """Renders a 2D Posteroanterior (PA) DRR using orthographic ray integration.

    Args:
        attenuation_volume: (D, H, W) float32 tensor of linear attenuation.
        output_size: Target (H_out, W_out) 2D image dimensions.

    Returns:
        (1, 1, H_out, W_out) normalized DRR image in range [0, 1].
    """
    # Sum along Anterior-Posterior axis (dim=1 for standard LPS: coronal projection is along Y)
    # In LPS: X=Left, Y=Posterior, Z=Superior. Projection onto coronal plane sums along Y.
    proj = torch.sum(attenuation_volume, dim=1, keepdim=True)  # (D, 1, W) -> (Z, 1, X)

    # Invert Z so Superior is at the top of the image
    proj = torch.flip(proj, dims=[0])  # (H_2d, 1, W_2d)
    proj = proj.permute(1, 0, 2).unsqueeze(0)  # (1, 1, H_2d, W_2d)

    # Resize to target input size with bilinear interpolation
    drr = F.interpolate(proj, size=output_size, mode="bilinear", align_corners=False)

    # Invert contrast for standard X-ray appearance (dense bones appear bright)
    # Radiograph: high attenuation -> lower detector signal, inverted in viewer
    p_min = torch.quantile(drr, 0.01)
    p_max = torch.quantile(drr, 0.99)
    drr = torch.clamp((drr - p_min) / (p_max - p_min + 1e-6), 0.0, 1.0)
    return drr


def project_rib_masks(
    mask_volume: np.ndarray,
    num_ribs: int = 20,
    output_size: Tuple[int, int] = (512, 512),
    hit_threshold: int = 1,
) -> torch.Tensor:
    """Projects 3D integer rib mask (1..20) into 20 independent 2D binary channels.

    Preserves 2D anatomical overlaps without argmax label collision.
    """
    tensor_mask = torch.from_numpy(mask_volume).long()  # (Z, Y, X)
    out_channels = []

    for rib_id in range(1, num_ribs + 1):
        # Binary slice for rib_id
        bin_rib = (tensor_mask == rib_id).float()
        # Sum along AP axis (Y)
        proj_rib = torch.sum(bin_rib, dim=1, keepdim=True)  # (Z, 1, X)
        proj_rib = torch.flip(proj_rib, dims=[0])  # Orient Superior at top
        proj_rib = proj_rib.permute(1, 0, 2).unsqueeze(0)  # (1, 1, H, W)

        # Resize mask using nearest neighbor to preserve binary bounds
        proj_resized = F.interpolate(proj_rib, size=output_size, mode="nearest")
        bin_mask = (proj_resized >= hit_threshold).float()
        out_channels.append(bin_mask)

    # Stack along channel dimension -> (1, 20, H_out, W_out)
    return torch.cat(out_channels, dim=1)


def main():
    parser = argparse.ArgumentParser(description="Render 2D DRR and 20-channel Rib Masks")
    parser.add_argument("--ct", type=Path, required=True, help="Path to input CT (.nii.gz)")
    parser.add_argument("--mask", type=Path, default=None, help="Path to 3D rib mask (.nii.gz)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/drr"))
    parser.add_argument("--size", type=int, default=512, help="Output image size (square)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading CT volume from {args.ct}...")
    volume, spacing = load_ct_volume(args.ct)
    print(f"Volume shape: {volume.shape}, spacing: {spacing}")

    mu = hu_to_attenuation(volume)
    mu_tensor = torch.from_numpy(mu)
    drr = render_drr_orthographic(mu_tensor, output_size=(args.size, args.size))
    print(f"Rendered DRR shape: {drr.shape}, min: {drr.min():.3f}, max: {drr.max():.3f}")

    drr_np = (drr.squeeze().cpu().numpy() * 255.0).astype(np.uint8)
    out_img_path = args.output_dir / f"{args.ct.stem}_drr.png"
    sitk.WriteImage(sitk.GetImageFromArray(drr_np), str(out_img_path))
    print(f"Saved DRR preview to {out_img_path}")

    if args.mask and args.mask.exists():
        print(f"Loading rib mask from {args.mask}...")
        mask_vol, _ = load_ct_volume(args.mask)
        masks_2d = project_rib_masks(mask_vol, num_ribs=20, output_size=(args.size, args.size))
        print(f"Projected 20-channel mask shape: {masks_2d.shape}")
        out_mask_path = args.output_dir / f"{args.ct.stem}_rib_masks.pt"
        torch.save(masks_2d.squeeze(0), out_mask_path)
        print(f"Saved 20-channel mask tensor to {out_mask_path}")


if __name__ == "__main__":
    main()
