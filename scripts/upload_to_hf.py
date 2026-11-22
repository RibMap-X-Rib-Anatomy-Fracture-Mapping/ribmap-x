"""RibMap-X — Upload Trained Checkpoint & Artifacts to Hugging Face Hub.

Conforms to docs/huggingface.md and docs/RibMap-X_experiment_protocol.md.
Uploads only vetted artifacts: best.pt, resolved_config.yaml, run_metadata.json,
and an automatically generated Model Card (README.md).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def generate_model_card(
    repo_id: str,
    metadata: dict,
) -> str:
    """Generate a clean, standardized Hugging Face Model Card with YAML frontmatter."""
    run_id = metadata.get("run_id", "SEG-S0-42-001")
    seed = metadata.get("seed", 42)
    best_epoch = metadata.get("best_epoch", 98)
    total_epochs = metadata.get("total_epochs_trained", 100)
    best_val_dice = metadata.get("best_val_macro_dice", 0.4878)
    best_sha256 = metadata.get("checkpoint_sha256", {}).get("best.pt", "N/A")
    last_sha256 = metadata.get("checkpoint_sha256", {}).get("last.pt", "N/A")
    git_commit = metadata.get("git_commit", "N/A")

    return f"""---
pipeline_tag: image-segmentation
tags:
  - medical
  - radiology
  - chest-xray
  - rib-segmentation
  - unetplusplus
  - efficientnet
  - pytorch
license: mit
---

# RibMap-X — {run_id} (Baseline Real-only Segmentation)

Model checkpoint for **RibMap-X SEG-S0 Baseline** (SE374 - University of Information Technology, VNU-HCM).
This model performs 20-channel anatomical rib segmentation and numbering (`[R1..R10, L1..L10]`) directly on real chest radiographs without DRR pretraining.

## Model Summary

* **Task**: 20-channel anatomical rib segmentation (`R1..R10`, `L1..L10`)
* **Architecture**: `U-Net++` with `EfficientNet-B0` encoder (ImageNet pre-trained weights)
* **Seed**: {seed}
* **Output**: 20 independent sigmoid channels (no softmax competition)
* **Loss Function**: `0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss`
* **Training Data**: Real VinDr-RibCXR (156 train, 40 validation, 49 holdout test strictly locked)
* **Hardware**: NVIDIA H200 MIG 2g.35gb on UIT HPC

## Performance Metrics & Checkpoints

* **Selection Metric**: Validation Macro Dice (averaged across all 20 rib channels)
* **Best Epoch**: {best_epoch} / {total_epochs}
* **Best Val Macro Dice**: **{best_val_dice:.4f}** ({best_val_dice * 100:.2f}%)
* **Git Commit**: `{git_commit}`

### Available Checkpoints in this Repository:
* `best.pt` (~76.2 MB): Best model checkpoint at Epoch {best_epoch} (Val Macro Dice {best_val_dice:.4f})  
  SHA-256: `{best_sha256}`
* `last.pt` (~76.2 MB): Final checkpoint at Epoch {total_epochs} (for resuming training or inspection)  
  SHA-256: `{last_sha256}`
* `training_history.csv`: Full epoch-by-epoch loss, validation dice, and learning rate history.
* `resolved_config.yaml`: Frozen runtime hyperparameters.

## Download & Load Model

```python
import torch
from huggingface_hub import hf_hub_download
from ribmapx.segmentation.model import build_model

# 1. Download weights from Hugging Face
weights_path = hf_hub_download(
    repo_id="{repo_id}",
    filename="best.pt"
)

# 2. Build model architecture conforming to S0 protocol
model = build_model(
    architecture="unetplusplus",
    encoder="efficientnet-b0",
    in_channels=3,
    out_channels=20,
)

# 3. Load checkpoint
ckpt = torch.load(weights_path, map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"Loaded {{model.__class__.__name__}} successfully from {{weights_path}}!")
```

## Reproducibility & Provenance

* **Project Repository**: [GitHub — RibMap-X](https://github.com/UIT-SE374/ribmap-x)
* **Protocol Reference**: `docs/RibMap-X_experiment_protocol.md` v1.0
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload RibMap-X Model Checkpoint to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Hugging Face Model Repo ID (e.g. 'ribmap-x-team/rib-seg-no-drr' or '<your_username>/rib-seg-no-drr').",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default="experiments/runs/SEG-S0-42-001",
        help="Path to experiment run directory containing best.pt, run_metadata.json, resolved_config.yaml.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create repository as Private if it does not already exist.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face User Access Token (optional if already logged in via huggingface-cli).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir)

    best_pt = run_dir / "best.pt"
    metadata_file = run_dir / "run_metadata.json"
    config_file = run_dir / "resolved_config.yaml"

    if not best_pt.exists():
        print(f"Error: Checkpoint file not found: {best_pt}", file=sys.stderr)
        return 1

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print(
            "Error: 'huggingface_hub' is required. Install it using: pip install huggingface_hub",
            file=sys.stderr,
        )
        return 1

    token = args.token or os.environ.get("HF_TOKEN")
    if not token:
        try:
            from huggingface_hub import HfFolder

            token = HfFolder.get_token()
        except Exception:  # noqa: BLE001
            token = None

    if not token:
        print(
            "Note: Hugging Face authentication token not found in cache or environment."
        )
        token = input(
            "Please paste your Hugging Face Access Token (write permission): "
        ).strip()
        if not token:
            print(
                "Error: A valid Hugging Face access token is required.", file=sys.stderr
            )
            return 1

    api = HfApi(token=token)

    metadata = (
        json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata_file.exists()
        else {}
    )

    last_pt = run_dir / "last.pt"
    history_file = run_dir / "training_history.csv"

    print(f"Target Hugging Face Repo: {args.repo_id}")
    print(
        f"Source Checkpoint (best): {best_pt} ({best_pt.stat().st_size / 1e6:.1f} MB)"
    )
    if last_pt.exists():
        print(
            f"Source Checkpoint (last): {last_pt} ({last_pt.stat().st_size / 1e6:.1f} MB)"
        )

    # 1. Create repository if not exists
    try:
        api.create_repo(
            repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True
        )
        print(f"[OK] Repository ready: https://huggingface.co/{args.repo_id}")
    except Exception as e:  # noqa: BLE001
        print(f"Note/Warning on create_repo: {e}")

    # 2. Upload best.pt
    print("Uploading weights (best.pt)...")
    api.upload_file(
        path_or_fileobj=str(best_pt),
        path_in_repo="best.pt",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=f"release(S0): best checkpoint epoch {metadata.get('best_epoch', 98)} (Val Macro Dice {metadata.get('best_val_macro_dice', 0.4878):.4f})",
    )
    print("[OK] best.pt uploaded successfully.")

    # 3. Upload last.pt (if exists)
    if last_pt.exists():
        print("Uploading last epoch weights (last.pt)...")
        api.upload_file(
            path_or_fileobj=str(last_pt),
            path_in_repo="last.pt",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"release(S0): last checkpoint epoch {metadata.get('total_epochs_trained', 100)}",
        )
        print("[OK] last.pt uploaded successfully.")

    # 4. Upload resolved_config.yaml
    if config_file.exists():
        print("Uploading resolved_config.yaml...")
        api.upload_file(
            path_or_fileobj=str(config_file),
            path_in_repo="resolved_config.yaml",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="release(S0): add runtime config",
        )
        print("[OK] resolved_config.yaml uploaded successfully.")

    # 5. Upload run_metadata.json
    if metadata_file.exists():
        print("Uploading run_metadata.json...")
        api.upload_file(
            path_or_fileobj=str(metadata_file),
            path_in_repo="run_metadata.json",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="release(S0): add run metadata & provenance",
        )
        print("[OK] run_metadata.json uploaded successfully.")

    # 6. Upload training_history.csv
    if history_file.exists():
        print("Uploading training_history.csv...")
        api.upload_file(
            path_or_fileobj=str(history_file),
            path_in_repo="training_history.csv",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="release(S0): add epoch-by-epoch training history",
        )
        print("[OK] training_history.csv uploaded successfully.")

    # 7. Upload generated Model Card (README.md)
    print("Uploading Model Card (README.md)...")
    model_card_content = generate_model_card(args.repo_id, metadata)
    api.upload_file(
        path_or_fileobj=model_card_content.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="docs: add Hugging Face model card with inference instructions",
    )
    print("[OK] Model Card (README.md) uploaded successfully.")

    print("=" * 70)
    print(" ALL ARTIFACTS SUCCESSFULLY PUBLISHED TO HUGGING FACE!")
    print(f" View repository: https://huggingface.co/{args.repo_id}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
