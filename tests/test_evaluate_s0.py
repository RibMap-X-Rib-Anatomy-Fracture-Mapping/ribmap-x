from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import evaluate_s0


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, 20, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.projection(images)


def test_holdout_inference_smoke_uses_full_state_checkpoint_and_explicit_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_config = yaml.safe_load(
        (REPO_ROOT / "configs/segmentation/s0.yaml").read_text(encoding="utf-8")
    )
    base_config["data"]["local_root"] = str(tmp_path / "dataset")
    base_config["data"]["internal_validation"]["frozen_split_manifest"] = str(
        tmp_path / "split.json"
    )
    base_config["preprocessing"]["input_size"] = [32, 32]
    base_config["evaluation"]["batch_size"] = 4
    config_path = tmp_path / "s0.yaml"
    config_path.write_text(yaml.safe_dump(base_config), encoding="utf-8")

    image_root = tmp_path / "images"
    annotation_root = tmp_path / "annotations"
    image_root.mkdir()
    annotation_root.mkdir()
    split_sha = "a" * 64
    (tmp_path / "split.json").write_text(
        json.dumps({"sha256": split_sha}), encoding="utf-8"
    )

    dataset_calls: list[dict[str, Any]] = []

    class _FakeVinDrDataset(torch.utils.data.Dataset):
        def __init__(
            self,
            image_source: Any,
            train: dict,
            holdout: dict,
            manifest: dict,
            hashes: dict,
            config: dict,
            split: str,
            *,
            groups: dict | None = None,
            allow_holdout: bool = False,
        ) -> None:
            dataset_calls.append(
                {"split": split, "allow_holdout": allow_holdout, "groups": groups}
            )
            self.ids = [f"holdout_{i:03d}" for i in range(49)]

        def __len__(self) -> int:
            return len(self.ids)

        def __getitem__(self, index: int) -> dict[str, Any]:
            masks = torch.zeros((20, 32, 32), dtype=torch.float32)
            masks[0, 8:16, 8:24] = 1
            return {
                "image": torch.zeros((3, 32, 32), dtype=torch.float32),
                "masks": masks,
                "valid_channels": torch.ones(20, dtype=torch.bool),
                "split": "test",
                "metadata": {
                    "image_id": self.ids[index],
                    "original_shape": (32, 32),
                },
            }

    monkeypatch.setattr(evaluate_s0, "VinDrDataset", _FakeVinDrDataset)
    monkeypatch.setattr(
        evaluate_s0,
        "load_annotations",
        lambda source, name: (
            {"annotation_name": name},
            "b" * 64 if "train" in name else "c" * 64,
        ),
    )
    pretrained_values: list[bool] = []

    def build_smoke_model(config: dict, *, pretrained: bool) -> nn.Module:
        pretrained_values.append(pretrained)
        return _TinyModel()

    monkeypatch.setattr(evaluate_s0, "build_model", build_smoke_model)
    model = _TinyModel()
    checkpoint_path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict()}, checkpoint_path)
    output_dir = tmp_path / "evaluation"

    result = evaluate_s0.main(
        [
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint_path),
            "--images",
            str(image_root),
            "--annotations",
            str(annotation_root),
            "--manifest",
            str(tmp_path / "split.json"),
            "--split",
            "test",
            "--confirm-final-holdout",
            "--skip-surface-distances",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert result == 0
    assert dataset_calls == [{"split": "test", "allow_holdout": True, "groups": None}]
    assert pretrained_values == [False]
    payload = json.loads(
        (output_dir / "evaluation_full.json").read_text(encoding="utf-8")
    )
    metadata = payload["metadata"]
    assert payload["num_images"] == 49
    assert metadata["split"] == "test"
    assert metadata["threshold"] == pytest.approx(0.50)
    assert metadata["num_images"] == 49
    assert metadata["split_sha256"] == split_sha
    assert (
        metadata["checkpoint_sha256"]
        == hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    )
    assert metadata["surface_distance_units"] == "original_image_pixels"


def test_test_split_requires_explicit_final_holdout_confirmation() -> None:
    with pytest.raises(SystemExit, match="--confirm-final-holdout"):
        evaluate_s0.main(["--split", "test"])
