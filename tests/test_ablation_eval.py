"""Tests for paired S0 vs S1 holdout ablation evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ribmapx.evaluation.ablation import (
    SINGLE_SEED_CAVEAT,
    evaluate_ablation,
    export_ablation_report,
    paired_bootstrap_delta,
)
from ribmapx.evaluation.metrics import DatasetEvaluationResult, ImageEvaluationResult


def _make_eval_result(
    image_ids: list[str], dice_scores: list[float]
) -> DatasetEvaluationResult:
    images = [
        ImageEvaluationResult(
            image_id=img_id,
            valid_rib_count=20,
            macro_dice=score,
            macro_iou=score * 0.85,
            macro_precision=score,
            macro_recall=score,
            mean_hd95=2.0,
            mean_assd=0.5,
            undefined_hd95_count=0,
            false_positive_ribs_count=0,
        )
        for img_id, score in zip(image_ids, dice_scores)
    ]
    return DatasetEvaluationResult(
        num_images=len(images),
        total_valid_ribs=20 * len(images),
        dataset_macro_dice=float(np.mean(dice_scores)),
        dataset_macro_iou=float(np.mean([r.macro_iou for r in images])),
        dataset_macro_precision=float(np.mean(dice_scores)),
        dataset_macro_recall=float(np.mean(dice_scores)),
        dataset_mean_hd95=2.0,
        dataset_mean_assd=0.5,
        total_undefined_hd95_count=0,
        per_rib_macro_dice={},
        per_rib_macro_iou={},
        rib_identification_recall=0.95,
        rib_localization_recall=0.95,
        wrong_side_count=0,
        wrong_index_count=0,
        images=images,
    )


def test_paired_bootstrap_image_and_patient_levels() -> None:
    s0 = [0.70, 0.72, 0.68, 0.71, 0.69, 0.73]
    s1 = [0.75, 0.76, 0.74, 0.75, 0.74, 0.77]

    res_img = paired_bootstrap_delta(s0, s1, num_resamples=2000, seed=42)
    assert res_img.level == "image"
    assert res_img.num_units == 6
    assert res_img.num_resamples == 2000
    assert res_img.ci_low > 0.0
    assert res_img.ci_low <= res_img.observed_delta <= res_img.ci_high

    pids = ["p1", "p1", "p2", "p2", "p3", "p3"]
    res_pat = paired_bootstrap_delta(
        s0, s1, group_ids=pids, num_resamples=2000, seed=42
    )
    assert res_pat.level == "patient"
    assert res_pat.num_units == 3
    assert res_pat.observed_delta == pytest.approx(res_img.observed_delta)


def test_evaluate_ablation_parity_and_export(tmp_path: Path) -> None:
    ids = [f"img_{i:02d}" for i in range(49)]
    s0_scores = [0.70 + 0.001 * i for i in range(49)]
    s1_scores = [s + 0.03 for s in s0_scores]
    s0_res = _make_eval_result(ids, s0_scores)
    s1_res = _make_eval_result(ids, s1_scores)

    report = evaluate_ablation(
        s0_res, s1_res, num_resamples=2000, seed=42, threshold=0.50
    )
    assert report["num_images"] == 49
    assert report["single_seed_caveat"] == SINGLE_SEED_CAVEAT
    assert report["bootstrap"]["macro_dice"]["observed_delta"] == pytest.approx(0.03)
    assert len(report["failure_cases"]["worst_s1_cases"]) == 5

    paths = export_ablation_report(report, tmp_path)
    assert paths["json"].exists()
    assert paths["csv"].exists()
    assert paths["markdown"].exists()
    loaded = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert loaded["seed"] == 42


def test_evaluate_ablation_rejects_mismatched_ids_or_threshold() -> None:
    s0_res = _make_eval_result(["a", "b"], [0.7, 0.8])
    s1_res = _make_eval_result(["a", "c"], [0.75, 0.85])
    with pytest.raises(ValueError, match="Image IDs"):
        evaluate_ablation(s0_res, s1_res)

    s1_same = _make_eval_result(["a", "b"], [0.75, 0.85])
    with pytest.raises(ValueError, match="threshold=0.50"):
        evaluate_ablation(s0_res, s1_same, threshold=0.45)


def test_load_eval_result_from_json_and_metadata_validation(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.evaluate_ablation import (
        _load_eval_result_from_json,
        _validate_eval_metadata,
    )

    res = _make_eval_result(["img_0", "img_1"], [0.5, 0.7])
    payload = res.to_dict()
    payload["metadata"] = _eval_metadata("1", "2")
    json_path = tmp_path / "eval_s0.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = _load_eval_result_from_json(json_path)
    assert loaded.num_images == 2
    assert loaded.dataset_macro_dice == pytest.approx(0.6)
    assert [img.image_id for img in loaded.images] == ["img_0", "img_1"]

    _validate_eval_metadata(_eval_metadata("1", "2"), _eval_metadata("3", "2"), 0.50)

    with pytest.raises(ValueError, match="threshold"):
        _validate_eval_metadata(
            _eval_metadata("1", "2", threshold=0.40), _eval_metadata("3", "2"), 0.50
        )

    with pytest.raises(ValueError, match="Split SHA-256 mismatch"):
        _validate_eval_metadata(
            _eval_metadata("1", "2"), _eval_metadata("3", "4"), 0.50
        )

    with pytest.raises(ValueError, match="must be distinct"):
        _validate_eval_metadata(
            _eval_metadata("1", "2"), _eval_metadata("1", "2"), 0.50
        )

    with pytest.raises(ValueError, match="missing"):
        _validate_eval_metadata({}, _eval_metadata("3", "2"), 0.50)

    with pytest.raises(ValueError, match="49 holdout images"):
        _validate_eval_metadata(
            _eval_metadata("1", "2", num_images=48), _eval_metadata("3", "2"), 0.50
        )


def _eval_metadata(
    checkpoint_digit: str,
    split_digit: str,
    *,
    threshold: float = 0.50,
    num_images: int = 49,
) -> dict[str, object]:
    return {
        "split": "test",
        "threshold": threshold,
        "split_sha256": split_digit * 64,
        "checkpoint_sha256": checkpoint_digit * 64,
        "num_images": num_images,
    }


def test_evaluate_s0_main_inference_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    import torch
    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ribmapx.segmentation.model import build_model
    from scripts import evaluate_s0

    config = yaml.safe_load(
        Path("configs/segmentation/s0.yaml").read_text(encoding="utf-8")
    )
    model = build_model(config, pretrained=False)
    ckpt_path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict()}, ckpt_path)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"sha256": "test_split_sha"}), encoding="utf-8")

    class _DummyVinDrDataset:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.n = 2

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, idx: int) -> dict[str, object]:
            return {
                "image": torch.zeros((3, 64, 64), dtype=torch.float32),
                "masks": torch.zeros((20, 64, 64), dtype=torch.float32),
                "valid_channels": torch.ones(20, dtype=torch.bool),
                "split": "val",
                "metadata": {
                    "image_id": f"dummy_{idx:03d}",
                    "original_shape": (64, 64),
                },
            }

    monkeypatch.setattr(
        evaluate_s0, "_resolve_sources", lambda *a, **kw: (tmp_path, tmp_path)
    )
    monkeypatch.setattr(evaluate_s0, "Source", lambda p: p)
    monkeypatch.setattr(
        evaluate_s0, "load_annotations", lambda *a, **kw: ({}, "ann_sha")
    )
    monkeypatch.setattr(evaluate_s0, "VinDrDataset", _DummyVinDrDataset)

    out_dir = tmp_path / "eval_out"
    rc = evaluate_s0.main(
        [
            "--config",
            "configs/segmentation/s0.yaml",
            "--checkpoint",
            str(ckpt_path),
            "--manifest",
            str(manifest_path),
            "--split",
            "val",
            "--output-dir",
            str(out_dir),
            "--skip-surface-distances",
        ]
    )
    assert rc == 0
    full_json = json.loads(
        (out_dir / "evaluation_full.json").read_text(encoding="utf-8")
    )
    assert full_json["num_images"] == 2
    assert full_json["metadata"]["split"] == "val"
    assert full_json["metadata"]["threshold"] == pytest.approx(0.50)
    assert full_json["metadata"]["split_sha256"] == "test_split_sha"
    assert len(full_json["metadata"]["checkpoint_sha256"]) == 64
