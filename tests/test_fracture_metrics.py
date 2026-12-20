"""Lesion metrics: known counts, thresholds, duplicates, empty films and ignore."""

import pytest
import torch

from ribmapx.detection.release import load_config
from ribmapx.evaluation.fracture import evaluate_detections

A = [0, 0, 8, 8]
B = [16, 0, 48, 32]
C = [65, 0, 83, 18]


def boxes(data: list) -> torch.Tensor:
    return torch.tensor(data, dtype=torch.float32).reshape(-1, 4)


def prediction(coords: list, scores: list) -> dict:
    return {"boxes": boxes(coords), "scores": torch.tensor(scores, dtype=torch.float32)}


def target(coords: list, ignored: list | None = None) -> dict:
    return {
        "boxes": boxes(coords),
        "ignore_boxes": boxes(ignored or []),
        "size_px": torch.tensor([b[2] - b[0] for b in coords]),
    }


def score(preds: list, targets: list) -> dict:
    return evaluate_detections(preds, targets, load_config()["evaluation"])


def test_froc_ties_duplicates_and_negatives() -> None:
    results = score(
        [
            prediction([A, B, A], [0.9, 0.7, 0.65]),
            prediction([C], [0.7]),
            prediction([], []),
        ],
        [target([A, B]), target([]), target([])],
    )
    assert [results[k] for k in ("tp", "fp", "fn", "negative_images")] == [2, 2, 0, 2]
    assert results["fp_per_image"] == 2 / 3
    assert results["recall"] == 1 and results["precision"] == 0.5
    assert results["froc"]["0.25"] == 0.5
    assert results["froc"]["0.5"] == 1
    assert [x["recall"] for x in results["recall_by_size"]] == [1, None, 1]
    assert results["froc_curve"][-1]["fp_per_image"] == 2 / 3


def test_positive_beats_ignore_then_duplicate_counts() -> None:
    results = score(
        [prediction([A, A, [66, 0, 70, 4]], [0.96, 0.91, 0.8])], [target([A], [A, C])]
    )
    assert results["tp"] == results["fp"] == results["ignored_predictions"] == 1
    assert results["ap50"] == results["map_50_95"] == 1


def test_ap_uses_all_scores_not_operating_cutoff() -> None:
    # One FP then one exact TP. The low-score TP still contributes to AP and FROC.
    results = score([prediction([B, A], [0.51, 0.4])], [target([A])])
    assert results["recall"] == results["precision"] == 0
    assert results["map_50_95"] == 0.5
    assert results["froc"]["0.5"] == 0 and results["froc"]["1.0"] == 1


def test_iou_boundaries_and_interpolated_recall_grid() -> None:
    results = score([prediction([[0, 0, 4, 8]], [0.5])], [target([A, B])])
    assert results["tp"] == 1 and results["recall"] == 0.5
    assert results["ap50"] == pytest.approx(51 / 101)
    assert results["ap75"] == 0
    assert results["map_50_95"] == pytest.approx(51 / 1010)


def test_matches_best_still_available_gt() -> None:
    results = score([prediction([A, A], [1, 0.8])], [target([A, [1, 0, 9, 8]])])
    assert results["tp"] == 2 and results["fp"] == 0


def test_empty_detections_and_missing_reference() -> None:
    results = score([prediction([], [])], [target([A])])
    assert results["precision"] is None
    assert results["fn"] == 1 and results["map_50_95"] == results["froc_mean"] == 0
    with pytest.raises(ValueError, match="positive"):
        score([prediction([], [])], [target([])])
    with pytest.raises(ValueError, match="scores"):
        score([prediction([B], [float("nan")])], [target([A])])
    with pytest.raises(ValueError, match="paired"):
        score([], [target([A])])
