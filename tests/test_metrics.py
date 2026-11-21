"""Unit tests for evaluation metrics strictly verifying protocol v1.0 specifications.

Covers:
- Overlap metrics (Dice, IoU, Precision, Recall)
- Boundary distance metrics (HD95, ASSD)
- Image unpadding & coordinate restoration
- Protocol aggregation rules for Macro Dice
- Rib Identification Recall (1-to-1 greedy matching, wrong side, wrong index)
"""

from __future__ import annotations

import math

import numpy as np

from ribmapx.evaluation.metrics import (
    DEFAULT_RIB_LABELS,
    ValidationDiceAccumulator,
    binarize_mask,
    compute_batch_macro_dice,
    compute_confusion_matrix,
    compute_dice,
    compute_hd95_assd,
    compute_iou,
    compute_precision_recall,
    compute_rib_identification,
    evaluate_dataset,
    evaluate_image,
    export_results_to_csv,
    extract_mask_boundary,
    restore_mask_to_original,
)


def test_confusion_matrix_and_overlap_metrics():
    """Verify TP, FP, FN, TN, Dice, IoU, Precision, and Recall."""
    # 10x10 binary masks
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[2:6, 2:6] = 1  # 4x4 = 16 positive pixels

    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[2:6, 2:6] = 1  # Perfect overlap

    tp, fp, fn, tn = compute_confusion_matrix(pred, gt)
    assert tp == 16
    assert fp == 0
    assert fn == 0
    assert tn == 84

    assert compute_dice(pred, gt) == 1.0
    assert compute_iou(pred, gt) == 1.0
    prec, rec = compute_precision_recall(pred, gt)
    assert prec == 1.0
    assert rec == 1.0


def test_disjoint_and_empty_metrics():
    """Verify metrics under edge cases: disjoint, empty prediction, and both empty."""
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[0:2, 0:2] = 1  # 4 pixels

    pred_disjoint = np.zeros((10, 10), dtype=np.uint8)
    pred_disjoint[5:7, 5:7] = 1  # Disjoint 4 pixels

    assert compute_dice(pred_disjoint, gt) == 0.0
    assert compute_iou(pred_disjoint, gt) == 0.0
    prec, rec = compute_precision_recall(pred_disjoint, gt)
    assert prec == 0.0
    assert rec == 0.0

    # Empty prediction on positive GT -> strictly 0.0
    pred_empty = np.zeros((10, 10), dtype=np.uint8)
    assert compute_dice(pred_empty, gt) == 0.0
    assert compute_iou(pred_empty, gt) == 0.0
    prec, rec = compute_precision_recall(pred_empty, gt)
    assert prec == 0.0
    assert rec == 0.0

    # Both empty -> strictly 0.0 (protocol prohibits assigning 1.0)
    gt_empty = np.zeros((10, 10), dtype=np.uint8)
    assert compute_dice(pred_empty, gt_empty) == 0.0
    assert compute_iou(pred_empty, gt_empty) == 0.0


def test_partial_overlap():
    """Verify partial overlap calculation."""
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[0:4, 0:4] = 1  # 16 pixels

    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[2:6, 0:4] = 1  # 16 pixels; overlap is rows 2,3 (8 pixels)

    # TP = 8, FP = 8, FN = 8
    # Dice = 2*8 / (2*8 + 8 + 8) = 16 / 32 = 0.50
    # IoU = 8 / (8 + 8 + 8) = 8 / 24 = 1/3
    assert math.isclose(compute_dice(pred, gt), 0.50)
    assert math.isclose(compute_iou(pred, gt), 1.0 / 3.0)


def test_extract_mask_boundary():
    """Verify 4-connectivity boundary pixel extraction."""
    mask = np.zeros((10, 10), dtype=bool)
    # 5x5 solid square: rows 2 to 6, cols 2 to 6
    mask[2:7, 2:7] = True

    boundary = extract_mask_boundary(mask)
    assert boundary.sum() == 16  # Perimeter of 5x5 square: 4*5 - 4 = 16
    # Interior 3x3 pixels must be False
    assert not boundary[3:6, 3:6].any()

    # Empty mask
    empty_boundary = extract_mask_boundary(np.zeros((10, 10), dtype=bool))
    assert empty_boundary.sum() == 0

    # Pixel touching border
    border_mask = np.zeros((5, 5), dtype=bool)
    border_mask[0, 0] = True
    assert extract_mask_boundary(border_mask)[0, 0]


def test_hd95_and_assd_computation():
    """Verify Hausdorff 95 and ASSD on known geometries."""
    # Identical masks -> distance is 0.0
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[10:30, 10:30] = 1
    hd95, assd = compute_hd95_assd(mask, mask)
    assert math.isclose(hd95, 0.0, abs_tol=1e-5)
    assert math.isclose(assd, 0.0, abs_tol=1e-5)

    # Shifted mask by 3 pixels along X axis
    shifted = np.zeros((50, 50), dtype=np.uint8)
    shifted[10:30, 13:33] = 1
    hd95, assd = compute_hd95_assd(shifted, mask)
    assert math.isclose(hd95, 3.0, abs_tol=0.5)

    # Empty mask -> returns NaN per protocol
    empty = np.zeros((50, 50), dtype=np.uint8)
    hd95_nan, assd_nan = compute_hd95_assd(empty, mask)
    assert math.isnan(hd95_nan)
    assert math.isnan(assd_nan)


def test_restore_mask_to_original():
    """Verify undoing aspect-ratio resize and padding back to original dimensions."""
    orig_shape = (1000, 2000)  # Aspect ratio 1:2
    mask_512 = np.zeros((512, 512), dtype=np.uint8)

    # In 512x512, with original (1000, 2000):
    # scale = min(512/1000, 512/2000) = 512/2000 = 0.256
    # new_h = 256, new_w = 512
    # pad_top = (512 - 256) // 2 = 128
    # Place a square inside the active region
    mask_512[150:200, 100:200] = 1

    restored = restore_mask_to_original(mask_512, orig_shape)
    assert restored.shape == orig_shape
    assert restored.any()

    # Multi-channel restoration
    multi_512 = np.zeros((20, 512, 512), dtype=np.uint8)
    multi_512[0, 150:200, 100:200] = 1
    restored_multi = restore_mask_to_original(multi_512, orig_shape)
    assert restored_multi.shape == (20, 1000, 2000)
    assert restored_multi[0].any()
    assert not restored_multi[1].any()


def test_macro_dice_aggregation_rules():
    """Verify strict protocol aggregation: only valid GT ribs, no 1.0 for double empty."""
    # 20 channels, 50x50
    gt = np.zeros((20, 50, 50), dtype=np.uint8)
    pred = np.zeros((20, 50, 50), dtype=np.uint8)

    # Ground truth only has R1, R2, R3 annotated
    gt[0, 10:20, 10:20] = 1  # R1: 100 pixels
    gt[1, 20:30, 20:30] = 1  # R2: 100 pixels
    gt[2, 30:40, 30:40] = 1  # R3: 100 pixels

    # Predictions:
    # R1: Perfect match -> Dice = 1.0
    pred[0, 10:20, 10:20] = 1
    # R2: 50% overlap -> Dice = 0.50
    pred[1, 20:30, 25:35] = 1
    # R3: Missing entirely -> Dice = 0.0
    # R4 (unannotated in GT): Model predicts false positive -> should NOT pollute Macro Dice
    pred[3, 5:10, 5:10] = 1

    res = evaluate_image(
        pred, gt, image_id="test_img_01", compute_surface_distances=True
    )

    assert res.valid_rib_count == 3
    # Macro Dice = (1.0 + 0.5 + 0.0) / 3 = 0.50
    assert math.isclose(res.macro_dice, 0.50)
    assert res.false_positive_ribs_count == 1
    # R3 had empty pred -> undefined HD95
    assert res.undefined_hd95_count == 1
    assert math.isnan(res.per_rib["R3"].hd95)


def test_rib_identification_recall_greedy():
    """Verify 1-to-1 greedy anatomy matching, wrong-side and wrong-index accounting."""
    labels = DEFAULT_RIB_LABELS
    gt = np.zeros((20, 100, 100), dtype=np.uint8)
    pred = np.zeros((20, 100, 100), dtype=np.uint8)

    # GT ribs: R1 (idx 0), R2 (idx 1), L1 (idx 10)
    gt[0, 10:30, 10:30] = 1  # R1
    gt[1, 40:60, 10:30] = 1  # R2
    gt[10, 10:30, 70:90] = 1  # L1

    # Pred:
    # 1. Matches R1 correctly (same channel & location, IoU = 1.0)
    pred[0, 10:30, 10:30] = 1
    # 2. Predicted on R3 channel (idx 2) at R2 location (IoU = 1.0 with GT R2)
    # -> Wrong index!
    pred[2, 40:60, 10:30] = 1
    # 3. Predicted on R1 channel (idx 0) at L1 location (IoU = 1.0 with GT L1)
    # -> Wrong side!
    pred[0, 10:30, 70:90] = 1

    res = compute_rib_identification(pred, gt, iou_threshold=0.50, labels=labels)

    assert res["total_valid_gt"] == 3
    assert res["localization_matches"] == 3
    assert res["correct_identifications"] == 1  # Only R1
    assert res["wrong_index_count"] == 1  # R2 predicted as R3
    assert res["wrong_side_count"] == 1  # L1 predicted as R1
    assert math.isclose(res["rib_identification_recall"], 1.0 / 3.0)
    assert math.isclose(res["rib_localization_recall"], 1.0)


def test_evaluate_dataset_full():
    """Verify dataset-level aggregation and dictionary serialization."""
    gt_imgs = [np.zeros((20, 30, 30), dtype=np.uint8) for _ in range(2)]
    pred_imgs = [np.zeros((20, 30, 30), dtype=np.uint8) for _ in range(2)]

    # Img 0: R1 has perfect overlap
    gt_imgs[0][0, 5:15, 5:15] = 1
    pred_imgs[0][0, 5:15, 5:15] = 1

    # Img 1: R1 has 0 overlap (empty pred)
    gt_imgs[1][0, 5:15, 5:15] = 1

    dataset_res = evaluate_dataset(
        predictions=pred_imgs,
        ground_truths=gt_imgs,
        image_ids=["case_01", "case_02"],
        compute_surface_distances=True,
    )

    # Img 0 Macro Dice = 1.0, Img 1 Macro Dice = 0.0 -> Dataset Macro Dice = 0.50
    assert math.isclose(dataset_res.dataset_macro_dice, 0.50)
    assert dataset_res.num_images == 2
    assert dataset_res.total_valid_ribs == 2
    assert dataset_res.total_undefined_hd95_count == 1

    d = dataset_res.to_dict()
    assert "dataset_macro_dice" in d
    assert len(d["images"]) == 2
    assert d["dataset_macro_dice"] == 0.50


def test_compute_batch_macro_dice():
    """Verify fast batch macro Dice calculation for Trainer integration."""
    b, c, h, w = 2, 20, 32, 32
    preds = np.zeros((b, c, h, w), dtype=np.float32)
    targets = np.zeros((b, c, h, w), dtype=np.uint8)

    # Batch 0: Rib R1 (channel 0) has perfect match
    targets[0, 0, 10:20, 10:20] = 1
    preds[0, 0, 10:20, 10:20] = 0.95  # Probability > 0.50

    # Batch 1: Rib R1 has empty prediction
    targets[1, 0, 10:20, 10:20] = 1
    preds[1, 0, 10:20, 10:20] = 0.10  # Probability < 0.50

    score = compute_batch_macro_dice(preds, targets, threshold=0.50)
    # Batch 0 Dice = 1.0, Batch 1 Dice = 0.0 -> Mean = 0.50
    assert math.isclose(score, 0.50)

    # Test with 3D input (single image)
    score_single = compute_batch_macro_dice(preds[0], targets[0], threshold=0.50)
    assert math.isclose(score_single, 1.0)


def test_export_results_to_csv(tmp_path):
    """Verify CSV export of per-rib and per-image summaries."""
    gt_imgs = [np.zeros((20, 20, 20), dtype=np.uint8)]
    pred_imgs = [np.zeros((20, 20, 20), dtype=np.uint8)]
    gt_imgs[0][0, 5:10, 5:10] = 1
    pred_imgs[0][0, 5:10, 5:10] = 1

    dataset_res = evaluate_dataset(
        predictions=pred_imgs,
        ground_truths=gt_imgs,
        image_ids=["sample_001"],
        compute_surface_distances=False,
    )

    rib_csv, img_csv = export_results_to_csv(dataset_res, tmp_path)
    assert rib_csv.exists()
    assert img_csv.exists()

    content_rib = rib_csv.read_text(encoding="utf-8")
    assert "R1,1.0000,1.0000" in content_rib

    content_img = img_csv.read_text(encoding="utf-8")
    assert "sample_001" in content_img


def test_binarize_mask_safety():
    """Verify binarize_mask prevents false positives from raw logits or subthreshold probabilities."""
    # Logits: negative values must NOT become True
    raw_logits = np.array([-5.0, -0.1, 0.0, 0.5, 4.0], dtype=np.float32)
    # sigmoid(-5.0) ~ 0.006 -> False
    # sigmoid(-0.1) ~ 0.475 -> False (< 0.50)
    # sigmoid(0.0) = 0.50 -> True (>= 0.50)
    # sigmoid(0.5) ~ 0.622 -> True
    # sigmoid(4.0) ~ 0.982 -> True
    bin_logits = binarize_mask(raw_logits, threshold=0.50)
    assert not bin_logits[0]
    assert not bin_logits[1]
    assert bin_logits[2]
    assert bin_logits[3]
    assert bin_logits[4]

    # Probabilities in [0, 1]
    probs = np.array([0.1, 0.49, 0.50, 0.8], dtype=np.float32)
    bin_probs = binarize_mask(probs, threshold=0.50)
    assert not bin_probs[0]
    assert not bin_probs[1]
    assert bin_probs[2]
    assert bin_probs[3]


def test_evaluate_image_with_raw_logits():
    """Verify evaluate_image handles raw float logits directly without pre-thresholding."""
    gt = np.zeros((20, 20, 20), dtype=np.uint8)
    gt[0, 5:15, 5:15] = 1  # 100 pixels

    # Raw logits: strongly negative everywhere except at GT location
    pred_logits = np.full((20, 20, 20), -6.0, dtype=np.float32)
    pred_logits[0, 5:15, 5:15] = 6.0  # High confidence positive

    res = evaluate_image(
        pred_logits, gt, image_id="logits_test", compute_surface_distances=False
    )
    assert math.isclose(res.macro_dice, 1.0)
    assert res.false_positive_ribs_count == 0


def test_validation_dice_accumulator():
    """Verify ValidationDiceAccumulator contract with Trainer validation batches."""
    acc = ValidationDiceAccumulator()
    # Batch with 2 images, 20 channels, 16x16
    logits = np.full((2, 20, 16, 16), -5.0, dtype=np.float32)
    masks = np.zeros((2, 20, 16, 16), dtype=np.float32)
    valid = np.zeros((2, 20), dtype=bool)

    # Img 0: Rib R1 (channel 0) perfect match
    logits[0, 0, 2:8, 2:8] = 5.0
    masks[0, 0, 2:8, 2:8] = 1.0
    valid[0, 0] = True

    # Img 1: Rib R2 (channel 1) empty prediction (miss)
    masks[1, 1, 2:8, 2:8] = 1.0
    valid[1, 1] = True

    batch = {"masks": masks, "valid_channels": valid}
    acc.update(logits, batch)
    result = acc.compute()
    assert "macro_dice" in result
    # Img 0 Dice = 1.0, Img 1 Dice = 0.0 -> Mean = 0.50
    assert math.isclose(result["macro_dice"], 0.50)
