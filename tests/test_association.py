"""Offline unit and integration tests for FRAC-04 association, abstention, pipeline, and overlays."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from ribmapx.association.matcher import (
    MatcherConfig,
    _match_boxes_greedy,
    associate_box,
    associate_detections,
    associate_with_context,
    evaluate_association_cohort,
    extract_rib_centerline,
    prepare_rib_context,
)
from ribmapx.detection.data import prepare as prepare_det_image
from ribmapx.detection.data import restore as restore_det_prediction
from ribmapx.pipeline.inference import (
    RibMapXPipeline,
    expected_weight_sha256,
    load_frac04_config,
    prepare_seg_image,
    read_radiograph,
    restore_prob_mask_to_original,
    verify_file_sha256,
)
from ribmapx.preprocessing.vindr import geometry
from ribmapx.segmentation.model import RIB_LABELS
from ribmapx.uncertainty.abstention import (
    ASSIGNED_STATUS,
    UNDETERMINED_STATUS,
    AbstentionConfig,
    summarize_abstentions,
)
from ribmapx.visualization.overlay import render_overlay, save_overlay


def _empty_masks(h: int = 200, w: int = 240, *, dtype=np.float32) -> np.ndarray:
    return np.zeros((20, h, w), dtype=dtype)


def _paint_rib(
    masks: np.ndarray,
    rib_id: str,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    value: float = 0.92,
) -> None:
    idx = RIB_LABELS.index(rib_id)
    masks[idx, y0:y1, x0:x1] = value


def test_frac04_config_loads_and_locks_canonical_order() -> None:
    cfg = load_frac04_config("configs/association/frac04.yaml")
    assert tuple(cfg["labels"]["order"]) == RIB_LABELS
    assert cfg["datasets"]["xraydar"]["has_expert_rib_id_labels"] is False
    assert cfg["datasets"]["drr_projected"]["has_geometric_rib_id_labels"] is True
    for key in ("SEG-S0", "SEG-S1"):
        rev = cfg["models"]["segmentation"][key]["hf_revision"]
        assert isinstance(rev, str) and len(rev) == 40
    for key in ("F0", "F1-PROJECTED"):
        rev = cfg["models"]["detection"][key]["hf_revision"]
        assert isinstance(rev, str) and len(rev) == 40


def test_patient_centric_left_right_assignment() -> None:
    masks = _empty_masks(200, 240)
    # Patient right (R6) appears on image left; patient left (L6) on image right.
    _paint_rib(masks, "R6", 80, 100, 20, 100, value=0.95)
    _paint_rib(masks, "L6", 80, 100, 140, 220, value=0.95)

    res_right_patient = associate_box((40, 82, 70, 98), 0.85, masks)
    res_left_patient = associate_box((160, 82, 190, 98), 0.85, masks)

    assert res_right_patient.status == ASSIGNED_STATUS
    assert res_right_patient.rib_id == "R6"
    assert res_right_patient.side == "R"
    assert res_left_patient.status == ASSIGNED_STATUS
    assert res_left_patient.rib_id == "L6"
    assert res_left_patient.side == "L"


def test_overlapping_r5_r6_triggers_abstention_without_argmax() -> None:
    masks = _empty_masks(200, 240)
    # Deliberately overlap R5 and R6 identically inside the fracture box.
    _paint_rib(masks, "R5", 70, 110, 30, 110, value=0.90)
    _paint_rib(masks, "R6", 70, 110, 30, 110, value=0.90)

    abstained = associate_box((50, 78, 86, 102), 0.80, masks, use_abstention=True)
    forced = associate_box((50, 78, 86, 102), 0.80, masks, use_abstention=False)

    assert abstained.status == UNDETERMINED_STATUS
    assert abstained.rib_id is None
    assert abstained.reason == "ambiguous_overlap"
    assert len(abstained.rib_candidates) == 2
    assert {c.rib_id for c in abstained.rib_candidates} == {"R5", "R6"}
    assert abstained.margin == pytest.approx(0.0)
    # Without abstention, deterministic tie-breaker still returns one candidate.
    assert forced.status == ASSIGNED_STATUS
    assert forced.rib_id == "R5"


def test_abstention_reasons_cover_missing_scope_oob_and_low_conf() -> None:
    empty = _empty_masks(100, 120)
    assert associate_box((10, 10, 30, 30), 0.9, empty).reason == "no_rib_masks"

    masks = _empty_masks(100, 120)
    _paint_rib(masks, "R4", 20, 40, 20, 80, value=0.9)

    assert associate_box((-5, 20, 20, 40), 0.9, masks).reason == "out_of_bounds"
    assert associate_box((20, 20, 20, 40), 0.9, masks).reason == "geometry_invalid"
    assert (
        associate_box((25, 22, 45, 38), 0.9, masks, scope_hint="floating_11_12").reason
        == "outside_target_20_ribs"
    )
    assert (
        associate_box((95, 80, 115, 95), 0.9, masks).reason
        == "no_candidate_within_reach"
    )

    low_det_cfg = AbstentionConfig(min_det_score=0.5)
    assert (
        associate_box(
            (25, 22, 45, 38), 0.3, masks, abstention_config=low_det_cfg
        ).reason
        == "low_detection_confidence"
    )

    low_seg_masks = _empty_masks(100, 120)
    _paint_rib(low_seg_masks, "R4", 20, 40, 20, 80, value=0.55)
    low_seg_cfg = AbstentionConfig(min_seg_confidence=0.75)
    assert (
        associate_box(
            (25, 22, 45, 38),
            0.9,
            low_seg_masks,
            matcher_config=MatcherConfig(mask_threshold=0.5),
            abstention_config=low_seg_cfg,
        ).reason
        == "low_segmentation_confidence"
    )


def test_label_order_and_coordinate_mismatch_fail_closed() -> None:
    masks = _empty_masks(64, 80)
    with pytest.raises(ValueError, match="canonical label order"):
        associate_box(
            (5, 5, 15, 15), 0.8, masks, label_order=tuple(reversed(RIB_LABELS))
        )
    with pytest.raises(ValueError, match="Coordinate mismatch"):
        associate_box((5, 5, 15, 15), 0.8, masks, image_shape_hw=(512, 512))
    with pytest.raises(ValueError, match="probabilities in"):
        raw_logits = np.full((20, 64, 80), -2.0, dtype=np.float32)
        associate_box((5, 5, 15, 15), 0.8, raw_logits)


def test_centerline_handles_curved_and_empty_masks() -> None:
    assert extract_rib_centerline(np.zeros((20, 20), dtype=bool)).shape == (0, 2)
    mask = np.zeros((40, 80), dtype=bool)
    for x in range(10, 70):
        y = int(20 + 6 * np.sin((x - 10) / 10.0))
        mask[y - 2 : y + 3, x] = True
    pts = extract_rib_centerline(mask)
    assert len(pts) == 60
    assert pts[:, 1].min() == pytest.approx(10.0)
    assert pts[:, 1].max() == pytest.approx(69.0)


@pytest.mark.parametrize("shape", [(160, 240), (240, 160)])
def test_native_geometry_restoration_portrait_and_landscape(
    shape: tuple[int, int],
) -> None:
    h, w = shape
    seg_cfg = {
        "preprocessing": {
            "input_size": [512, 512],
            "intensity_clip_percentiles": [1, 99],
            "imagenet_mean": [0.485, 0.456, 0.406],
            "imagenet_std": [0.229, 0.224, 0.225],
        }
    }
    det_cfg = {"model": {"input_size": 2048}}
    rng = np.random.default_rng(7)
    image = rng.random((h, w), dtype=np.float32)
    seg_t, seg_meta = prepare_seg_image(image, seg_cfg)
    assert seg_t.shape == (3, 512, 512)
    assert seg_meta == geometry((h, w), [512, 512])

    # Place a probability blob in native space, letterbox into 512, restore back.
    probs_512 = np.zeros((20, 512, 512), dtype=np.float32)
    nh, nw = seg_meta["resized_shape"]
    top, _, left, _ = seg_meta["padding"]
    probs_512[5, top + nh // 4 : top + nh // 2, left + nw // 4 : left + nw // 2] = 0.9
    restored_probs = restore_prob_mask_to_original(probs_512, seg_meta)
    assert restored_probs.shape == (20, h, w)
    assert float(restored_probs[5, h // 3, w // 3]) == pytest.approx(0.9, abs=0.05)

    # Box near content border survives det prepare -> restore in native coords.
    native_box = (2.0, 4.0, 42.0, 36.0)
    det_t, target, det_meta = prepare_det_image(
        image, (native_box,), (), det_cfg, train=False
    )
    assert det_t.shape == (3, 2048, 2048)
    restored = restore_det_prediction(
        {
            "boxes": target["boxes"],
            "scores": torch.tensor([0.88]),
            "labels": torch.tensor([1]),
        },
        det_meta,
    )
    np.testing.assert_allclose(restored["boxes"][0].numpy(), native_box, atol=0.5)


def test_evaluate_association_cohort_gt_and_e2e_abstention_comparison() -> None:
    masks = _empty_masks(120, 160)
    _paint_rib(masks, "R3", 15, 35, 20, 70, value=0.95)
    _paint_rib(masks, "R5", 50, 80, 20, 70, value=0.90)
    _paint_rib(masks, "R6", 50, 80, 20, 70, value=0.90)  # exact overlap with R5

    gt_boxes = [
        {"bbox_xyxy": [30, 18, 55, 32], "rib_id": "R3", "rib_scope": "target_20"},
        {"bbox_xyxy": [30, 55, 55, 75], "rib_id": "R6", "rib_scope": "target_20"},
        {"bbox_xyxy": [30, 95, 55, 112], "rib_id": None, "rib_scope": "floating_11_12"},
    ]
    gt_xyxy = [g["bbox_xyxy"] for g in gt_boxes]

    res_no = associate_detections(
        gt_xyxy, [1.0] * 3, masks, scope_hints=None, use_abstention=False
    )
    res_yes = associate_detections(
        gt_xyxy, [1.0] * 3, masks, scope_hints=None, use_abstention=True
    )
    eval_no = evaluate_association_cohort(
        [{"image_id": "img1", "gt_boxes": gt_boxes, "associations": res_no}],
        mode="gt_boxes",
    )
    eval_yes = evaluate_association_cohort(
        [{"image_id": "img1", "gt_boxes": gt_boxes, "associations": res_yes}],
        mode="gt_boxes",
    )

    # Blind evaluation (no GT scope_hints leakage!): abstention catches R5/R6
    # ambiguity (raising selective accuracy 50% -> 100%) AND rejects the floating
    # rib geometrically because no target-20 rib mask reaches it.
    assert eval_no["association"]["rib_id_accuracy_answered"] == pytest.approx(0.5)
    assert eval_yes["association"]["rib_id_accuracy_answered"] == pytest.approx(1.0)
    assert eval_yes["association"]["coverage"] == pytest.approx(0.5)
    assert eval_yes["non_target_rejection_rate"] == pytest.approx(1.0)
    assert res_yes[2].reason == "no_candidate_within_reach"

    # Pred-box end-to-end mode with one TP (R3), one FP, and one ignored box.
    pred_boxes = [[31, 18, 56, 32], [110, 80, 140, 100], [10, 10, 20, 20]]
    pred_scores = [0.9, 0.7, 0.6]
    e2e_res = associate_detections(pred_boxes, pred_scores, masks, use_abstention=True)
    eval_e2e = evaluate_association_cohort(
        [
            {
                "image_id": "img1",
                "gt_boxes": gt_boxes,
                "ignore_boxes": [[10, 10, 20, 20]],
                "associations": e2e_res,
            }
        ],
        mode="pred_boxes",
        match_iou=0.50,
    )
    assert eval_e2e["detection"]["tp"] == 1
    assert eval_e2e["detection"]["fp"] == 1
    assert eval_e2e["detection"]["ignored_predictions"] == 1
    assert eval_e2e["end_to_end"]["joint_correct_box_and_rib"] == 1
    assert eval_e2e["end_to_end"]["joint_accuracy_all_eligible_gt"] == pytest.approx(
        0.5
    )
    assert summarize_abstentions(res_yes)["undetermined"] == 2


class _FakeSegModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.full((x.shape[0], 20, 512, 512), -6.0, device=x.device)
        # Activate R6 on the patient-right (image-left) middle band.
        logits[:, 5, 220:290, 80:220] = 6.0
        return logits


class _FakeDetModel(nn.Module):
    def __init__(self, det_meta: dict) -> None:
        super().__init__()
        self.det_meta = det_meta

    def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        # Emit a box directly inside the letterboxed region of R6.
        nh, nw = self.det_meta["resized_shape"]
        top, _, left, _ = self.det_meta["padding"]
        x0 = left + nw * 0.22
        x1 = left + nw * 0.36
        y0 = top + nh * 0.45
        y1 = top + nh * 0.55
        return [
            {
                "boxes": torch.tensor([[x0, y0, x1, y1]], dtype=torch.float32),
                "scores": torch.tensor([0.82], dtype=torch.float32),
                "labels": torch.tensor([1], dtype=torch.int64),
            }
        ]


def test_pipeline_and_overlay_integration(tmp_path: Path) -> None:
    cfg = load_frac04_config("configs/association/frac04.yaml")
    seg_cfg = {
        "preprocessing": {
            "input_size": [512, 512],
            "intensity_clip_percentiles": [1, 99],
            "imagenet_mean": [0.485, 0.456, 0.406],
            "imagenet_std": [0.229, 0.224, 0.225],
        }
    }
    det_cfg = {"model": {"input_size": 2048}}
    image = np.linspace(0.0, 1.0, 300 * 400, dtype=np.float32).reshape(300, 400)
    det_meta = geometry(image.shape, [2048, 2048])

    pipe = RibMapXPipeline(
        seg_model=_FakeSegModel(),
        seg_config=seg_cfg,
        det_model=_FakeDetModel(det_meta),
        det_config=det_cfg,
        matcher_config=MatcherConfig.from_mapping(cfg["association"]),
        abstention_config=AbstentionConfig.from_mapping(cfg["abstention"]),
        seg_label="FAKE-SEG",
        det_label="FAKE-DET",
    )
    out = pipe.predict_image(image, image_id="syn01", return_probs=True)
    assert out["original_shape_hw"] == [300, 400]
    assert len(out["associations"]) == 1
    assert out["associations"][0]["status"] == ASSIGNED_STATUS
    assert out["associations"][0]["rib_id"] == "R6"

    overlay_img = render_overlay(
        image,
        rib_masks=out["rib_probs"],
        associations=out["associations"],
        gt_boxes=[{"bbox_xyxy": [85, 130, 150, 170], "rib_id": "R6"}],
    )
    assert overlay_img.size == (400, 300)

    saved = save_overlay(
        tmp_path / "overlay.png",
        image,
        rib_masks=out["rib_probs"],
        associations=out["associations"],
    )
    with Image.open(saved) as im:
        assert im.size == (400, 300)


def test_verify_file_sha256_and_test_mode_gate(tmp_path: Path) -> None:
    sample = tmp_path / "dummy.json"
    sample.write_text(json.dumps({"ok": True}), encoding="utf-8")
    digest = verify_file_sha256(sample, None)
    assert verify_file_sha256(sample, digest) == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_file_sha256(sample, "0" * 64)

    from scripts.evaluate_frac04 import main as eval_main

    with pytest.raises(ValueError, match="BLOCKED: xraydar-test"):
        eval_main(
            [
                "--mode",
                "xraydar-test",
                "--output-dir",
                str(tmp_path / "out"),
                "--seg-checkpoint",
                str(sample),
            ]
        )


def test_context_reuse_and_locked_config_and_annotations_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    masks = _empty_masks(100, 120)
    _paint_rib(masks, "R6", 30, 50, 15, 55, value=0.9)
    boxes = [[20, 32, 42, 46]]
    scores = [0.75]
    direct = associate_detections(boxes, scores, masks)
    cache, hw = prepare_rib_context(masks)
    reused = associate_with_context(boxes, scores, cache, hw)
    assert [a.to_dict() for a in reused] == [a.to_dict() for a in direct]

    locked_sha = verify_file_sha256(
        "configs/association/xraydar_val_locked_v1.json",
        "8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433",
    )
    assert len(locked_sha) == 64

    cfg = load_frac04_config("configs/association/frac04.yaml")
    assert (
        cfg["models"]["segmentation"]["SEG-S1-PRETRAIN"]["checkpoint_sha256"]
        == "a976b812748129a11447beee237846c71b53aa9c1f9c888345a4aac59ca9e3bc"
    )

    from scripts import evaluate_frac04

    ann_path = tmp_path / "annotations.jsonl"
    record = {
        "xray_id": "12345",
        "image_file": "images/12345.png",
        "consensus_labels": ["rib fracture"],
        "bounding_boxes": [
            {
                "label": "rib fracture",
                "annotator": "r1",
                "x_min": 10.0,
                "y_min": 20.0,
                "x_max": 30.0,
                "y_max": 40.0,
            }
        ],
    }
    ann_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    fake_sha = verify_file_sha256(ann_path, None)
    monkeypatch.setattr(evaluate_frac04, "ANNOTATION_SHA", fake_sha)
    resolved = evaluate_frac04._load_test_targets_from_annotations(
        [{"image_relpath": "images/12345.png"}], ann_path
    )
    assert resolved["images/12345.png"]["image_status"] == "single_reader"
    assert resolved["images/12345.png"]["boxes"] == [
        {"bbox_xyxy": [10.0, 20.0, 30.0, 40.0], "reader_count": 1}
    ]

    bad_path = tmp_path / "bad_annotations.jsonl"
    bad_record = {**record, "image_file": "images/99999.png"}
    bad_path.write_text(json.dumps(bad_record) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        evaluate_frac04, "ANNOTATION_SHA", verify_file_sha256(bad_path, None)
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        evaluate_frac04._load_test_targets_from_annotations(
            [{"image_relpath": "images/12345.png"}], bad_path
        )


def test_review_regressions_ignore_denom_sha_edges_and_fast_sweep(
    tmp_path: Path,
) -> None:
    # P1-1: FRAC-03 ignore semantics — positive priority & duplicate remains FP (-1).
    gt = [(10.0, 10.0, 50.0, 50.0)]
    ign = [(10.0, 10.0, 50.0, 50.0)]
    matches, _ = _match_boxes_greedy(
        [
            (10.0, 10.0, 50.0, 50.0),
            (10.0, 10.0, 50.0, 50.0),
            (90.0, 90.0, 100.0, 100.0),
        ],
        [0.9, 0.8, 0.7],
        gt,
        ign + [(88.0, 88.0, 102.0, 102.0)],
        match_iou=0.50,
    )
    assert matches == [0, -1, -2]

    # P1-2: pred_boxes non-target denominator uses matched non-target TPs (not missed GTs).
    cohort = evaluate_association_cohort(
        [
            {
                "image_id": "nt1",
                "gt_boxes": [
                    {
                        "bbox_xyxy": [10, 10, 30, 30],
                        "rib_id": None,
                        "rib_scope": "floating_11_12",
                    }
                ],
                "associations": [],
            }
        ],
        mode="pred_boxes",
    )
    assert cohort["non_target_gt_boxes"] == 1
    assert cohort["non_target_rejection_denominator"] == 0
    assert cohort["non_target_rejection_rate"] is None

    # P1-3: expected_weight_sha256 distinguishes .pt vs .safetensors.
    cfg = load_frac04_config("configs/association/frac04.yaml")
    f0 = cfg["models"]["detection"]["F0"]
    assert expected_weight_sha256(f0, "best.pt") == f0["checkpoint_sha256"]
    assert expected_weight_sha256(f0, "model.safetensors") == f0["safetensors_sha256"]

    # P2: len != 4 box and NaN det_score (even with use_abstention=False) fail closed.
    masks = _empty_masks(100, 120)
    _paint_rib(masks, "R4", 20, 40, 20, 80, value=0.9)
    assert associate_box((10, 20, 30), 0.8, masks).reason == "geometry_invalid"
    assert associate_box((10, 20, 30, 40, 50), 0.8, masks).reason == "geometry_invalid"
    nan_res = associate_box((25, 22, 45, 38), float("nan"), masks, use_abstention=False)
    assert nan_res.status == UNDETERMINED_STATUS
    assert nan_res.reason == "invalid_detection_score"

    # P2: restore_prob_mask_to_original rejects mismatched probability grids.
    meta = geometry((160, 240), [512, 512])
    with pytest.raises(ValueError, match="does not match geometry target"):
        restore_prob_mask_to_original(np.zeros((20, 256, 256), dtype=np.float32), meta)

    # P2: read_radiograph resolves symlinks pointing outside parent dir.
    real_dir = tmp_path / "blobs"
    link_dir = tmp_path / "snapshots"
    real_dir.mkdir()
    link_dir.mkdir()
    real_png = real_dir / "img.png"
    Image.fromarray(np.full((32, 32), 120, dtype=np.uint8)).save(real_png)
    link_png = link_dir / "img.png"
    try:
        link_png.symlink_to(real_png)
    except OSError:
        pass
    else:
        arr = read_radiograph(link_png)
        assert arr.shape == (32, 32)

    # P2: overlay handles out_of_bounds, NaN boxes, and X-Raydar GT boxes without rib_id.
    img = np.linspace(0, 1, 100 * 120, dtype=np.float32).reshape(100, 120)
    rendered = render_overlay(
        img,
        associations=[
            {
                "bbox_xyxy": [140.0, 20.0, 160.0, 40.0],
                "det_score": 0.7,
                "status": "undetermined",
                "rib_id": None,
                "reason": "out_of_bounds",
            },
            {
                "bbox_xyxy": [float("nan"), 10.0, 20.0, 30.0],
                "det_score": float("nan"),
                "status": "undetermined",
                "rib_id": None,
                "reason": "geometry_invalid",
            },
        ],
        gt_boxes=[{"bbox_xyxy": [10.0, 10.0, 30.0, 30.0]}],
    )
    assert rendered.size == (120, 100)

    # P2: O(N log N) threshold sweep selects the highest-recall feasible threshold.
    from scripts.evaluate_frac04 import _select_operating_thresholds

    preds = [
        {
            "boxes": torch.tensor(
                [[10.0, 10.0, 40.0, 40.0], [80.0, 80.0, 100.0, 100.0]]
            ),
            "scores": torch.tensor([0.8, 0.4]),
        },
        {
            "boxes": torch.tensor([[60.0, 60.0, 90.0, 90.0]]),
            "scores": torch.tensor([0.6]),
        },
    ]
    tgts = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0]]),
            "ignore_boxes": torch.empty((0, 4)),
        },
        {
            "boxes": torch.empty((0, 4)),
            "ignore_boxes": torch.empty((0, 4)),
        },
    ]
    selected = _select_operating_thresholds(preds, tgts, {"match_iou": 0.50}, [0.5])
    assert selected["0.5"]["tp"] == 1
    assert selected["0.5"]["fp"] <= 1
    assert selected["0.5"]["threshold"] == pytest.approx(0.8)
