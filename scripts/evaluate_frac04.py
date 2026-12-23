"""Evaluate FRAC-04 anatomical association and integrated detection-segmentation pipeline.

Modes:
  - ``drr``: Evaluates the full 2x3 matrix on FRAC-02 ``detector_projected.json`` +
    S1 PA DRR images/masks (GT BBox + GT mask, GT BBox + Pred mask, Pred BBox + Pred mask),
    comparing abstention OFF vs ON. Strictly separates ``val/val`` (unseen in both S1
    and F1) from ``val/train`` (seen during S1 training).
  - ``xraydar-val``: Runs locked detector(s) + segmentation on X-Raydar validation
    (149 images), computes FRAC-03 detection metrics, sweeps operating thresholds under
    pre-specified FP/image budgets (validation only!), summarizes abstention reasons,
    and saves QA overlays outside Git. Explicitly records that X-Raydar has no expert
    ``rib_id`` ground truth.
  - ``xraydar-test``: Strictly gated ONE-SHOT evaluation on the 188 reserved X-Raydar
    test images. Requires ``--unlock-test`` and ``--locked-config`` pointing to the
    frozen validation-selected thresholds/config.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.ops import box_iou

from ribmapx.association.matcher import (
    MatcherConfig,
    associate_with_context,
    evaluate_association_cohort,
    prepare_rib_context,
)
from ribmapx.detection.model import ignored_candidates
from ribmapx.detection.xraydar import (
    ANNOTATION_SHA,
    FILES,
    _fetch,
    _localized_ribs,
    validate_plan,
)
from ribmapx.evaluation.fracture import _matches, evaluate_detections
from ribmapx.pipeline.inference import (
    RibMapXPipeline,
    expected_weight_sha256,
    load_detection_model,
    load_frac04_config,
    load_segmentation_model,
    prepare_seg_image,
    read_radiograph,
    restore_prob_mask_to_original,
    verify_file_sha256,
)
from ribmapx.uncertainty.abstention import AbstentionConfig, summarize_abstentions
from ribmapx.visualization.overlay import save_overlay


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _safe_child_path(root: Path, rel: str) -> Path:
    root_resolved = root.resolve()
    target = (root_resolved / rel).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"Unsafe relative path escapes root {root}: {rel!r}")
    return target


def _box_size_px(box_xyxy: Sequence[float], det_meta: Mapping[str, Any]) -> float:
    h, w = (int(v) for v in det_meta["original_shape"])
    nh, nw = (int(v) for v in det_meta["resized_shape"])
    x0, y0, x1, y1 = (float(v) for v in box_xyxy)
    area = max(0.0, (x1 - x0) * (nw / w)) * max(0.0, (y1 - y0) * (nh / h))
    return math.sqrt(max(area, 1e-12))


def _load_drr_masks_npz(path: Path, expected_sha256: str | None) -> np.ndarray:
    verify_file_sha256(path, expected_sha256)
    with np.load(path, allow_pickle=False) as archive:
        masks = np.asarray(archive["masks"])
    if masks.ndim != 3 or masks.shape[0] != 20:
        raise ValueError(f"Unexpected DRR mask shape {masks.shape} in {path}")
    return (masks > 0).astype(np.uint8)


def _select_operating_thresholds(
    predictions: Sequence[dict[str, torch.Tensor]],
    targets: Sequence[dict[str, torch.Tensor]],
    det_eval_cfg: Mapping[str, Any],
    fp_budgets: Sequence[float],
) -> dict[str, dict[str, Any]]:
    """Select attainable score thresholds on VALIDATION ONLY in O(N log N) time.

    Computes greedy IoU=0.50 matching once (identical to ``fracture.py:_matches``)
    and sweeps every unique descending score boundary using cumulative counts.
    """
    if not predictions or len(predictions) != len(targets):
        raise ValueError("Expected paired predictions and references")
    n_images = len(predictions)
    n_gt = 0
    score_chunks: list[np.ndarray] = []
    match_chunks: list[np.ndarray] = []
    for pred, target in zip(predictions, targets, strict=True):
        boxes, gt, ignored = pred["boxes"], target["boxes"], target["ignore_boxes"]
        s = pred["scores"]
        order = torch.argsort(s, descending=True, stable=True)
        score_chunks.append(s[order].detach().cpu().numpy())
        overlap = box_iou(boxes[order], gt).numpy()
        ambiguous = ignored_candidates(boxes[order], ignored).numpy()
        primary = _matches(overlap, ambiguous)[:, 0]
        match_chunks.append(primary)
        n_gt += len(gt)
    if not n_gt:
        raise ValueError("Validation threshold selection requires positive GT boxes")

    all_scores = np.concatenate(score_chunks) if score_chunks else np.empty((0,))
    all_matches = (
        np.concatenate(match_chunks) if match_chunks else np.empty((0,), dtype=np.int32)
    )
    rank = np.argsort(-all_scores, kind="stable")
    scores = all_scores[rank]
    matches = all_matches[rank]

    keep = matches != -2
    scores = scores[keep]
    matches = matches[keep]

    evaluated_candidates: list[dict[str, Any]] = []
    if not scores.size or float(scores[0]) < 1.0:
        evaluated_candidates.append(
            {
                "threshold": 1.0,
                "tp": 0,
                "fp": 0,
                "fn": n_gt,
                "precision": None,
                "recall": 0.0,
                "fp_per_image": 0.0,
            }
        )
    if scores.size:
        ends = np.flatnonzero(np.diff(scores, append=-1.0) != 0)
        cum_tp = np.cumsum(matches >= 0)[ends]
        cum_fp = np.cumsum(matches == -1)[ends]
        for idx, tp_v, fp_v in zip(ends, cum_tp, cum_fp, strict=True):
            tp_i = int(tp_v)
            fp_i = int(fp_v)
            evaluated_candidates.append(
                {
                    "threshold": float(scores[idx]),
                    "tp": tp_i,
                    "fp": fp_i,
                    "fn": n_gt - tp_i,
                    "precision": (tp_i / (tp_i + fp_i)) if (tp_i + fp_i) > 0 else None,
                    "recall": tp_i / n_gt,
                    "fp_per_image": fp_i / n_images,
                }
            )
    # Note: match_iou from det_eval_cfg is always 0.50 per FRAC-03 lock.
    if float(det_eval_cfg.get("match_iou", 0.50)) != 0.50:
        raise ValueError("Expected IoU 0.50 for lesion matching")

    selected: dict[str, dict[str, Any]] = {}
    for budget in fp_budgets:
        feasible = [c for c in evaluated_candidates if c["fp_per_image"] <= budget]
        if not feasible:
            selected[str(budget)] = {
                "threshold": 1.0001,
                "tp": 0,
                "fp": 0,
                "fn": n_gt,
                "precision": None,
                "recall": 0.0,
                "fp_per_image": 0.0,
                "images": n_images,
                "note": "no_threshold_within_budget",
            }
            continue
        best = max(
            feasible,
            key=lambda c: (c["recall"], -c["fp_per_image"], c["threshold"]),
        )
        selected[str(budget)] = {
            **best,
            "images": n_images,
            "budget_fp_per_image": float(budget),
        }
    return selected


def _resolve_model_entry(
    cfg: Mapping[str, Any], kind: str, name: str
) -> dict[str, Any]:
    entries = cfg["models"][kind]
    if name not in entries or name == "default":
        raise ValueError(f"Unknown {kind} model key {name!r}")
    return dict(entries[name])


def _stage_xraydar_partition(
    rows: Sequence[Mapping[str, Any]],
    root: Path,
    *,
    workers: int = 6,
) -> None:
    """Download missing X-Raydar PNGs at the pinned HF revision with SHA-256 checks."""
    root.mkdir(parents=True, exist_ok=True)

    def _fetch_one(row: Mapping[str, Any]) -> None:
        rel = str(row["image_relpath"])
        expected_sha = str(row["image_sha256"])
        expected_bytes = row.get("image_bytes")
        dest = _safe_child_path(root, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file():
            if expected_bytes is not None and dest.stat().st_size != int(
                expected_bytes
            ):
                pass
            else:
                digest = verify_file_sha256(dest, None)
                if digest == expected_sha:
                    return
        url = f"{FILES}/{rel}"
        tmp = dest.with_suffix(".part")
        blob = _fetch(url, 64 * 1024**2)
        if expected_bytes is not None and len(blob) != int(expected_bytes):
            raise ValueError(
                f"Size mismatch for {rel}: got {len(blob)}, expected {expected_bytes}"
            )
        digest = hashlib.sha256(blob).hexdigest()
        if digest != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {rel}: got {digest}, expected {expected_sha}"
            )
        tmp.write_bytes(blob)
        tmp.replace(dest)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_fetch_one, rows))


def _stage_xraydar_annotations(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        digest = verify_file_sha256(dest, None)
        if digest == ANNOTATION_SHA:
            return dest
    blob = _fetch(f"{FILES}/annotations.jsonl", 8 * 1024**2)
    digest = hashlib.sha256(blob).hexdigest()
    if digest != ANNOTATION_SHA:
        raise ValueError(
            f"X-Raydar annotations.jsonl SHA-256 mismatch: got {digest}, expected {ANNOTATION_SHA}"
        )
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(blob)
    tmp.replace(dest)
    return dest


def _load_test_targets_from_annotations(
    test_rows: Sequence[Mapping[str, Any]],
    annotations_path: Path,
) -> dict[str, dict[str, Any]]:
    verify_file_sha256(annotations_path, ANNOTATION_SHA)
    by_rel: dict[str, dict[str, Any]] = {}
    for line in annotations_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exam = json.loads(line)
        rel = str(exam["image_file"])
        if rel != f"images/{exam['xray_id']}.png":
            raise ValueError(f"X-Raydar exam-to-image identity mismatch: {rel!r}")
        if rel in by_rel:
            raise ValueError(f"Duplicate X-Raydar annotation entry: {rel!r}")
        status, boxes, ignored = _localized_ribs(exam)
        by_rel[rel] = {"image_status": status, "boxes": boxes, "ignore_boxes": ignored}
    resolved: dict[str, dict[str, Any]] = {}
    for row in test_rows:
        rel = str(row["image_relpath"])
        if rel not in by_rel:
            raise ValueError(f"Missing annotation entry for test image {rel}")
        if by_rel[rel]["image_status"] == "withheld":
            raise ValueError(f"Test image {rel} resolved as withheld")
        expected_group = row.get("label_group")
        if expected_group is not None and by_rel[rel]["image_status"] != expected_group:
            raise ValueError(
                f"Test image {rel} label_group mismatch: "
                f"annotation={by_rel[rel]['image_status']!r}, manifest={expected_group!r}"
            )
        resolved[rel] = by_rel[rel]
    return resolved


def _run_drr_mode(args: argparse.Namespace, cfg: Mapping[str, Any]) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drr_manifest_path = Path(args.drr_projected_manifest)
    expected_manifest_sha = (
        None
        if args.allow_custom_manifest
        else cfg["datasets"]["drr_projected"]["detector_projected_sha256"]
    )
    manifest_sha = verify_file_sha256(drr_manifest_path, expected_manifest_sha)
    manifest = json.loads(drr_manifest_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = list(manifest["partitions"][args.partition])
    if args.limit is not None:
        rows = rows[: args.limit]
    drr_root = Path(args.drr_root)

    matcher_cfg = MatcherConfig.from_mapping(cfg["association"])
    abstention_cfg = AbstentionConfig.from_mapping(cfg["abstention"])
    match_iou = float(cfg["evaluation"]["match_iou"])

    seg_entry = _resolve_model_entry(cfg, "segmentation", args.seg_model)
    det_entry = _resolve_model_entry(cfg, "detection", args.det_model)
    seg_sha = (
        None
        if args.skip_checkpoint_sha
        else expected_weight_sha256(seg_entry, args.seg_checkpoint)
    )
    det_sha = (
        None
        if args.skip_checkpoint_sha
        else expected_weight_sha256(det_entry, args.det_checkpoint)
    )

    seg_model, seg_cfg, seg_digest = load_segmentation_model(
        args.seg_checkpoint,
        seg_entry["config_path"],
        device=args.device,
        expected_sha256=seg_sha,
    )
    det_model, det_cfg, det_digest = load_detection_model(
        args.det_checkpoint,
        det_entry["config_path"],
        device=args.device,
        expected_sha256=det_sha,
    )
    pipeline = RibMapXPipeline(
        seg_model=seg_model,
        seg_config=seg_cfg,
        det_model=det_model,
        det_config=det_cfg,
        matcher_config=matcher_cfg,
        abstention_config=abstention_cfg,
        device=args.device,
        seg_label=args.seg_model,
        det_label=args.det_model,
    )

    # Collect per-image outputs grouped by (official_split/s1_split)
    raw_cache: list[dict[str, Any]] = []
    det_preds: list[dict[str, torch.Tensor]] = []
    det_targets: list[dict[str, torch.Tensor]] = []

    matrix_records: dict[str, dict[str, list[dict[str, Any]]]] = {
        k: {"all": []}
        for k in (
            "gt_bbox_gt_mask_no_abst",
            "gt_bbox_gt_mask_with_abst",
            "gt_bbox_pred_mask_no_abst",
            "gt_bbox_pred_mask_with_abst",
            "pred_bbox_pred_mask_no_abst",
            "pred_bbox_pred_mask_with_abst",
        )
    }

    overlays_saved = 0
    max_overlays = int(
        args.max_overlays
        if args.max_overlays is not None
        else cfg["evaluation"]["max_overlays_per_subset"]
    )
    op_score = float(
        args.det_score_threshold
        if args.det_score_threshold is not None
        else det_entry["default_operating_score"]
    )

    for row in rows:
        subsplit = f"{row['official_split']}/{row['s1_split']}"
        for bucket in matrix_records.values():
            bucket.setdefault(subsplit, [])

        image_path = _safe_child_path(drr_root, str(row["image_relpath"]))
        mask_path = _safe_child_path(drr_root, str(row["mask_relpath"]))
        image_hw = read_radiograph(
            image_path,
            expected_sha256=(
                None if args.allow_custom_manifest else row.get("image_sha256")
            ),
        )
        gt_masks = _load_drr_masks_npz(
            mask_path,
            expected_sha256=(
                None if args.allow_custom_manifest else row.get("mask_sha256")
            ),
        )
        h, w = image_hw.shape
        gt_boxes_meta = list(row.get("boxes", []))
        gt_boxes_xyxy = [tuple(float(v) for v in b["bbox_xyxy"]) for b in gt_boxes_meta]
        gt_ignore_xyxy = [
            tuple(float(v) for v in b["bbox_xyxy"]) for b in row.get("ignore_boxes", [])
        ]

        pred_probs, seg_meta = pipeline.predict_segmentation(image_hw)
        det_raw, det_meta = pipeline.predict_detection(image_hw, score_threshold=0.0)
        det_preds.append(det_raw)
        det_targets.append(
            {
                "boxes": (
                    torch.tensor(gt_boxes_xyxy, dtype=torch.float32)
                    if gt_boxes_xyxy
                    else torch.empty((0, 4), dtype=torch.float32)
                ),
                "ignore_boxes": (
                    torch.tensor(gt_ignore_xyxy, dtype=torch.float32)
                    if gt_ignore_xyxy
                    else torch.empty((0, 4), dtype=torch.float32)
                ),
                "size_px": (
                    torch.tensor(
                        [_box_size_px(b, det_meta) for b in gt_boxes_xyxy],
                        dtype=torch.float32,
                    )
                    if gt_boxes_xyxy
                    else torch.empty((0,), dtype=torch.float32)
                ),
            }
        )

        # Blind inference-realistic evaluation: NEVER leak GT rib_scope hints
        # into associate_with_context. Reuse centerline caches across all levels.
        gt_scores = [1.0] * len(gt_boxes_xyxy)
        gt_ctx, gt_hw = prepare_rib_context(
            gt_masks, matcher_config=matcher_cfg, image_shape_hw=(h, w)
        )
        pred_ctx, pred_hw = prepare_rib_context(
            pred_probs, matcher_config=matcher_cfg, image_shape_hw=(h, w)
        )
        # Level 1: GT BBox + GT rib masks (algorithm upper bound, blind)
        l1_no = associate_with_context(
            gt_boxes_xyxy,
            gt_scores,
            gt_ctx,
            gt_hw,
            matcher_config=matcher_cfg,
            abstention_config=abstention_cfg,
            scope_hints=None,
            use_abstention=False,
        )
        l1_yes = associate_with_context(
            gt_boxes_xyxy,
            gt_scores,
            gt_ctx,
            gt_hw,
            matcher_config=matcher_cfg,
            abstention_config=abstention_cfg,
            scope_hints=None,
            use_abstention=True,
        )

        # Level 2: GT BBox + Predicted rib masks (segmentation error impact, blind)
        l2_no = associate_with_context(
            gt_boxes_xyxy,
            gt_scores,
            pred_ctx,
            pred_hw,
            matcher_config=matcher_cfg,
            abstention_config=abstention_cfg,
            scope_hints=None,
            use_abstention=False,
        )
        l2_yes = associate_with_context(
            gt_boxes_xyxy,
            gt_scores,
            pred_ctx,
            pred_hw,
            matcher_config=matcher_cfg,
            abstention_config=abstention_cfg,
            scope_hints=None,
            use_abstention=True,
        )

        # Level 3: Predicted BBox (at op_score) + Predicted rib masks (end-to-end)
        keep = det_raw["scores"] >= op_score
        op_boxes = det_raw["boxes"][keep]
        op_scores = det_raw["scores"][keep]
        l3_no = associate_with_context(
            op_boxes,
            op_scores,
            pred_ctx,
            pred_hw,
            matcher_config=matcher_cfg,
            abstention_config=abstention_cfg,
            scope_hints=None,
            use_abstention=False,
        )
        l3_yes = associate_with_context(
            op_boxes,
            op_scores,
            pred_ctx,
            pred_hw,
            matcher_config=matcher_cfg,
            abstention_config=abstention_cfg,
            scope_hints=None,
            use_abstention=True,
        )

        base_rec = {
            "image_id": row["sample_id"],
            "ct_id": row["ct_id"],
            "subsplit": subsplit,
            "gt_boxes": gt_boxes_meta,
            "ignore_boxes": [list(b) for b in gt_ignore_xyxy],
        }
        for key, assocs in (
            ("gt_bbox_gt_mask_no_abst", l1_no),
            ("gt_bbox_gt_mask_with_abst", l1_yes),
            ("gt_bbox_pred_mask_no_abst", l2_no),
            ("gt_bbox_pred_mask_with_abst", l2_yes),
            ("pred_bbox_pred_mask_no_abst", l3_no),
            ("pred_bbox_pred_mask_with_abst", l3_yes),
        ):
            rec = {**base_rec, "associations": [a.to_dict() for a in assocs]}
            matrix_records[key]["all"].append(rec)
            matrix_records[key][subsplit].append(rec)

        raw_cache.append(
            {
                "image_id": row["sample_id"],
                "ct_id": row["ct_id"],
                "subsplit": subsplit,
                "original_shape_hw": [h, w],
                "seg_geometry": seg_meta,
                "det_geometry": det_meta,
                "pred_boxes_all": det_raw["boxes"].tolist(),
                "pred_scores_all": det_raw["scores"].tolist(),
                "gt_bbox_pred_mask_with_abst": [a.to_dict() for a in l2_yes],
                "pred_bbox_pred_mask_with_abst": [a.to_dict() for a in l3_yes],
            }
        )

        if overlays_saved < max_overlays and (gt_boxes_meta or len(op_boxes) > 0):
            save_overlay(
                out_dir / "overlays" / "drr" / f"{row['sample_id']}_e2e.png",
                image_hw,
                rib_masks=pred_probs,
                associations=l3_yes if len(l3_yes) else l2_yes,
                gt_boxes=gt_boxes_meta,
                mask_threshold=matcher_cfg.mask_threshold,
                title=f"DRR {row['sample_id']} [{subsplit}] | {args.seg_model}+{args.det_model}",
            )
            overlays_saved += 1

    # Summarize matrix per subsplit (keeping val/val strictly separated from val/train)
    matrix_summary: dict[str, dict[str, Any]] = {}
    for key, buckets in matrix_records.items():
        mode = "pred_boxes" if key.startswith("pred_bbox") else "gt_boxes"
        matrix_summary[key] = {
            sub: evaluate_association_cohort(recs, mode=mode, match_iou=match_iou)
            for sub, recs in sorted(buckets.items())
            if recs
        }

    det_eval_cfg = dict(det_cfg["evaluation"])
    det_eval_cfg["operating_score"] = op_score
    has_gt = any(len(t["boxes"]) > 0 for t in det_targets)
    drr_det_metrics = (
        evaluate_detections(det_preds, det_targets, det_eval_cfg) if has_gt else None
    )

    report = {
        "experiment": "FRAC-04",
        "mode": "drr",
        "partition": args.partition,
        "provenance": {
            "drr_projected_manifest_sha256": manifest_sha,
            "seg_model": args.seg_model,
            "seg_hf_repo": seg_entry["hf_repo"],
            "seg_hf_revision": seg_entry["hf_revision"],
            "seg_checkpoint_sha256": seg_digest,
            "det_model": args.det_model,
            "det_hf_repo": det_entry["hf_repo"],
            "det_hf_revision": det_entry["hf_revision"],
            "det_checkpoint_sha256": det_digest,
            "det_operating_score": op_score,
            "matcher_config": matcher_cfg.to_dict(),
            "abstention_config": abstention_cfg.to_dict(),
            "note": (
                "DRR geometric evaluation only; NOT clinical or real X-ray rib-ID accuracy. "
                "Subsplit val/val is unseen in both S1 and F1; val/train was seen during S1 training."
            ),
        },
        "drr_detection_metrics": drr_det_metrics,
        "matrix": matrix_summary,
        "overlays_saved": overlays_saved,
    }
    _write_json(out_dir / "drr_association_metrics.json", report)
    _write_json(out_dir / "drr_predictions_cache.json", {"records": raw_cache})
    print(f"DRR FRAC-04 complete -> {out_dir / 'drr_association_metrics.json'}")


def _run_xraydar_val_mode(args: argparse.Namespace, cfg: Mapping[str, Any]) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.xraydar_manifest)
    expected_sha = (
        None
        if args.allow_custom_manifest
        else cfg["datasets"]["xraydar"]["manifest_sha256"]
    )
    manifest_sha = verify_file_sha256(manifest_path, expected_sha)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not args.allow_custom_manifest:
        validate_plan(manifest["plan"], cfg["datasets"]["xraydar"]["plan_sha256"])

    rows: list[dict[str, Any]] = list(manifest["plan"]["partitions"]["val"])
    if args.limit is not None:
        rows = rows[: args.limit]
    real_root = Path(args.real_root)
    if args.stage_xraydar:
        print(f"Staging {len(rows)} X-Raydar val PNGs into {real_root}...")
        _stage_xraydar_partition(rows, real_root, workers=args.workers)

    matcher_cfg = MatcherConfig.from_mapping(cfg["association"])
    abstention_cfg = AbstentionConfig.from_mapping(cfg["abstention"])
    fp_budgets = [float(b) for b in cfg["evaluation"]["operating_fp_budgets"]]

    seg_entry = _resolve_model_entry(cfg, "segmentation", args.seg_model)
    seg_sha = (
        None
        if args.skip_checkpoint_sha
        else expected_weight_sha256(seg_entry, args.seg_checkpoint)
    )
    seg_model, seg_cfg, seg_digest = load_segmentation_model(
        args.seg_checkpoint,
        seg_entry["config_path"],
        device=args.device,
        expected_sha256=seg_sha,
    )

    det_models_spec = _parse_det_specs(args.det_checkpoint_spec)
    all_model_reports: dict[str, Any] = {}
    locked_candidate: dict[str, Any] = {
        "schema_version": 1,
        "selected_on": "xraydar_val_only",
        "xraydar_manifest_sha256": manifest_sha,
        "segmentation": {
            "model": args.seg_model,
            "hf_repo": seg_entry["hf_repo"],
            "hf_revision": seg_entry["hf_revision"],
            "checkpoint_sha256": seg_digest,
        },
        "matcher_config": matcher_cfg.to_dict(),
        "abstention_config": abstention_cfg.to_dict(),
        "detectors": {},
    }

    max_overlays = int(
        args.max_overlays
        if args.max_overlays is not None
        else cfg["evaluation"]["max_overlays_per_subset"]
    )

    # Pass 1: Run each detector alone (one model on GPU at a time; tiny box cache).
    det_cache: dict[str, dict[str, Any]] = {}
    images_meta: list[dict[str, Any]] = []
    for det_name, det_ckpt in det_models_spec:
        det_entry = _resolve_model_entry(cfg, "detection", det_name)
        det_sha = (
            None
            if args.skip_checkpoint_sha
            else expected_weight_sha256(det_entry, det_ckpt)
        )
        det_model, det_cfg, det_digest = load_detection_model(
            det_ckpt,
            det_entry["config_path"],
            device=args.device,
            expected_sha256=det_sha,
        )
        pipeline = RibMapXPipeline(
            seg_model=torch.nn.Identity(),
            seg_config=seg_cfg,
            det_model=det_model,
            det_config=det_cfg,
            matcher_config=matcher_cfg,
            abstention_config=abstention_cfg,
            device=args.device,
            seg_label=args.seg_model,
            det_label=det_name,
        )

        det_preds: list[dict[str, torch.Tensor]] = []
        det_targets: list[dict[str, torch.Tensor]] = []
        raw_records: list[dict[str, Any]] = []
        first_det = len(images_meta) == 0
        for row in rows:
            rel = str(row["image_relpath"])
            img_path = _safe_child_path(real_root, rel)
            image_hw = read_radiograph(
                img_path,
                expected_sha256=(
                    None
                    if (args.allow_custom_manifest or not first_det)
                    else row.get("image_sha256")
                ),
            )
            det_raw, det_meta = pipeline.predict_detection(
                image_hw, score_threshold=0.0
            )
            det_preds.append(det_raw)
            gt_boxes = [tuple(float(v) for v in b["bbox_xyxy"]) for b in row["boxes"]]
            ign_boxes = [
                tuple(float(v) for v in b["bbox_xyxy"]) for b in row["ignore_boxes"]
            ]
            det_targets.append(
                {
                    "boxes": (
                        torch.tensor(gt_boxes, dtype=torch.float32)
                        if gt_boxes
                        else torch.empty((0, 4), dtype=torch.float32)
                    ),
                    "ignore_boxes": (
                        torch.tensor(ign_boxes, dtype=torch.float32)
                        if ign_boxes
                        else torch.empty((0, 4), dtype=torch.float32)
                    ),
                    "size_px": (
                        torch.tensor(
                            [_box_size_px(b, det_meta) for b in gt_boxes],
                            dtype=torch.float32,
                        )
                        if gt_boxes
                        else torch.empty((0,), dtype=torch.float32)
                    ),
                }
            )
            if first_det:
                images_meta.append(
                    {
                        "row": row,
                        "image_id": Path(rel).stem,
                        "path": img_path,
                        "shape_hw": list(image_hw.shape),
                    }
                )
            raw_records.append(
                {
                    "image_id": Path(rel).stem,
                    "image_relpath": rel,
                    "original_shape_hw": list(image_hw.shape),
                    "det_geometry": det_meta,
                    "pred_boxes_all": det_raw["boxes"].tolist(),
                    "pred_scores_all": det_raw["scores"].tolist(),
                }
            )

        det_eval_cfg = dict(det_cfg["evaluation"])
        has_gt = any(len(t["boxes"]) > 0 for t in det_targets)
        eval_at_default = (
            evaluate_detections(det_preds, det_targets, det_eval_cfg)
            if has_gt
            else None
        )
        budget_thresholds = (
            _select_operating_thresholds(
                det_preds, det_targets, det_eval_cfg, fp_budgets
            )
            if has_gt
            else {}
        )
        selected_thr = float(
            budget_thresholds.get("0.5", {}).get(
                "threshold", det_entry["default_operating_score"]
            )
        )
        det_cache[det_name] = {
            "entry": det_entry,
            "digest": det_digest,
            "preds": det_preds,
            "raw_records": raw_records,
            "eval_at_default": eval_at_default,
            "budget_thresholds": budget_thresholds,
            "selected_thr": selected_thr,
            "decisions": {
                "score_0.50": {"thr": 0.50, "off": [], "on": []},
                "val_budget_0.50_fp": {"thr": selected_thr, "off": [], "on": []},
            },
            "overlays_saved": 0,
        }
        del det_model, pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 2: Stream segmentation one radiograph at a time (bounded RAM < 1 GB).
    # Build centerline cache ONCE per image and reuse across all detectors/thresholds.
    n_total = len(images_meta)
    with torch.inference_mode():
        for idx, item in enumerate(images_meta):
            if idx % 25 == 0 or idx + 1 == n_total:
                print(
                    f"[xraydar-val] segmentation+association {idx + 1}/{n_total}",
                    flush=True,
                )
            image_hw = read_radiograph(item["path"])
            h, w = image_hw.shape
            seg_tensor, seg_meta = prepare_seg_image(image_hw, seg_cfg)
            logits = seg_model(seg_tensor.unsqueeze(0).to(args.device))
            probs_512 = torch.sigmoid(logits)[0].detach().cpu().float().numpy()
            native_probs = restore_prob_mask_to_original(probs_512, seg_meta)
            rib_cache, hw = prepare_rib_context(
                native_probs, matcher_config=matcher_cfg, image_shape_hw=(h, w)
            )
            seg_meta_json = {
                "original_shape": [int(v) for v in seg_meta["original_shape"]],
                "resized_shape": [int(v) for v in seg_meta["resized_shape"]],
                "padding": [int(v) for v in seg_meta["padding"]],
            }
            for det_name, state in det_cache.items():
                state["raw_records"][idx]["seg_geometry"] = seg_meta_json
                det_raw = state["preds"][idx]
                for tag, bucket in state["decisions"].items():
                    thr = bucket["thr"]
                    keep = det_raw["scores"] >= thr
                    boxes_k = det_raw["boxes"][keep]
                    scores_k = det_raw["scores"][keep]
                    res_off = associate_with_context(
                        boxes_k,
                        scores_k,
                        rib_cache,
                        hw,
                        matcher_config=matcher_cfg,
                        abstention_config=abstention_cfg,
                        use_abstention=False,
                    )
                    res_on = associate_with_context(
                        boxes_k,
                        scores_k,
                        rib_cache,
                        hw,
                        matcher_config=matcher_cfg,
                        abstention_config=abstention_cfg,
                        use_abstention=True,
                    )
                    bucket["off"].extend(a.to_dict() for a in res_off)
                    bucket["on"].extend(a.to_dict() for a in res_on)
                    if (
                        tag == "val_budget_0.50_fp"
                        and state["overlays_saved"] < max_overlays
                        and (len(res_on) > 0 or len(item["row"]["boxes"]) > 0)
                    ):
                        save_overlay(
                            out_dir
                            / "overlays"
                            / f"xraydar_val_{det_name}"
                            / f"{item['image_id']}.png",
                            image_hw,
                            rib_masks=native_probs,
                            associations=res_on,
                            gt_boxes=item["row"]["boxes"],
                            mask_threshold=matcher_cfg.mask_threshold,
                            title=(
                                f"X-Raydar val {item['image_id']} | "
                                f"{args.seg_model}+{det_name}@{thr:.3f}"
                            ),
                        )
                        state["overlays_saved"] += 1
            del rib_cache, native_probs, probs_512, logits, seg_tensor

    for det_name, state in det_cache.items():
        det_entry = state["entry"]
        slug = det_name.lower().replace("-", "_")
        _write_json(
            out_dir / f"xraydar_val_predictions_{slug}.json",
            {"records": state["raw_records"]},
        )
        assoc_summaries = {
            tag: {
                "score_threshold": bucket["thr"],
                "rib_id_accuracy": None,
                "abstention_off": summarize_abstentions(bucket["off"]),
                "abstention_on": summarize_abstentions(bucket["on"]),
            }
            for tag, bucket in state["decisions"].items()
        }
        all_model_reports[det_name] = {
            "hf_repo": det_entry["hf_repo"],
            "hf_revision": det_entry["hf_revision"],
            "checkpoint_sha256": state["digest"],
            "detection_at_0.50": state["eval_at_default"],
            "val_operating_thresholds": state["budget_thresholds"],
            "association_summary": assoc_summaries,
            "overlays_saved": state["overlays_saved"],
        }
        locked_candidate["detectors"][det_name] = {
            "hf_repo": det_entry["hf_repo"],
            "hf_revision": det_entry["hf_revision"],
            "checkpoint_sha256": state["digest"],
            "operating_score_default": 0.50,
            "operating_score_val_fp_0.5": state["selected_thr"],
        }

    report = {
        "experiment": "FRAC-04",
        "mode": "xraydar-val",
        "images": len(rows),
        "xraydar_manifest_sha256": manifest_sha,
        "segmentation": locked_candidate["segmentation"],
        "matcher_config": matcher_cfg.to_dict(),
        "abstention_config": abstention_cfg.to_dict(),
        "disclaimer": (
            "X-Raydar has no expert rib_id ground truth and no patient IDs; "
            "detection is image-level and real-image rib_id_accuracy is unavailable (null)."
        ),
        "detectors": all_model_reports,
    }
    _write_json(out_dir / "xraydar_val_metrics.json", report)
    locked_sha = _write_json(
        out_dir / "xraydar_val_locked_candidate.json", locked_candidate
    )
    print(
        f"X-Raydar val FRAC-04 complete -> {out_dir / 'xraydar_val_metrics.json'} "
        f"(locked candidate sha256={locked_sha})"
    )


def _run_xraydar_test_mode(args: argparse.Namespace, cfg: Mapping[str, Any]) -> None:
    if not args.unlock_test or not args.locked_config:
        raise ValueError(
            "BLOCKED: xraydar-test is a reserved ONE-SHOT evaluation. "
            "Pass BOTH --unlock-test and --locked-config <path>."
        )
    if args.limit is not None:
        raise ValueError(
            "BLOCKED: --limit is prohibited for official one-shot --mode xraydar-test."
        )
    if args.skip_checkpoint_sha:
        raise ValueError(
            "BLOCKED: --skip-checkpoint-sha is prohibited for official --mode xraydar-test."
        )
    if args.allow_custom_manifest:
        raise ValueError(
            "BLOCKED: --allow-custom-manifest is prohibited for official --mode xraydar-test."
        )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    locked_path = Path(args.locked_config)
    locked_sha = verify_file_sha256(locked_path, None)
    locked = json.loads(locked_path.read_text(encoding="utf-8"))

    manifest_path = Path(args.xraydar_manifest)
    manifest_sha = verify_file_sha256(
        manifest_path, cfg["datasets"]["xraydar"]["manifest_sha256"]
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_plan(manifest["plan"], cfg["datasets"]["xraydar"]["plan_sha256"])

    if locked.get("selected_on") != "xraydar_val_only":
        raise ValueError(
            f"BLOCKED: locked config selected_on={locked.get('selected_on')!r} != 'xraydar_val_only'"
        )
    if locked.get("xraydar_manifest_sha256") != manifest_sha:
        raise ValueError(
            "BLOCKED: locked config xraydar_manifest_sha256 does not match manifest"
        )

    test_rows: list[dict[str, Any]] = list(manifest["plan"]["partitions"]["test"])
    real_root = Path(args.real_root)
    if args.stage_xraydar:
        print(
            f"Staging {len(test_rows)} RESERVED X-Raydar test PNGs into {real_root}...",
            flush=True,
        )
        _stage_xraydar_partition(test_rows, real_root, workers=args.workers)

    annotations_path: Path | None = (
        Path(args.test_annotations) if args.test_annotations else None
    )
    if annotations_path is None and args.stage_test_annotations:
        print("Staging pinned X-Raydar annotations.jsonl into scratch...", flush=True)
        annotations_path = _stage_xraydar_annotations(real_root / "annotations.jsonl")

    test_targets_map = (
        _load_test_targets_from_annotations(test_rows, annotations_path)
        if annotations_path is not None
        else None
    )
    annotations_sha = (
        verify_file_sha256(annotations_path, ANNOTATION_SHA)
        if annotations_path is not None
        else None
    )

    matcher_cfg = MatcherConfig.from_mapping(locked["matcher_config"])
    abstention_cfg = AbstentionConfig.from_mapping(locked["abstention_config"])
    seg_info = locked["segmentation"]
    if args.seg_model != seg_info["model"]:
        raise ValueError(
            f"BLOCKED: --seg-model {args.seg_model!r} != locked segmentation model {seg_info['model']!r}"
        )
    seg_entry = _resolve_model_entry(cfg, "segmentation", seg_info["model"])
    allowed_seg_shas = {
        s
        for s in (
            seg_entry.get("checkpoint_sha256"),
            seg_entry.get("safetensors_sha256"),
        )
        if s
    }
    if seg_info["checkpoint_sha256"] not in allowed_seg_shas:
        raise ValueError(
            "BLOCKED: locked segmentation checkpoint_sha256 differs from frac04.yaml"
        )
    seg_model, seg_cfg, seg_digest = load_segmentation_model(
        args.seg_checkpoint,
        seg_entry["config_path"],
        device=args.device,
        expected_sha256=expected_weight_sha256(seg_entry, args.seg_checkpoint),
    )

    det_models_spec = _parse_det_specs(args.det_checkpoint_spec)
    max_overlays = int(
        args.max_overlays
        if args.max_overlays is not None
        else cfg["evaluation"]["max_overlays_per_subset"]
    )

    # Pass 1: Run each detector exactly once on GPU (tiny boxes/scores cache).
    det_cache: dict[str, dict[str, Any]] = {}
    images_meta: list[dict[str, Any]] = []
    n_total = len(test_rows)
    for det_name, det_ckpt in det_models_spec:
        if det_name not in locked.get("detectors", {}):
            raise ValueError(
                f"BLOCKED: detector {det_name!r} is missing from locked config"
            )
        det_locked = locked["detectors"][det_name]
        det_entry = _resolve_model_entry(cfg, "detection", det_name)
        allowed_det_shas = {
            s
            for s in (
                det_entry.get("checkpoint_sha256"),
                det_entry.get("safetensors_sha256"),
            )
            if s
        }
        if det_locked["checkpoint_sha256"] not in allowed_det_shas:
            raise ValueError(
                f"BLOCKED: locked detector {det_name} checkpoint_sha256 differs from frac04.yaml"
            )
        det_model, det_cfg, det_digest = load_detection_model(
            det_ckpt,
            det_entry["config_path"],
            device=args.device,
            expected_sha256=expected_weight_sha256(det_entry, det_ckpt),
        )
        default_thr = float(det_locked.get("operating_score_default", 0.50))
        locked_thr = float(det_locked["operating_score_val_fp_0.5"])
        pipeline = RibMapXPipeline(
            seg_model=torch.nn.Identity(),
            seg_config=seg_cfg,
            det_model=det_model,
            det_config=det_cfg,
            matcher_config=matcher_cfg,
            abstention_config=abstention_cfg,
            device=args.device,
            seg_label=seg_info["model"],
            det_label=det_name,
        )

        det_preds: list[dict[str, torch.Tensor]] = []
        det_targets: list[dict[str, torch.Tensor]] = []
        raw_records: list[dict[str, Any]] = []
        first_det = len(images_meta) == 0
        for idx, row in enumerate(test_rows):
            if idx % 25 == 0 or idx + 1 == n_total:
                print(
                    f"[xraydar-test] detector={det_name} {idx + 1}/{n_total}",
                    flush=True,
                )
            rel = str(row["image_relpath"])
            img_path = _safe_child_path(real_root, rel)
            image_hw = read_radiograph(
                img_path, expected_sha256=row["image_sha256"] if first_det else None
            )
            det_raw, det_meta = pipeline.predict_detection(
                image_hw, score_threshold=0.0
            )
            det_preds.append(det_raw)
            tgt = test_targets_map[rel] if test_targets_map is not None else None
            if tgt is not None:
                img_h, img_w = image_hw.shape
                gt_boxes = [
                    tuple(float(v) for v in b["bbox_xyxy"]) for b in tgt["boxes"]
                ]
                ign_boxes = [
                    tuple(float(v) for v in b["bbox_xyxy"]) for b in tgt["ignore_boxes"]
                ]
                for x0, y0, x1, y1 in gt_boxes + ign_boxes:
                    if not (0.0 <= x0 < x1 <= img_w and 0.0 <= y0 < y1 <= img_h):
                        raise ValueError(
                            f"Test annotation box {(x0, y0, x1, y1)} outside image "
                            f"{rel} shape {(img_h, img_w)}"
                        )
                det_targets.append(
                    {
                        "boxes": (
                            torch.tensor(gt_boxes, dtype=torch.float32)
                            if gt_boxes
                            else torch.empty((0, 4), dtype=torch.float32)
                        ),
                        "ignore_boxes": (
                            torch.tensor(ign_boxes, dtype=torch.float32)
                            if ign_boxes
                            else torch.empty((0, 4), dtype=torch.float32)
                        ),
                        "size_px": (
                            torch.tensor(
                                [_box_size_px(b, det_meta) for b in gt_boxes],
                                dtype=torch.float32,
                            )
                            if gt_boxes
                            else torch.empty((0,), dtype=torch.float32)
                        ),
                    }
                )
            if first_det:
                images_meta.append(
                    {
                        "image_id": Path(rel).stem,
                        "path": img_path,
                        "shape_hw": list(image_hw.shape),
                        "gt_boxes": tgt["boxes"] if tgt is not None else [],
                    }
                )
            raw_records.append(
                {
                    "image_id": Path(rel).stem,
                    "image_relpath": rel,
                    "original_shape_hw": list(image_hw.shape),
                    "det_geometry": det_meta,
                    "pred_boxes_all": det_raw["boxes"].tolist(),
                    "pred_scores_all": det_raw["scores"].tolist(),
                }
            )

        det_metrics_default = None
        det_metrics_locked = None
        if test_targets_map is not None and any(
            len(t["boxes"]) > 0 for t in det_targets
        ):
            eval_def = dict(det_cfg["evaluation"])
            eval_def["operating_score"] = default_thr
            det_metrics_default = evaluate_detections(det_preds, det_targets, eval_def)
            eval_loc = dict(det_cfg["evaluation"])
            eval_loc["operating_score"] = locked_thr
            det_metrics_locked = evaluate_detections(det_preds, det_targets, eval_loc)

        det_cache[det_name] = {
            "digest": det_digest,
            "default_thr": default_thr,
            "locked_thr": locked_thr,
            "preds": det_preds,
            "raw_records": raw_records,
            "det_metrics_default": det_metrics_default,
            "det_metrics_locked": det_metrics_locked,
            "decisions": {
                "default_0.50": {"thr": default_thr, "off": [], "on": []},
                "locked_val_fp_0.50": {"thr": locked_thr, "off": [], "on": []},
            },
            "overlays_saved": 0,
        }
        del det_model, pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 2: Stream segmentation once per test image, caching rib centerlines once.
    with torch.inference_mode():
        for idx, item in enumerate(images_meta):
            if idx % 25 == 0 or idx + 1 == n_total:
                print(
                    f"[xraydar-test] segmentation+association {idx + 1}/{n_total}",
                    flush=True,
                )
            image_hw = read_radiograph(item["path"])
            h, w = image_hw.shape
            seg_tensor, seg_meta = prepare_seg_image(image_hw, seg_cfg)
            logits = seg_model(seg_tensor.unsqueeze(0).to(args.device))
            probs_512 = torch.sigmoid(logits)[0].detach().cpu().float().numpy()
            native_probs = restore_prob_mask_to_original(probs_512, seg_meta)
            rib_cache, hw = prepare_rib_context(
                native_probs, matcher_config=matcher_cfg, image_shape_hw=(h, w)
            )
            seg_meta_json = {
                "original_shape": [int(v) for v in seg_meta["original_shape"]],
                "resized_shape": [int(v) for v in seg_meta["resized_shape"]],
                "padding": [int(v) for v in seg_meta["padding"]],
            }
            for det_name, state in det_cache.items():
                state["raw_records"][idx]["seg_geometry"] = seg_meta_json
                det_raw = state["preds"][idx]
                for tag, bucket in state["decisions"].items():
                    thr = bucket["thr"]
                    keep = det_raw["scores"] >= thr
                    boxes_k = det_raw["boxes"][keep]
                    scores_k = det_raw["scores"][keep]
                    res_off = associate_with_context(
                        boxes_k,
                        scores_k,
                        rib_cache,
                        hw,
                        matcher_config=matcher_cfg,
                        abstention_config=abstention_cfg,
                        use_abstention=False,
                    )
                    res_on = associate_with_context(
                        boxes_k,
                        scores_k,
                        rib_cache,
                        hw,
                        matcher_config=matcher_cfg,
                        abstention_config=abstention_cfg,
                        use_abstention=True,
                    )
                    bucket["off"].extend(a.to_dict() for a in res_off)
                    bucket["on"].extend(a.to_dict() for a in res_on)
                    if (
                        tag == "locked_val_fp_0.50"
                        and state["overlays_saved"] < max_overlays
                        and (len(res_on) > 0 or len(item["gt_boxes"]) > 0)
                    ):
                        save_overlay(
                            out_dir
                            / "overlays"
                            / f"xraydar_test_{det_name}"
                            / f"{item['image_id']}.png",
                            image_hw,
                            rib_masks=native_probs,
                            associations=res_on,
                            gt_boxes=item["gt_boxes"],
                            mask_threshold=matcher_cfg.mask_threshold,
                            title=(
                                f"X-Raydar TEST {item['image_id']} | "
                                f"{seg_info['model']}+{det_name}@{thr:.3f}"
                            ),
                        )
                        state["overlays_saved"] += 1
            del rib_cache, native_probs, probs_512, logits, seg_tensor

    results: dict[str, Any] = {}
    for det_name, state in det_cache.items():
        slug = det_name.lower().replace("-", "_")
        _write_json(
            out_dir / f"xraydar_test_predictions_{slug}.json",
            {"records": state["raw_records"]},
        )
        results[det_name] = {
            "checkpoint_sha256": state["digest"],
            "default_operating_score": state["default_thr"],
            "locked_operating_score": state["locked_thr"],
            "detection_metrics_at_default_0.50": state["det_metrics_default"],
            "detection_metrics_at_locked_val_threshold": state["det_metrics_locked"],
            "association_summary": {
                tag: {
                    "score_threshold": bucket["thr"],
                    "rib_id_accuracy": None,
                    "abstention_off": summarize_abstentions(bucket["off"]),
                    "abstention_on": summarize_abstentions(bucket["on"]),
                }
                for tag, bucket in state["decisions"].items()
            },
            "overlays_saved": state["overlays_saved"],
        }

    report = {
        "experiment": "FRAC-04",
        "mode": "xraydar-test",
        "one_shot_evaluation": True,
        "images": len(test_rows),
        "xraydar_manifest_sha256": manifest_sha,
        "annotations_sha256": annotations_sha,
        "locked_config_sha256": locked_sha,
        "seg_checkpoint_sha256": seg_digest,
        "disclaimer": (
            "Image-level ONE-SHOT evaluation on reserved X-Raydar test (patient IDs unavailable). "
            "Expert rib_id labels are unavailable on X-Raydar."
        ),
        "detectors": results,
    }
    _write_json(out_dir / "xraydar_test_metrics.json", report)
    print(
        f"X-Raydar ONE-SHOT test complete -> {out_dir / 'xraydar_test_metrics.json'}",
        flush=True,
    )


def _parse_det_specs(specs: Sequence[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in specs:
        if "=" not in raw:
            raise ValueError(
                f"Expected NAME=CHECKPOINT_PATH for --det-checkpoint-spec, got {raw!r}"
            )
        name, path = raw.split("=", 1)
        clean_name = name.strip()
        if clean_name in seen:
            raise ValueError(
                f"Duplicate detector name {clean_name!r} in --det-checkpoint-spec"
            )
        seen.add(clean_name)
        parsed.append((clean_name, path.strip()))
    if not parsed:
        raise ValueError("Provide at least one --det-checkpoint-spec NAME=PATH")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FRAC-04 integrated evaluator")
    parser.add_argument(
        "--config",
        default="configs/association/frac04.yaml",
        help="FRAC-04 YAML config",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("drr", "xraydar-val", "xraydar-test"),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seg-model", default="SEG-S1")
    parser.add_argument("--seg-checkpoint", required=True)
    parser.add_argument("--det-model", default="F0", help="Detector key for --mode drr")
    parser.add_argument(
        "--det-checkpoint", help="Detector checkpoint path for --mode drr"
    )
    parser.add_argument(
        "--det-checkpoint-spec",
        action="append",
        default=[],
        help="Repeatable NAME=PATH for xraydar modes (e.g. F0=... F1-PROJECTED=...)",
    )
    parser.add_argument("--det-score-threshold", type=float, default=None)
    parser.add_argument("--drr-root", default="data/drr_pa_v1")
    parser.add_argument(
        "--drr-projected-manifest",
        default="data/fracture/releases/drr_projected/detector_projected.json",
    )
    parser.add_argument("--partition", default="val", choices=("train", "val"))
    parser.add_argument(
        "--xraydar-manifest", default="data/fracture/releases/xraydar_v1.json"
    )
    parser.add_argument("--real-root", default="data/xraydar_tmp")
    parser.add_argument("--stage-xraydar", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-overlays", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-custom-manifest", action="store_true")
    parser.add_argument("--skip-checkpoint-sha", action="store_true")
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--locked-config", default=None)
    parser.add_argument("--test-annotations", default=None)
    parser.add_argument("--stage-test-annotations", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_frac04_config(args.config)
    if args.mode == "drr":
        if not args.det_checkpoint:
            raise ValueError("--det-checkpoint is required for --mode drr")
        _run_drr_mode(args, cfg)
    elif args.mode == "xraydar-val":
        _run_xraydar_val_mode(args, cfg)
    else:
        _run_xraydar_test_mode(args, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
