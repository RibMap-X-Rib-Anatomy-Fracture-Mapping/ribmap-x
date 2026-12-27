"""Build the unified APP-03 scientific validation Excel workbook and manifest.

Reads verified local S0/S1 49-image holdout evaluation JSONs and the paired
ablation report, plus official documented metrics from:
  - docs/frac_task3_handoff.md   (X-Raydar val, Jobs 477771 & 479260)
  - docs/pipeline_handoff.md     (FRAC-04 blind DRR & one-shot X-Raydar test, Job 482608)
  - docs/app_task1_handoff.md    (APP-01 pinned HF hashes & parity verification)
  - docs/app_task4_handoff.md    (APP-04 system tests, CPU/RTX 5060 benchmarks & PR #23 notes)

Missing or unavailable ground truth (e.g., X-Raydar real rib IDs) is
explicitly marked N/A. No synthetic numbers or fabricated GT are inserted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

RIB_ORDER = [f"R{i}" for i in range(1, 11)] + [f"L{i}" for i in range(1, 11)]

HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
SECTION_FILL = PatternFill("solid", fgColor="E2EFDA")
SECTION_FONT = Font(color="1F2937", bold=True, size=11)
WARN_FILL = PatternFill("solid", fgColor="FFF2CC")
NEG_FILL = PatternFill("solid", fgColor="FCE4D6")
POS_FILL = PatternFill("solid", fgColor="E2EFDA")
THIN_BORDER = Border(
    left=Side(style="thin", color="D1D5DB"),
    right=Side(style="thin", color="D1D5DB"),
    top=Side(style="thin", color="D1D5DB"),
    bottom=Side(style="thin", color="D1D5DB"),
)

# Documented SHA-256 digests from committed handoff docs (main @ 19eb16d).
S0_CKPT_SHA = "5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6"
S1_CKPT_SHA = "14c1bbe553091b0199f046e359e28425a0b84e3d9eedcb88c901bb9f396a6af8"
S1_SAFETENSORS_SHA = "40a204175555ebb1f0cedbf47722c936c63d43b63f83c13c816c910a96ba3660"
S1_PRETRAIN_CKPT_SHA = (
    "a976b812748129a11447beee237846c71b53aa9c1f9c888345a4aac59ca9e3bc"
)
VINDR_SPLIT_SHA = "e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6"
DRR_ARCHIVE_SHA = "15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685"
XRAYDAR_MANIFEST_SHA = (
    "7233fa34abf6ae384c9ef2759fb5874318432f8da87e8101207e3bf3665a0635"
)
XRAYDAR_SPLIT_SHA = "e99dc2522bfbbb1ca5db799eec77578d115d61e22bdd142ad3084b9d90193823"
LOCKED_VAL_CFG_SHA = "8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433"
F0_CKPT_SHA = "6b926e25acc2839742a79c4d65d4c687c5d0b1dad3bff905589d3823e41e60ed"
F0_SAFETENSORS_SHA = "2986375d9424b4d662a2eed8dc66e3c32bdbb6c9b92c7dee1b3627d1d40328ca"
F1_PRETRAIN_CKPT_SHA = (
    "8035d3f08408056792559b683bfe6d4ef822fcec21f5b9ae59db967f8bf721e6"
)
F1_FINETUNE_CKPT_SHA = (
    "a7df69e44f5a380b90ea70d0507e63c225716a073b594ce841bcdcc8cde9af99"
)
F1_SAFETENSORS_SHA = "ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52"
DRR_PROJECTED_SHA = "6ce6d042d36deaca06f69baf565ca5a7a13a60944380b485dd294e5bf31f8eb3"
XRAYDAR_TEST_JSON_SHA = (
    "1d2a9512ee70e89810f3e1a61cd6d6ea409eab1ea340816dd1aa16ad087e119a"
)
CC0_SAMPLE_SHA = "a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1"
APP04_BENCHMARK_SHA = "04308e707b295c38a440c7b970838599d6e2743d278a3c5d63b966ad1b75126f"
APP04_RELEASE_CHECKS_SHA = (
    "f9011e4138ccbc21758e9415f441511b4af3e83d4b48b8cf0273f07b31f864e0"
)


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _style_header(ws: Any, row_idx: int, num_cols: int) -> None:
    for col in range(1, num_cols + 1):
        cell = ws.cell(row=row_idx, column=col)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
        cell.border = THIN_BORDER
    ws.row_dimensions[row_idx].height = 28


def _style_section(ws: Any, row_idx: int, title: str, num_cols: int) -> None:
    ws.cell(row=row_idx, column=1, value=title)
    ws.merge_cells(
        start_row=row_idx, start_column=1, end_row=row_idx, end_column=num_cols
    )
    for col in range(1, num_cols + 1):
        cell = ws.cell(row=row_idx, column=col)
        cell.fill = SECTION_FILL
        cell.font = SECTION_FONT
        cell.alignment = Alignment(horizontal="left", vertical="center")
        cell.border = THIN_BORDER
    ws.row_dimensions[row_idx].height = 22


def _autofit_columns(ws: Any, max_width: int = 44) -> None:
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        best = 10
        for row_idx in range(1, min(ws.max_row, 200) + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is None:
                continue
            text = str(val)
            longest_line = max((len(line) for line in text.splitlines()), default=0)
            best = max(best, longest_line + 2)
        ws.column_dimensions[col_letter].width = min(best, max_width)


def _write_table_row(
    ws: Any,
    row_idx: int,
    values: list[Any],
    num_fmt: dict[int, str] | None = None,
    fill: PatternFill | None = None,
) -> None:
    for col_idx, val in enumerate(values, start=1):
        cell = ws.cell(row=row_idx, column=col_idx, value=val)
        cell.border = THIN_BORDER
        if fill is not None:
            cell.fill = fill
        if num_fmt and col_idx in num_fmt and isinstance(val, (int, float)):
            cell.number_format = num_fmt[col_idx]
        if isinstance(val, str) and (val == "N/A" or val.startswith("PENDING")):
            cell.fill = WARN_FILL


def build_overview_sheet(
    wb: Workbook, s0: dict[str, Any], s1: dict[str, Any], ab: dict[str, Any]
) -> None:
    ws = wb.active
    ws.title = "01_Overview_Metrics"
    ws.views.sheetView[0].showGridLines = True

    ws.cell(
        row=1,
        column=1,
        value="RibMap-X — APP-03 Scientific & End-to-End Validation Workbook",
    )
    ws.cell(row=1, column=1).font = Font(bold=True, size=14, color="1F4E79")
    ws.merge_cells("A1:G1")
    ws.cell(
        row=2,
        column=1,
        value=(
            "Synced with main @ 19eb16d (includes FRAC-04 Job 482608, APP-01 & APP-04 PR #23). "
            "No fabricated metrics or GT; missing GT is marked N/A."
        ),
    )
    ws.cell(row=2, column=1).font = Font(italic=True, size=10, color="4B5563")
    ws.merge_cells("A2:G2")

    row = 4
    _style_section(
        ws,
        row,
        "A. Segmentation Official Holdout Evaluation (VinDr-RibCXR, 49 Holdout Images, Seed 42, Threshold 0.50)",
        7,
    )
    row += 1
    headers = [
        "Metric",
        "SEG-S0 (Baseline)",
        "SEG-S1 (DRR Pretrain)",
        "Delta (S1 - S0)",
        "95% CI / Stat",
        "Evidence Source",
        "Status",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=row, column=idx, value=h)
    _style_header(ws, row, 7)

    s0_m = ab["s0_macro"]
    s1_m = ab["s1_macro"]
    dm = ab["delta_macro"]
    boot_dice = ab["bootstrap"]["macro_dice"]
    boot_iou = ab["bootstrap"]["macro_iou"]

    seg_rows = [
        (
            "Macro Dice",
            s0_m["macro_dice"],
            s1_m["macro_dice"],
            dm["delta_macro_dice"],
            f"95% CI [{boot_dice['ci_low']:+.4f}, {boot_dice['ci_high']:+.4f}], 0/2000 resamples <= 0 (not calibrated p)",
            "ablation_report.json (local verified)",
            "VERIFIED",
        ),
        (
            "Macro IoU",
            s0_m["macro_iou"],
            s1_m["macro_iou"],
            dm["delta_macro_iou"],
            f"95% CI [{boot_iou['ci_low']:+.4f}, {boot_iou['ci_high']:+.4f}], 0/2000 resamples <= 0 (not calibrated p)",
            "ablation_report.json (local verified)",
            "VERIFIED",
        ),
        (
            "Macro Precision",
            s0_m["macro_precision"],
            s1_m["macro_precision"],
            dm["delta_macro_precision"],
            "Image-level holdout (N=49)",
            "ablation_report.json (local verified)",
            "VERIFIED",
        ),
        (
            "Macro Recall",
            s0_m["macro_recall"],
            s1_m["macro_recall"],
            dm["delta_macro_recall"],
            "Image-level holdout (N=49)",
            "ablation_report.json (local verified)",
            "VERIFIED",
        ),
        (
            "HD95 (historical, scale unverified)",
            s0_m["macro_hd95"],
            s1_m["macro_hd95"],
            dm["delta_macro_hd95"],
            "Archived 11:10+07 JSON precedes 03c1abe (13:40+07) unit metadata",
            "ablation_report.json (local verified)",
            "SCALE_UNVERIFIED",
        ),
        (
            "ASSD (historical, scale unverified)",
            s0_m["macro_assd"],
            s1_m["macro_assd"],
            dm["delta_macro_assd"],
            "Archived 11:10+07 JSON precedes 03c1abe (13:40+07) unit metadata",
            "ablation_report.json (local verified)",
            "SCALE_UNVERIFIED",
        ),
        (
            "Rib ID Recall",
            s0_m["rib_id_recall"],
            s1_m["rib_id_recall"],
            dm["delta_rib_id_recall"],
            "20-channel sigmoid R1-R10, L1-L10",
            "ablation_report.json (local verified)",
            "VERIFIED",
        ),
        (
            "Rib Localization Recall",
            s0["rib_localization_recall"],
            s1["rib_localization_recall"],
            s1["rib_localization_recall"] - s0["rib_localization_recall"],
            "Channel-agnostic localization",
            "s0/s1 evaluation_full.json",
            "VERIFIED",
        ),
        (
            "Wrong Side Count",
            s0["wrong_side_count"],
            s1["wrong_side_count"],
            s1["wrong_side_count"] - s0["wrong_side_count"],
            "0 wrong sides on all 980 ribs",
            "s0/s1 evaluation_full.json",
            "VERIFIED",
        ),
        (
            "Wrong Index Count",
            s0["wrong_index_count"],
            s1["wrong_index_count"],
            s1["wrong_index_count"] - s0["wrong_index_count"],
            "Higher count reflects 3.5x higher localization",
            "s0/s1 evaluation_full.json",
            "VERIFIED",
        ),
        (
            "Undefined HD95 Count",
            s0["total_undefined_hd95_count"],
            s1["total_undefined_hd95_count"],
            s1["total_undefined_hd95_count"] - s0["total_undefined_hd95_count"],
            "S1 eliminates empty channel collapse",
            "s0/s1 evaluation_full.json",
            "VERIFIED",
        ),
        (
            "GPU Training Hours",
            ab["gpu_cost"]["s0_gpu_hours"],
            ab["gpu_cost"]["s1_total_gpu_hours"],
            ab["gpu_cost"]["s1_total_gpu_hours"] - ab["gpu_cost"]["s0_gpu_hours"],
            f"S1 = {ab['gpu_cost']['s1_stage_a_gpu_hours']:.3f} (A) + {ab['gpu_cost']['s1_stage_b_gpu_hours']:.3f} (B)",
            "ablation_report.json / run_metadata.json",
            "VERIFIED",
        ),
    ]
    for r in seg_rows:
        row += 1
        _write_table_row(
            ws,
            row,
            list(r),
            num_fmt={2: "0.0000", 3: "0.0000", 4: "+0.0000;-0.0000;0.0000"},
        )

    row += 2
    _style_section(
        ws,
        row,
        "B. Fracture Detection — X-Raydar Validation (149 Images, 23 Boxes) & ONE-SHOT Test (188 Images, 23 Boxes)",
        7,
    )
    row += 1
    det_headers = [
        "Split / Metric",
        "F0 (COCO -> Real)",
        "F1-PROJECTED (DRR -> Real)",
        "Delta (F1 - F0)",
        "Notes",
        "Evidence Source",
        "Status",
    ]
    for idx, h in enumerate(det_headers, start=1):
        ws.cell(row=row, column=idx, value=h)
    _style_header(ws, row, 7)

    det_rows = [
        (
            "Val: Mean FROC",
            0.08075,
            0.06211,
            -0.01864,
            "Locked val criterion (F0 leads on val)",
            "FRAC-03 / FRAC-04 Job 482472",
            "DOC_VERIFIED",
        ),
        (
            "Val: AP50 / mAP@50-95",
            "0.02574 / 0.00393",
            "0.05387 / 0.01613",
            "N/A",
            "F1 +2.81 pp AP50",
            "FRAC-03 / FRAC-04 Job 482472",
            "DOC_VERIFIED",
        ),
        (
            "Val @ 0.50: TP/FP/FN",
            "3 / 28 / 20",
            "0 / 0 / 23",
            "N/A",
            "0.1879 vs 0.0000 FP/img",
            "FRAC-04 Job 482472",
            "DOC_VERIFIED",
        ),
        (
            "Val @ FP<=0.5 locked thr",
            "thr=0.40163: 4/49/19",
            "thr=0.20162: 2/18/21",
            "N/A",
            "Frozen in xraydar_val_locked_v1.json",
            "configs/association/xraydar_val_locked_v1.json",
            "DOC_VERIFIED",
        ),
        (
            "TEST (188): Mean FROC",
            0.0,
            0.04969,
            0.04969,
            "ONE-SHOT test (Job 482608)",
            "docs/pipeline_handoff.md",
            "DOC_VERIFIED",
        ),
        (
            "TEST (188): AP50",
            0.00092,
            0.01477,
            0.01385,
            "Exploratory DRR pretraining signal",
            "docs/pipeline_handoff.md",
            "DOC_VERIFIED",
        ),
        (
            "TEST (188): AP75",
            0.000007,
            0.013887,
            0.013880,
            "23 GT boxes, 168 negatives, 0 ignore",
            "docs/pipeline_handoff.md",
            "DOC_VERIFIED",
        ),
        (
            "TEST (188): mAP@50-95",
            0.00013,
            0.00984,
            0.00971,
            "Image-level (no patient IDs)",
            "docs/pipeline_handoff.md",
            "DOC_VERIFIED",
        ),
        (
            "TEST @ 0.50: TP/FP/FN",
            "0 / 46 / 23",
            "0 / 0 / 23",
            "N/A",
            "F0 0.2447 FP/img; F1 0 preds",
            "docs/pipeline_handoff.md",
            "DOC_VERIFIED",
        ),
        (
            "TEST @ locked val thr: TP/FP/FN",
            "0 / 83 / 23 (0.40163)",
            "1 / 12 / 22 (0.20162)",
            "N/A",
            "F1 TP image=604802 (IoU=0.8028, abstained)",
            "docs/pipeline_handoff.md",
            "DOC_VERIFIED",
        ),
        (
            "Real-CXR Rib-ID Association Acc",
            "N/A",
            "N/A",
            "N/A",
            "No expert rib_id GT in X-Raydar",
            "docs/pipeline_handoff.md",
            "NO_EXPERT_GT",
        ),
    ]
    for r in det_rows:
        row += 1
        _write_table_row(
            ws,
            row,
            list(r),
            num_fmt={2: "0.00000", 3: "0.00000", 4: "+0.00000;-0.00000;0.00000"},
        )

    row += 2
    _style_section(ws, row, "C. End-to-End Scope Caveats", 7)
    caveats = [
        "1. Single seed (42) only per Protocol v1.1; multi-seed mean +/- SD is NOT computed.",
        "2. S0 (v1.0, git 2964c21) vs S1 (v1.1, git cf3c83e); F0 (git 83d42c5) vs F1 (git 98d0ed1, same_environment=false).",
        "3. VinDr-RibCXR bootstrap is image-level (49 units); patient IDs unavailable in holdout manifest.",
        "4. X-Raydar has NO patient IDs and NO expert rib_id ground truth (real Association Accuracy = N/A).",
        "5. Blind DRR val/val has only 11 unseen CTs (77 eligible target-20 GT boxes); pooled val/train contains 58 S1-seen CTs.",
        "6. Historical S0/S1 holdout JSONs (2026-12-12T11:10:10+07:00) predate commit 03c1abe (13:40:05+07:00), so HD95/ASSD scale is unverified (no metadata field; holdout NOT rerun). Both JSONs confirm 980/980 valid GT ribs (0 missing labels).",
        "7. Bootstrap count 0/2000 resamples <= 0 does not establish a calibrated two-sided p-value (per eval_ablation_handoff.md updated by PR #23).",
        "8. APP-04 runtime checks & RTX 5060 benchmarks verified on synthetic fixtures and single public CC0 chest-pa.png; no hospital PACS or clinical validation.",
    ]
    for text in caveats:
        row += 1
        ws.cell(row=row, column=1, value=text)
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
        ws.cell(row=row, column=1).alignment = Alignment(
            wrap_text=True, vertical="center"
        )

    ws.freeze_panes = "A6"
    _autofit_columns(ws)


def build_seg_per_image_sheet(
    wb: Workbook, s0: dict[str, Any], s1: dict[str, Any], ab: dict[str, Any]
) -> None:
    ws = wb.create_sheet("02_Seg_Per_Image")
    headers = [
        "image_id",
        "dataset_split",
        "valid_rib_count",
        "s0_macro_dice",
        "s1_macro_dice",
        "delta_macro_dice",
        "s0_macro_iou",
        "s1_macro_iou",
        "delta_macro_iou",
        "s0_precision",
        "s1_precision",
        "s0_recall",
        "s1_recall",
        "s0_mean_hd95",
        "s1_mean_hd95",
        "s0_mean_assd",
        "s1_mean_assd",
        "s0_undef_hd95",
        "s1_undef_hd95",
        "failure_tags",
        "s0_checkpoint_sha256",
        "s1_checkpoint_sha256",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=1, column=idx, value=h)
    _style_header(ws, 1, len(headers))

    s0_map = {img["image_id"]: img for img in s0["images"]}
    s1_map = {img["image_id"]: img for img in s1["images"]}

    tag_map: dict[str, list[str]] = {}
    for tag, key in [
        ("WORST_S1", "worst_s1_cases"),
        ("REGRESSION", "largest_regressions"),
        ("TOP_IMPROVEMENT", "largest_improvements"),
    ]:
        for item in ab["failure_cases"].get(key, []):
            tag_map.setdefault(item["image_id"], []).append(tag)

    num_fmt = {i: "0.0000" for i in range(4, 18)}
    num_fmt[6] = "+0.0000;-0.0000;0.0000"
    num_fmt[9] = "+0.0000;-0.0000;0.0000"

    for row_idx, image_id in enumerate(sorted(s0_map.keys()), start=2):
        i0 = s0_map[image_id]
        i1 = s1_map[image_id]
        tags = "; ".join(tag_map.get(image_id, []))
        fill = None
        if "REGRESSION" in tags:
            fill = NEG_FILL
        elif "TOP_IMPROVEMENT" in tags:
            fill = POS_FILL
        elif "WORST_S1" in tags:
            fill = WARN_FILL

        values = [
            image_id,
            "vindr_holdout_49",
            i0["valid_rib_count"],
            i0["macro_dice"],
            i1["macro_dice"],
            i1["macro_dice"] - i0["macro_dice"],
            i0["macro_iou"],
            i1["macro_iou"],
            i1["macro_iou"] - i0["macro_iou"],
            i0["macro_precision"],
            i1["macro_precision"],
            i0["macro_recall"],
            i1["macro_recall"],
            i0["mean_hd95"],
            i1["mean_hd95"],
            i0["mean_assd"],
            i1["mean_assd"],
            i0["undefined_hd95_count"],
            i1["undefined_hd95_count"],
            tags,
            S0_CKPT_SHA[:12],
            S1_CKPT_SHA[:12],
        ]
        _write_table_row(ws, row_idx, values, num_fmt=num_fmt, fill=fill)

    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    _autofit_columns(ws, max_width=28)


def build_seg_per_rib_sheet(
    wb: Workbook, s0: dict[str, Any], s1: dict[str, Any]
) -> None:
    ws = wb.create_sheet("03_Seg_Per_Rib")
    headers = [
        "image_id",
        "dataset_split",
        "rib_label",
        "is_valid_gt",
        "s0_pred_positive",
        "s1_pred_positive",
        "s0_dice",
        "s1_dice",
        "delta_dice",
        "s0_iou",
        "s1_iou",
        "s0_precision",
        "s1_precision",
        "s0_recall",
        "s1_recall",
        "s0_hd95",
        "s1_hd95",
        "s0_assd",
        "s1_assd",
        "outcome_note",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=1, column=idx, value=h)
    _style_header(ws, 1, len(headers))

    s0_map = {img["image_id"]: img for img in s0["images"]}
    s1_map = {img["image_id"]: img for img in s1["images"]}

    num_fmt = {i: "0.0000" for i in range(7, 20)}
    num_fmt[9] = "+0.0000;-0.0000;0.0000"

    row_idx = 2
    for image_id in sorted(s0_map.keys()):
        pr0 = s0_map[image_id]["per_rib"]
        pr1 = s1_map[image_id]["per_rib"]
        for rib in RIB_ORDER:
            r0 = pr0.get(rib, {})
            r1 = pr1.get(rib, {})
            d0 = r0.get("dice")
            d1 = r1.get("dice")
            delta = (
                (d1 - d0)
                if isinstance(d0, (int, float)) and isinstance(d1, (int, float))
                else "N/A"
            )
            valid_gt = r0.get("is_valid_gt", False)
            p0 = r0.get("is_pred_positive", False)
            p1 = r1.get("is_pred_positive", False)
            if valid_gt and not p1:
                note = "S1_MISS (FN)"
            elif not valid_gt and p1:
                note = "S1_FP"
            elif valid_gt and isinstance(delta, float) and delta < -0.1:
                note = "REGRESSION (>0.1)"
            elif valid_gt and isinstance(delta, float) and delta > 0.2:
                note = "LARGE_GAIN (>0.2)"
            else:
                note = ""

            values = [
                image_id,
                "vindr_holdout_49",
                rib,
                valid_gt,
                p0,
                p1,
                d0 if d0 is not None else "N/A",
                d1 if d1 is not None else "N/A",
                delta,
                r0.get("iou") if r0.get("iou") is not None else "N/A",
                r1.get("iou") if r1.get("iou") is not None else "N/A",
                r0.get("precision") if r0.get("precision") is not None else "N/A",
                r1.get("precision") if r1.get("precision") is not None else "N/A",
                r0.get("recall") if r0.get("recall") is not None else "N/A",
                r1.get("recall") if r1.get("recall") is not None else "N/A",
                r0.get("hd95") if r0.get("hd95") is not None else "N/A",
                r1.get("hd95") if r1.get("hd95") is not None else "N/A",
                r0.get("assd") if r0.get("assd") is not None else "N/A",
                r1.get("assd") if r1.get("assd") is not None else "N/A",
                note,
            ]
            _write_table_row(ws, row_idx, values, num_fmt=num_fmt)
            row_idx += 1

    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    _autofit_columns(ws, max_width=22)


def build_rib_summary_sheet(
    wb: Workbook, s0: dict[str, Any], s1: dict[str, Any]
) -> None:
    ws = wb.create_sheet("04_Seg_Rib_Summary")
    headers = [
        "rib_label",
        "side",
        "rib_index",
        "s0_macro_dice",
        "s1_macro_dice",
        "delta_dice",
        "s0_macro_iou",
        "s1_macro_iou",
        "delta_iou",
        "s1_miss_count_of_49",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=1, column=idx, value=h)
    _style_header(ws, 1, len(headers))

    miss_counts = {rib: 0 for rib in RIB_ORDER}
    for img in s1["images"]:
        for rib in RIB_ORDER:
            r = img["per_rib"].get(rib, {})
            if r.get("is_valid_gt") and not r.get("is_pred_positive"):
                miss_counts[rib] += 1

    num_fmt = {
        4: "0.0000",
        5: "0.0000",
        6: "+0.0000;-0.0000;0.0000",
        7: "0.0000",
        8: "0.0000",
        9: "+0.0000;-0.0000;0.0000",
    }
    for row_idx, rib in enumerate(RIB_ORDER, start=2):
        d0 = s0["per_rib_macro_dice"][rib]
        d1 = s1["per_rib_macro_dice"][rib]
        i0 = s0["per_rib_macro_iou"][rib]
        i1 = s1["per_rib_macro_iou"][rib]
        fill = POS_FILL if (d1 - d0) >= 0.2 else (NEG_FILL if (d1 - d0) < 0 else None)
        _write_table_row(
            ws,
            row_idx,
            [
                rib,
                "Right" if rib.startswith("R") else "Left",
                int(rib[1:]),
                d0,
                d1,
                d1 - d0,
                i0,
                i1,
                i1 - i0,
                miss_counts[rib],
            ],
            num_fmt=num_fmt,
            fill=fill,
        )

    ws.freeze_panes = "B2"
    _autofit_columns(ws)


def build_fracture_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("05_Fracture_Validation")
    headers = [
        "dataset_split",
        "model_id",
        "operating_threshold",
        "checkpoint_sha256",
        "num_images",
        "pos_boxes_or_ignore",
        "mean_froc",
        "ap50",
        "ap75",
        "map_50_95",
        "tp_fp_fn",
        "fp_per_img",
        "status",
        "notes",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=1, column=idx, value=h)
    _style_header(ws, 1, len(headers))

    rows = [
        [
            "X-Raydar Train",
            "N/A (split)",
            "N/A",
            "N/A",
            598,
            "61 pos / 76 boxes / 10 ignore",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "LOCKED_SPLIT",
            "Seed 42 image-level split (no patient IDs)",
        ],
        [
            "X-Raydar Val",
            "DET-F0",
            "0.50 (default)",
            F0_CKPT_SHA,
            149,
            "15 pos / 23 boxes / 4 ignore",
            0.08075,
            0.02574,
            0.000004,
            0.00393,
            "3 / 28 / 20",
            0.1879,
            "DOC_VERIFIED",
            "Jobs 477771 & 482472; 25/31 dets undetermined",
        ],
        [
            "X-Raydar Val",
            "DET-F0",
            "0.40163 (val_fp_0.5)",
            F0_CKPT_SHA,
            149,
            "15 pos / 23 boxes / 4 ignore",
            0.08075,
            0.02574,
            0.000004,
            0.00393,
            "4 / 49 / 19",
            0.3289,
            "DOC_VERIFIED",
            "Recall=17.39%; 41/53 dets undetermined",
        ],
        [
            "X-Raydar Val",
            "DET-F1-PROJECTED",
            "0.50 (default)",
            F1_FINETUNE_CKPT_SHA,
            149,
            "15 pos / 23 boxes / 4 ignore",
            0.06211,
            0.05387,
            0.0,
            0.01613,
            "0 / 0 / 23",
            0.0,
            "DOC_VERIFIED",
            "Jobs 479260 & 482472; 0 predictions at 0.50",
        ],
        [
            "X-Raydar Val",
            "DET-F1-PROJECTED",
            "0.20162 (val_fp_0.5)",
            F1_FINETUNE_CKPT_SHA,
            149,
            "15 pos / 23 boxes / 4 ignore",
            0.06211,
            0.05387,
            0.0,
            0.01613,
            "2 / 18 / 21",
            0.1208,
            "DOC_VERIFIED",
            "Recall=8.70%; 13/20 dets undetermined",
        ],
        [
            "X-Raydar TEST (one-shot)",
            "DET-F0",
            "0.50 (default)",
            F0_CKPT_SHA,
            188,
            "20 pos / 23 boxes / 0 ignore",
            0.0,
            0.00092,
            0.000007,
            0.00013,
            "0 / 46 / 23",
            0.2447,
            "DOC_VERIFIED",
            "Job 482608; 40/46 dets undetermined",
        ],
        [
            "X-Raydar TEST (one-shot)",
            "DET-F0",
            "0.40163 (locked)",
            F0_CKPT_SHA,
            188,
            "20 pos / 23 boxes / 0 ignore",
            0.0,
            0.00092,
            0.000007,
            0.00013,
            "0 / 83 / 23",
            0.4415,
            "DOC_VERIFIED",
            "Job 482608; 70/83 dets undetermined",
        ],
        [
            "X-Raydar TEST (one-shot)",
            "DET-F1-PROJECTED",
            "0.50 (default)",
            F1_FINETUNE_CKPT_SHA,
            188,
            "20 pos / 23 boxes / 0 ignore",
            0.04969,
            0.01477,
            0.013887,
            0.00984,
            "0 / 0 / 23",
            0.0,
            "DOC_VERIFIED",
            "Job 482608; rec@1.0 FP/img = 13.04%",
        ],
        [
            "X-Raydar TEST (one-shot)",
            "DET-F1-PROJECTED",
            "0.20162 (locked)",
            F1_FINETUNE_CKPT_SHA,
            188,
            "20 pos / 23 boxes / 0 ignore",
            0.04969,
            0.01477,
            0.013887,
            0.00984,
            "1 / 12 / 22",
            0.0638,
            "DOC_VERIFIED",
            "TP image=604802 (IoU=0.8028, score=0.3118, abstained R6 vs R3)",
        ],
    ]
    num_fmt = {7: "0.00000", 8: "0.00000", 9: "0.000000", 10: "0.00000", 12: "0.0000"}
    for idx, r in enumerate(rows, start=2):
        _write_table_row(ws, idx, r, num_fmt=num_fmt)

    ws.freeze_panes = "C2"
    _autofit_columns(ws, max_width=40)


def build_drr_association_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("06_DRR_Association_Blind")
    headers = [
        "mask_source",
        "abstention",
        "split",
        "coverage",
        "selective_rib_id_acc",
        "correct_of_answered",
        "laterality_acc",
        "wrong_side_count",
        "wrong_index_count",
        "blind_non_target_rej",
        "source_doc",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=1, column=idx, value=h)
    _style_header(ws, 1, len(headers))

    rows = [
        [
            "GT Mask (ceiling)",
            "OFF",
            "all (69 CTs)",
            1.0,
            0.9051,
            "353/390",
            1.0,
            0,
            37,
            "0/45 (0.00%)",
            "docs/pipeline_handoff.md",
        ],
        [
            "GT Mask (ceiling)",
            "ON",
            "all (69 CTs)",
            0.7154,
            0.9928,
            "277/279",
            1.0,
            0,
            2,
            "22/45 (48.89%)",
            "docs/pipeline_handoff.md",
        ],
        [
            "GT Mask (ceiling)",
            "ON",
            "val/val (11 unseen)",
            0.6234,
            1.0,
            "48/48",
            1.0,
            0,
            0,
            "3/9 (33.33%)",
            "docs/pipeline_handoff.md",
        ],
        [
            "SEG-S1-PRETRAIN (Stage A)",
            "OFF",
            "all (69 CTs)",
            1.0,
            0.8333,
            "325/390",
            1.0,
            0,
            65,
            "0/45 (0.00%)",
            "docs/pipeline_handoff.md",
        ],
        [
            "SEG-S1-PRETRAIN (Stage A)",
            "ON",
            "all (69 CTs)",
            0.7026,
            0.9124,
            "250/274",
            1.0,
            0,
            24,
            "26/45 (57.78%)",
            "docs/pipeline_handoff.md",
        ],
        [
            "SEG-S1-PRETRAIN (Stage A)",
            "ON",
            "val/val (11 unseen)",
            0.6753,
            0.8077,
            "42/52",
            1.0,
            0,
            10,
            "4/9 (44.44%)",
            "docs/pipeline_handoff.md",
        ],
        [
            "SEG-S1 (55 VinDr ep, best ep 34)",
            "OFF",
            "all (69 CTs)",
            0.9667,
            0.2467,
            "93/377",
            0.9523,
            18,
            266,
            "4/45 (8.89%)",
            "docs/pipeline_handoff.md",
        ],
        [
            "SEG-S1 (55 VinDr ep, best ep 34)",
            "ON",
            "all (69 CTs)",
            0.2538,
            0.3737,
            "37/99",
            0.9899,
            1,
            61,
            "43/45 (95.56%)",
            "docs/pipeline_handoff.md",
        ],
        [
            "SEG-S1 (55 VinDr ep, best ep 34)",
            "ON",
            "val/val (11 unseen)",
            0.1818,
            0.3571,
            "5/14",
            1.0,
            0,
            9,
            "9/9 (100.00%)",
            "docs/pipeline_handoff.md",
        ],
    ]
    num_fmt = {4: "0.00%", 5: "0.00%", 7: "0.00%"}
    for idx, r in enumerate(rows, start=2):
        fill = POS_FILL if r[2] == "val/val (11 unseen)" and r[1] == "ON" else None
        _write_table_row(ws, idx, r, num_fmt=num_fmt, fill=fill)

    ws.freeze_panes = "B2"
    _autofit_columns(ws, max_width=32)


def build_association_app_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("07_Association_And_App")
    headers = [
        "validation_item",
        "dataset",
        "metric_or_check",
        "value",
        "status",
        "blocker_or_note",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=1, column=idx, value=h)
    _style_header(ws, 1, len(headers))

    rows = [
        [
            "Fracture -> Rib ID Association (Real)",
            "X-Raydar (Val & Test)",
            "Association Accuracy",
            "N/A",
            "NO_EXPERT_GT",
            "X-Raydar has no ground-truth rib ID per fracture BBox",
        ],
        [
            "Real-CXR Abstention Rate (Test)",
            "X-Raydar Test (188)",
            "F1@0.20162 undetermined",
            "9/13 (69.2%) undetermined; 4 assigned",
            "DOC_VERIFIED",
            "Single TP image=604802 flagged ambiguous_overlap (R6 0.7167 vs R3 0.7012)",
        ],
        [
            "Real-CXR Abstention Rate (Test)",
            "X-Raydar Test (188)",
            "F0@0.40163 undetermined",
            "70/83 (84.3%) undetermined; 13 assigned",
            "DOC_VERIFIED",
            "ambiguous_overlap=40, ambiguous_margin=14, low_assoc=8, no_cand=7, insuff=1",
        ],
        [
            "Blind DRR Domain-Shift Check",
            "RibFrac DRR val/val (11 CTs)",
            "S1-PRETRAIN vs S1 (ON)",
            "80.77% vs 35.71% (+45.05 pp)",
            "DOC_VERIFIED",
            "55-epoch VinDr FT (best ep 34) shifts SEG-S1 strongly away from CT-DRR domain",
        ],
        [
            "APP-01 Live Parity (CC0 CPU)",
            "chest-pa.png (1956x2412)",
            "Research vs HTTP /api/analyze",
            "100% identical associations",
            "DOC_VERIFIED",
            "SEG-S1+F1: 0 assoc; SEG-S0+F0@0.40163: 1 assigned (L5, score=0.5665)",
        ],
        [
            "APP-01 Test Suite (Offline)",
            "Synthetic + Non-square DICOM/PNG",
            "Unit / Integration / Isolation",
            "439/439 passed",
            "DOC_VERIFIED",
            "Includes HTTP/research parity, mask IoU>=0.95 & zero train/DRR imports",
        ],
        [
            "APP-04 CPU vs RTX 5060 Parity",
            "chest-pa.png (415x512 grid)",
            "20-ch pixel Dice & L5 bbox",
            "S1: 0.999360 | S0: 0.999316 | L5 dBBox<=0.17 px",
            "DOC_VERIFIED",
            "docs/APP04_BENCHMARK_REPORT.md (isolated 2026-12-25; not clinical accuracy)",
        ],
        [
            "APP-04 Isolated Latency (CC0)",
            "CPU (n=2) vs RTX 5060 (n=5)",
            "S1+F1 direct / HTTP median",
            "CPU 13.34s/13.51s | GPU 483ms/765ms (27.6x)",
            "DOC_VERIFIED",
            "Peak GPU VRAM 2154 MiB alloc / 2866 MiB res; S0+F0 GPU assoc=1127 ms",
        ],
        [
            "APP-04 Compact Release Checks",
            "Synthetic 512^2 + CC0",
            "Full suite, Docker & Playwright",
            "473/473 pytest | non-root UID 10001 | 56 pairs",
            "DOC_VERIFIED",
            "docs/APP04_SYSTEM_TEST_REPORT.md & app04_release_checks.json (PR #23; demo removed, batch queue added)",
        ],
    ]
    for idx, r in enumerate(rows, start=2):
        _write_table_row(ws, idx, r)

    ws.freeze_panes = "B2"
    _autofit_columns(ws, max_width=56)


def build_provenance_sheet(wb: Workbook, repo_root: Path) -> None:
    ws = wb.create_sheet("08_Checksums_Provenance")
    headers = [
        "artifact_name",
        "location",
        "expected_sha256",
        "actual_local_sha256",
        "match_status",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=1, column=idx, value=h)
    _style_header(ws, 1, len(headers))

    checks = [
        (
            "SEG-S0 Holdout Eval JSON",
            "outputs/evaluation/s0_holdout/evaluation_full.json",
            "a99bd54c7bb842f9dfe0d1b36c2bdff3e07df782cd1310d8f6a9eef8e820f9ca",
        ),
        (
            "SEG-S1 Holdout Eval JSON",
            "outputs/evaluation/s1_holdout/evaluation_full.json",
            "fcbe5b627c01fd676c5931c34eb28ccf07fffdc900a79a1f24f32f7c2810bd72",
        ),
        (
            "Ablation Report JSON",
            "outputs/evaluation/ablation_holdout/ablation_report.json",
            "be313d74a671c3caf179e7ad53d0c1724b0687bac61663318eab41fb2c9ddab5",
        ),
        (
            "Paired Per-Image CSV",
            "outputs/evaluation/ablation_holdout/paired_per_image.csv",
            "942d5123566bbcb0c5f408d5b57abee98fba386a84a30ff9a7467ee3cdffdd31",
        ),
        (
            "FRAC-04 Locked Val Config",
            "configs/association/xraydar_val_locked_v1.json",
            LOCKED_VAL_CFG_SHA,
        ),
        ("SEG-S0 best.pt", "models/checkpoints/SEG-S0-42-001/best.pt", S0_CKPT_SHA),
        ("SEG-S1 Stage B best.pt", "HPC / off-Git", S1_CKPT_SHA),
        (
            "SEG-S1 HF model.safetensors",
            "HF ribmap-x-team/rib-seg-drr-ft @ 28a3dd4c",
            S1_SAFETENSORS_SHA,
        ),
        ("SEG-S1 Stage A pretrain_best.pt", "HPC / off-Git", S1_PRETRAIN_CKPT_SHA),
        (
            "VinDr-RibCXR Frozen Split Manifest",
            "Off-Git split manifest (ref: docs/HANDOFF_INDEX.md)",
            VINDR_SPLIT_SHA,
        ),
        ("DRR PA Archive (drr_pa_v1.tar.gz)", "Google Drive / HPC", DRR_ARCHIVE_SHA),
        (
            "X-Raydar Manifest (xraydar_v1.json)",
            "HPC data/fracture/releases/",
            XRAYDAR_MANIFEST_SHA,
        ),
        (
            "X-Raydar Split Members Hash",
            "Off-Git manifest payload (ref: docs/frac_task3_handoff.md)",
            XRAYDAR_SPLIT_SHA,
        ),
        ("FRAC-03 F0 best.pt", "HPC", F0_CKPT_SHA),
        (
            "FRAC-03 F0 HF model.safetensors",
            "HF ribmap-x-team/rib-frac-det-f0 @ 46e75daf",
            F0_SAFETENSORS_SHA,
        ),
        ("FRAC-03 F1 Pretrain best.pt", "HPC", F1_PRETRAIN_CKPT_SHA),
        ("FRAC-03 F1 Fine-tune best.pt", "HPC", F1_FINETUNE_CKPT_SHA),
        (
            "FRAC-03 F1 HF model.safetensors",
            "HF ribmap-x-team/rib-frac-det-f1-projected @ 7e85030a",
            F1_SAFETENSORS_SHA,
        ),
        ("FRAC-02 detector_projected.json", "HPC", DRR_PROJECTED_SHA),
        ("FRAC-04 Job 482608 test metrics", "HPC / .local/hpc/", XRAYDAR_TEST_JSON_SHA),
        ("CC0 Sample CXR", "data/viewer/chest-pa.png", CC0_SAMPLE_SHA),
        (
            "APP-04 Benchmark Summary JSON",
            "docs/app04_benchmark_summary.json",
            APP04_BENCHMARK_SHA,
        ),
        (
            "APP-04 Release Checks JSON",
            "docs/app04_release_checks.json",
            APP04_RELEASE_CHECKS_SHA,
        ),
    ]

    for row_idx, (name, loc, expected) in enumerate(checks, start=2):
        path = repo_root / loc
        if path.is_file():
            actual = sha256_file(path)
            status = "MATCH" if actual == expected else "MISMATCH"
            fill = POS_FILL if status == "MATCH" else NEG_FILL
        else:
            actual = "OFF_MACHINE (verified in handoff doc)"
            status = "OFF_MACHINE"
            fill = WARN_FILL
        _write_table_row(ws, row_idx, [name, loc, expected, actual, status], fill=fill)

    ws.freeze_panes = "B2"
    _autofit_columns(ws, max_width=68)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate APP-03 scientific validation Excel workbook."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/app03_validation"),
        help="Output directory for the workbook and manifest.",
    )
    args = parser.parse_args()

    repo_root = Path.cwd()
    s0_path = repo_root / "outputs/evaluation/s0_holdout/evaluation_full.json"
    s1_path = repo_root / "outputs/evaluation/s1_holdout/evaluation_full.json"
    ab_path = repo_root / "outputs/evaluation/ablation_holdout/ablation_report.json"

    s0 = json.loads(s0_path.read_text(encoding="utf-8"))
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    ab = json.loads(ab_path.read_text(encoding="utf-8"))

    wb = Workbook()
    build_overview_sheet(wb, s0, s1, ab)
    build_seg_per_image_sheet(wb, s0, s1, ab)
    build_seg_per_rib_sheet(wb, s0, s1)
    build_rib_summary_sheet(wb, s0, s1)
    build_fracture_sheet(wb)
    build_drr_association_sheet(wb)
    build_association_app_sheet(wb)
    build_provenance_sheet(wb, repo_root)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = out_dir / "ribmapx_app03_validation.xlsx"
    wb.save(xlsx_path)

    manifest = {
        "task": "APP-03",
        "git_baseline": "19eb16d",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "workbook": xlsx_path.name,
        "workbook_sha256": sha256_file(xlsx_path),
        "workbook_bytes": xlsx_path.stat().st_size,
        "sheets": wb.sheetnames,
        "inputs": {
            "s0_holdout_sha256": sha256_file(s0_path),
            "s1_holdout_sha256": sha256_file(s1_path),
            "ablation_report_sha256": sha256_file(ab_path),
        },
        "note": "Real X-Raydar rib_id GT is unavailable (marked N/A). Historical S0/S1 holdout JSONs (2026-12-12T11:10:10+07:00) predate commit 03c1abe (13:40:05+07:00), so HD95/ASSD scale is unverified; 980/980 valid GT ribs confirmed. Synced with main @ 19eb16d (PR #23 APP-04).",
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Generated: {xlsx_path} ({xlsx_path.stat().st_size:,} bytes)")
    print(f"Manifest:  {manifest_path}")
    print(f"Sheets:    {wb.sheetnames}")


if __name__ == "__main__":
    main()
