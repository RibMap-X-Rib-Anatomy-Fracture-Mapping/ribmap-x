"""Build the complete, self-contained APP-03 scientific validation package.

Assembles all official, evidence-bounded APP-03 artifacts into a single
standardized off-Git directory tree (default: outputs/app03_validation/):
  - ribmapx_app03_validation.xlsx  (9 sheets; full SHAs, model/GT/pred/overlay links)
  - 01_segmentation/               (copied verified holdout JSONs, ablation JSON/MD/CSV)
  - 02_error_buckets/              (dedicated CSVs: correct, incorrect, FN, FP, low-Dice,
                                    documented det/assoc cases, abstention breakdown)
  - 03_overlays/                   (13 verified holdout GT|S0|S1 PNGs + overlay_index.csv)
  - 04_reports_and_metadata/       (reports and APP-04 metadata JSON summaries)
  - README.md, manifest.json, SHA256SUMS.txt

Reads verified local S0/S1 49-image holdout evaluation JSONs and the paired
ablation report, plus official documented metrics from:
  - docs/eval_ablation_handoff.md (S0/S1 training & val summaries, holdout caveats)
  - docs/frac_task2_handoff.md    (FRAC-02 projected label QA & pilot review status)
  - docs/frac_task3_handoff.md    (FRAC-03 training, val, HPC Jobs 477771 & 479260)
  - docs/pipeline_handoff.md      (FRAC-04 blind DRR & one-shot X-Raydar test, Job 482608)
  - docs/app_task1_handoff.md     (APP-01 pinned HF hashes & parity verification)
  - docs/app_task4_handoff.md     (APP-04 system tests, CPU/RTX 5060 benchmarks & PR #23)

Missing or unavailable ground truth (e.g., X-Raydar real rib IDs) is
explicitly marked N/A. No synthetic numbers, fabricated GT, or holdout reruns.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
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
S0_MODEL_ID = "SEG-S0 (SEG-S0-42-001)"
S1_MODEL_ID = "SEG-S1 (SEG-S1-42-001)"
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

# Exact documented abstention breakdowns from docs/pipeline_handoff.md (Jobs 482472 & 482608).
ABSTENTION_ROWS: list[list[Any]] = [
    [
        "X-Raydar Val (149)",
        "DET-F0",
        "0.50 (default)",
        31,
        6,
        25,
        0.1935,
        0.8065,
        15,
        7,
        2,
        1,
        0,
        "docs/pipeline_handoff.md (Job 482472)",
    ],
    [
        "X-Raydar Val (149)",
        "DET-F0",
        "0.40163 (val_fp_0.5)",
        53,
        12,
        41,
        0.2264,
        0.7736,
        22,
        11,
        4,
        3,
        1,
        "docs/pipeline_handoff.md (Job 482472)",
    ],
    [
        "X-Raydar Val (149)",
        "DET-F1-PROJECTED",
        "0.20162 (val_fp_0.5)",
        20,
        7,
        13,
        0.3500,
        0.6500,
        9,
        1,
        2,
        1,
        0,
        "docs/pipeline_handoff.md (Job 482472)",
    ],
    [
        "X-Raydar TEST (188)",
        "DET-F0",
        "0.50 (default)",
        46,
        6,
        40,
        0.1304,
        0.8696,
        21,
        6,
        6,
        7,
        0,
        "docs/pipeline_handoff.md (Job 482608)",
    ],
    [
        "X-Raydar TEST (188)",
        "DET-F0",
        "0.40163 (locked)",
        83,
        13,
        70,
        0.1566,
        0.8434,
        40,
        14,
        8,
        7,
        1,
        "docs/pipeline_handoff.md (Job 482608)",
    ],
    [
        "X-Raydar TEST (188)",
        "DET-F1-PROJECTED",
        "0.20162 (locked)",
        13,
        4,
        9,
        0.3077,
        0.6923,
        8,
        1,
        0,
        0,
        0,
        "docs/pipeline_handoff.md (Job 482608)",
    ],
]

DOCUMENTED_DET_ASSOC_CASES: list[list[Any]] = [
    [
        "604802",
        "xraydar_test_188",
        "DET-F1-PROJECTED + SEG-S1",
        F1_FINETUNE_CKPT_SHA,
        "paired_readers fracture BBox (no expert rib_id GT -> N/A)",
        "score=0.3118, IoU=0.8028 vs GT",
        "TP_DET / UNDETERMINED_ASSOC",
        "ambiguous_overlap (margin=0.0155 < 0.08): R6 (0.7167, ov=52.4%, d=0.83px) vs R3 (0.7012, ov=59.2%, d=25.18px)",
        "docs/pipeline_handoff.md (Job 482608)",
    ],
    [
        "1499491.png",
        "xraydar_visual_qa",
        "SEG-S1",
        S1_CKPT_SHA,
        "Erect PA CXR (visual QA only, no expert rib_id GT -> N/A)",
        "All 20 ribs aligned tightly",
        "QUALITATIVE_GOOD_PA",
        "Strong erect-PA alignment",
        "docs/pipeline_handoff.md",
    ],
    [
        "1015023.png",
        "xraydar_visual_qa",
        "SEG-S1",
        S1_CKPT_SHA,
        "Portable AP CXR w/ opacity (visual QA only, GT -> N/A)",
        "Degraded rib masks",
        "QUALITATIVE_DOMAIN_GAP_AP",
        "Erect-PA-trained SEG-S1 degrades on portable AP with heavy opacity",
        "docs/pipeline_handoff.md",
    ],
    [
        "chest-pa.png",
        "public_cc0_dev_transport",
        "SEG-S0 + DET-F0 @ 0.40163",
        f"{S0_CKPT_SHA} / {F0_CKPT_SHA}",
        "Public CC0 demo film (NO fracture GT -> N/A)",
        "1 det assigned L5 (score=0.5665 CPU / 0.5669 GPU, dBBox<=0.1708px)",
        "UNCONFIRMED_PREDICTION_PARITY_OK",
        "Technical parity check only; NOT clinical validation",
        "docs/app_task1_handoff.md & APP04_BENCHMARK_REPORT.md",
    ],
    [
        "chest-pa.png",
        "public_cc0_dev_transport",
        "SEG-S1 + DET-F1-PROJECTED @ 0.50 & 0.20162",
        f"{S1_SAFETENSORS_SHA} / {F1_SAFETENSORS_SHA}",
        "Public CC0 demo film (NO fracture GT -> N/A)",
        "20/20 active ribs, 0 detections",
        "EMPTY_DET_PARITY_OK",
        "100% HTTP vs RibMapXPipeline parity; mean CPU/GPU Dice=0.999360",
        "docs/app_task1_handoff.md & APP04_BENCHMARK_REPORT.md",
    ],
]


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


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
        "A. Training & Internal Validation Provenance (Locked Seed 42)",
        7,
    )
    row += 1
    tr_headers = [
        "Model / Stage",
        "Run ID / Job",
        "Epochs Run / Best (0-based)",
        "Primary Val Score",
        "GPU Time / Peak VRAM",
        "Git SHA / Protocol",
        "Checkpoint SHA-256 (first 16)",
    ]
    for idx, h in enumerate(tr_headers, start=1):
        ws.cell(row=row, column=idx, value=h)
    _style_header(ws, row, 7)

    tr_rows = [
        [
            "SEG-S0 (VinDr real-only)",
            "SEG-S0-42-001",
            "100 / best 98",
            "Val Macro Dice = 0.4878",
            "5.995 GPU-h / N/A",
            "2964c21 / v1.0",
            S0_CKPT_SHA[:16],
        ],
        [
            "SEG-S1 Stage A (PA DRR pretrain)",
            "SEG-S1-42-001",
            "60 / best 59",
            "Val Macro Dice = 0.7609",
            "1.158 GPU-h / N/A",
            "cf3c83e / v1.1",
            S1_PRETRAIN_CKPT_SHA[:16],
        ],
        [
            "SEG-S1 Stage B (VinDr FT)",
            "SEG-S1-42-001",
            "55 of 100 / best 34",
            "Val Macro Dice = 0.6899",
            "3.591 GPU-h / N/A",
            "cf3c83e / v1.1",
            S1_CKPT_SHA[:16],
        ],
        [
            "DET-F0 (X-Raydar real-only)",
            "XRAYDAR-DET-F0-42-001 / Job 477771",
            "49 / best 28",
            "Val Mean FROC = 0.08075",
            "52.0 min / 4.37 GiB",
            "83d42c5 / FRAC-XRAYDAR-v1",
            F0_CKPT_SHA[:16],
        ],
        [
            "DET-F1 Stage A (DRR projected)",
            "XRAYDAR-DET-F1-PROJECTED / Job 479260",
            "47 / best 34",
            "DRR val (69 imgs / 435 boxes)",
            "71.4 min / 4.87 GiB",
            "98d0ed1 / FRAC-XRAYDAR-v1",
            F1_PRETRAIN_CKPT_SHA[:16],
        ],
        [
            "DET-F1 Stage B (X-Raydar FT)",
            "XRAYDAR-DET-F1-PROJECTED / Job 479260",
            "29 / best 8",
            "Val Mean FROC = 0.06211",
            "30.8 min / 4.38 GiB",
            "98d0ed1 / FRAC-XRAYDAR-v1",
            F1_FINETUNE_CKPT_SHA[:16],
        ],
    ]
    for r in tr_rows:
        row += 1
        _write_table_row(ws, row, r)

    row += 2
    _style_section(
        ws,
        row,
        "B. Segmentation Official Holdout Evaluation (VinDr-RibCXR, 49 Holdout Images, 980/980 Valid GT Ribs, Threshold 0.50)",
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
            "01_segmentation/ablation_report.json",
            "VERIFIED",
        ),
        (
            "Macro IoU",
            s0_m["macro_iou"],
            s1_m["macro_iou"],
            dm["delta_macro_iou"],
            f"95% CI [{boot_iou['ci_low']:+.4f}, {boot_iou['ci_high']:+.4f}], 0/2000 resamples <= 0 (not calibrated p)",
            "01_segmentation/ablation_report.json",
            "VERIFIED",
        ),
        (
            "Macro Precision",
            s0_m["macro_precision"],
            s1_m["macro_precision"],
            dm["delta_macro_precision"],
            "Image-level holdout (N=49)",
            "01_segmentation/ablation_report.json",
            "VERIFIED",
        ),
        (
            "Macro Recall",
            s0_m["macro_recall"],
            s1_m["macro_recall"],
            dm["delta_macro_recall"],
            "Image-level holdout (N=49)",
            "01_segmentation/ablation_report.json",
            "VERIFIED",
        ),
        (
            "HD95 (historical, scale unverified)",
            s0_m["macro_hd95"],
            s1_m["macro_hd95"],
            dm["delta_macro_hd95"],
            "Archived 11:10+07 JSON precedes 03c1abe (13:40+07) unit metadata",
            "01_segmentation/ablation_report.json",
            "SCALE_UNVERIFIED",
        ),
        (
            "ASSD (historical, scale unverified)",
            s0_m["macro_assd"],
            s1_m["macro_assd"],
            dm["delta_macro_assd"],
            "Archived 11:10+07 JSON precedes 03c1abe (13:40+07) unit metadata",
            "01_segmentation/ablation_report.json",
            "SCALE_UNVERIFIED",
        ),
        (
            "Rib ID Recall",
            s0_m["rib_id_recall"],
            s1_m["rib_id_recall"],
            dm["delta_rib_id_recall"],
            "20-channel sigmoid R1-R10, L1-L10",
            "01_segmentation/ablation_report.json",
            "VERIFIED",
        ),
        (
            "Rib Localization Recall",
            s0["rib_localization_recall"],
            s1["rib_localization_recall"],
            s1["rib_localization_recall"] - s0["rib_localization_recall"],
            "Channel-agnostic localization",
            "01_segmentation/s0_ & s1_holdout_evaluation_full.json",
            "VERIFIED",
        ),
        (
            "Wrong Side Count",
            s0["wrong_side_count"],
            s1["wrong_side_count"],
            s1["wrong_side_count"] - s0["wrong_side_count"],
            "0 wrong sides on all 980 ribs",
            "01_segmentation/s0_ & s1_holdout_evaluation_full.json",
            "VERIFIED",
        ),
        (
            "Wrong Index Count",
            s0["wrong_index_count"],
            s1["wrong_index_count"],
            s1["wrong_index_count"] - s0["wrong_index_count"],
            "Higher count reflects 3.5x higher localization",
            "01_segmentation/s0_ & s1_holdout_evaluation_full.json",
            "VERIFIED",
        ),
        (
            "Undefined HD95 Count (FN empty)",
            s0["total_undefined_hd95_count"],
            s1["total_undefined_hd95_count"],
            s1["total_undefined_hd95_count"] - s0["total_undefined_hd95_count"],
            "S1 eliminates empty channel collapse",
            "01_segmentation/s0_ & s1_holdout_evaluation_full.json",
            "VERIFIED",
        ),
        (
            "GPU Training Hours",
            ab["gpu_cost"]["s0_gpu_hours"],
            ab["gpu_cost"]["s1_total_gpu_hours"],
            ab["gpu_cost"]["s1_total_gpu_hours"] - ab["gpu_cost"]["s0_gpu_hours"],
            f"S1 = {ab['gpu_cost']['s1_stage_a_gpu_hours']:.3f} (A) + {ab['gpu_cost']['s1_stage_b_gpu_hours']:.3f} (B)",
            "01_segmentation/ablation_report.json",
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
        "C. Fracture Detection — X-Raydar Validation (149 Images, 23 Boxes) & ONE-SHOT Test (188 Images, 23 Boxes)",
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
    _style_section(ws, row, "D. End-to-End Scope Caveats", 7)
    caveats = [
        "1. Single seed (42) only per Protocol v1.1; multi-seed mean +/- SD is NOT computed.",
        "2. S0 (v1.0, git 2964c21) vs S1 (v1.1, git cf3c83e); F0 (git 83d42c5) vs F1 (git 98d0ed1, same_environment=false).",
        "3. VinDr-RibCXR bootstrap is image-level (49 units); patient IDs unavailable in holdout manifest.",
        "4. X-Raydar has NO patient IDs and NO expert rib_id ground truth (real Association Accuracy = N/A).",
        "5. Blind DRR val/val has only 11 unseen CTs (77 eligible target-20 GT boxes); pooled val/train contains 58 S1-seen CTs.",
        "6. Historical S0/S1 holdout JSONs (2026-12-12T11:10:10+07:00) predate commit 03c1abe (13:40:05+07:00), so HD95/ASSD scale is unverified (holdout NOT rerun). Both JSONs confirm 980/980 valid GT ribs (0 missing labels).",
        "7. Bootstrap count 0/2000 resamples <= 0 does not establish a calibrated two-sided p-value (per eval_ablation_handoff.md updated by PR #23).",
        "8. FRAC-02 projected labels (488 images / 4,415 boxes, threshold_mm=0) are projection_only without independent clinical review (pilot: 0/29 reviewed boxes released).",
        "9. APP-04 runtime checks & RTX 5060 benchmarks verified on synthetic fixtures and single public CC0 chest-pa.png; no hospital PACS or clinical validation.",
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
    wb: Workbook,
    s0: dict[str, Any],
    s1: dict[str, Any],
    ab: dict[str, Any],
    overlay_files: dict[str, str],
) -> None:
    ws = wb.create_sheet("02_Seg_Per_Image")
    headers = [
        "image_id",
        "dataset_split",
        "s0_model_id",
        "s1_model_id",
        "gt_ref",
        "s0_pred_ref",
        "s1_pred_ref",
        "overlay_path",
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
        "s0_mean_hd95_unverified_unit",
        "s1_mean_hd95_unverified_unit",
        "s0_mean_assd_unverified_unit",
        "s1_mean_assd_unverified_unit",
        "s0_undef_hd95_fn",
        "s1_undef_hd95_fn",
        "outcome_group",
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

    num_fmt = {i: "0.0000" for i in range(10, 24)}
    num_fmt[12] = "+0.0000;-0.0000;0.0000"
    num_fmt[15] = "+0.0000;-0.0000;0.0000"

    for row_idx, image_id in enumerate(sorted(s0_map.keys()), start=2):
        i0 = s0_map[image_id]
        i1 = s1_map[image_id]
        delta_d = i1["macro_dice"] - i0["macro_dice"]
        outcome_group = "IMPROVED" if delta_d > 0 else "REGRESSED"
        tags = "; ".join(tag_map.get(image_id, []))
        ov_rel = overlay_files.get(image_id, "N/A")
        fill = None
        if "REGRESSION" in tags or delta_d < 0:
            fill = NEG_FILL
        elif "TOP_IMPROVEMENT" in tags:
            fill = POS_FILL
        elif "WORST_S1" in tags:
            fill = WARN_FILL

        values = [
            image_id,
            "vindr_holdout_49",
            S0_MODEL_ID,
            S1_MODEL_ID,
            f"vindr_holdout:{image_id} (20-ch polygons)",
            f"01_segmentation/s0_holdout_evaluation_full.json#{image_id}",
            f"01_segmentation/s1_holdout_evaluation_full.json#{image_id}",
            ov_rel,
            i0["valid_rib_count"],
            i0["macro_dice"],
            i1["macro_dice"],
            delta_d,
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
            outcome_group,
            tags,
            S0_CKPT_SHA,
            S1_CKPT_SHA,
        ]
        _write_table_row(ws, row_idx, values, num_fmt=num_fmt, fill=fill)

    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    _autofit_columns(ws, max_width=32)


def build_seg_per_rib_sheet(
    wb: Workbook, s0: dict[str, Any], s1: dict[str, Any]
) -> None:
    ws = wb.create_sheet("03_Seg_Per_Rib")
    headers = [
        "image_id",
        "dataset_split",
        "rib_label",
        "s0_model_id",
        "s1_model_id",
        "gt_ref",
        "s0_pred_ref",
        "s1_pred_ref",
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
        "s0_hd95_unverified_unit",
        "s1_hd95_unverified_unit",
        "s0_assd_unverified_unit",
        "s1_assd_unverified_unit",
        "outcome_note",
        "s0_checkpoint_sha256",
        "s1_checkpoint_sha256",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=1, column=idx, value=h)
    _style_header(ws, 1, len(headers))

    s0_map = {img["image_id"]: img for img in s0["images"]}
    s1_map = {img["image_id"]: img for img in s1["images"]}

    num_fmt = {i: "0.0000" for i in range(12, 25)}
    num_fmt[14] = "+0.0000;-0.0000;0.0000"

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
            elif valid_gt and not p0:
                note = "S0_MISS (FN)"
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
                S0_MODEL_ID,
                S1_MODEL_ID,
                f"vindr_holdout:{image_id}:{rib}",
                f"s0_holdout#{image_id}:{rib}",
                f"s1_holdout#{image_id}:{rib}",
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
                S0_CKPT_SHA,
                S1_CKPT_SHA,
            ]
            _write_table_row(ws, row_idx, values, num_fmt=num_fmt)
            row_idx += 1

    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    _autofit_columns(ws, max_width=26)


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
        "s0_miss_count_of_49",
        "s1_miss_count_of_49",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=1, column=idx, value=h)
    _style_header(ws, 1, len(headers))

    miss0 = {rib: 0 for rib in RIB_ORDER}
    miss1 = {rib: 0 for rib in RIB_ORDER}
    for img in s0["images"]:
        for rib in RIB_ORDER:
            r = img["per_rib"].get(rib, {})
            if r.get("is_valid_gt") and not r.get("is_pred_positive"):
                miss0[rib] += 1
    for img in s1["images"]:
        for rib in RIB_ORDER:
            r = img["per_rib"].get(rib, {})
            if r.get("is_valid_gt") and not r.get("is_pred_positive"):
                miss1[rib] += 1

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
                miss0[rib],
                miss1[rib],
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
            "RibFrac DRR Projected (FRAC-02)",
            "Dataset QA (pretrain source)",
            "threshold_mm=0",
            DRR_PROJECTED_SHA,
            488,
            "Train 419 pos / 3980 boxes; Val 69 (60 pos) / 435 boxes",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "PROJECTION_ONLY",
            "Not independently reviewed; pilot had 0/29 reviewed boxes released",
        ],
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
            "Seed 42 image-level split (no patient IDs); 44 discordant excluded",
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
            "Jobs 477771 & 482472; 25/31 dets undetermined (per-image JSON on HPC)",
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
            "Job 482608; 40/46 dets undetermined (per-image JSON on HPC)",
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
            "FRAC-02 Projected Label QA",
            "RibFrac 3D -> 2D PA (488 imgs)",
            "Independent clinical review",
            "0/29 reviewed boxes released (pilot)",
            "PENDING_EXPERT_REVIEW",
            "threshold_mm=0 projection_only; 17/29 unknown type, 6/29 overlapping projections (docs/frac_task2_handoff.md)",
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


def build_error_buckets_sheet(
    wb: Workbook,
    s0: dict[str, Any],
    s1: dict[str, Any],
    buckets: dict[str, int],
) -> None:
    ws = wb.create_sheet("09_Error_Buckets_Abstention")
    ws.views.sheetView[0].showGridLines = True

    row = 1
    _style_section(
        ws,
        row,
        "A. Error & Outcome Bucket Summary (CSV details saved in 02_error_buckets/)",
        6,
    )
    row += 1
    headers = [
        "bucket_name",
        "csv_file",
        "count",
        "model_scope",
        "definition",
        "status",
    ]
    for idx, h in enumerate(headers, start=1):
        ws.cell(row=row, column=idx, value=h)
    _style_header(ws, row, 6)

    summary_rows = [
        [
            "Correct / Improved images",
            "02_error_buckets/seg_correct_improved_images.csv",
            buckets["improved_images"],
            "SEG-S1 vs SEG-S0 (49 holdout)",
            "Holdout images where S1 Macro Dice > S0 Macro Dice",
            "VERIFIED",
        ],
        [
            "Incorrect / Regressed & Worst S1",
            "02_error_buckets/seg_incorrect_regressed_and_worst_images.csv",
            buckets["regressed_or_worst_images"],
            "SEG-S1 vs SEG-S0 (49 holdout)",
            "Images with delta < 0 or in worst-5 S1 Macro Dice",
            "VERIFIED",
        ],
        [
            "False Negatives — SEG-S0 ribs",
            "02_error_buckets/seg_s0_false_negative_ribs.csv",
            buckets["s0_fn_ribs"],
            "SEG-S0 (980 valid ribs)",
            "is_valid_gt=True and is_pred_positive=False (R3=25, R10=48, R7=1)",
            "VERIFIED",
        ],
        [
            "False Negatives — SEG-S1 ribs",
            "02_error_buckets/seg_s1_false_negative_ribs.csv",
            buckets["s1_fn_ribs"],
            "SEG-S1 (980 valid ribs)",
            "is_valid_gt=True and is_pred_positive=False",
            "VERIFIED",
        ],
        [
            "False Positives — SEG ribs",
            "02_error_buckets/seg_false_positive_ribs.csv",
            buckets["seg_fp_ribs"],
            "SEG-S0 & SEG-S1 (980 valid ribs)",
            "is_valid_gt=False and is_pred_positive=True (0 absent GT ribs)",
            "VERIFIED",
        ],
        [
            "Low-Dice ribs (Dice < 0.50)",
            "02_error_buckets/seg_s1_low_dice_ribs.csv",
            buckets["s1_low_dice_ribs"],
            "SEG-S1 (vs 415 for SEG-S0)",
            "Valid GT ribs where SEG-S1 Dice < 0.50",
            "VERIFIED",
        ],
        [
            "Wrong Side / Wrong Index counts",
            "01_Overview_Metrics",
            f"S0: {s0['wrong_side_count']}/{s0['wrong_index_count']} | S1: {s1['wrong_side_count']}/{s1['wrong_index_count']}",
            "SEG-S0 & SEG-S1 (980 valid ribs)",
            "Aggregate counts from evaluation_full.json (wrong_side / wrong_index)",
            "VERIFIED",
        ],
        [
            "Documented Det / Assoc / QA cases",
            "02_error_buckets/det_and_assoc_documented_cases.csv",
            len(DOCUMENTED_DET_ASSOC_CASES),
            "X-Raydar / CC0 / Visual QA",
            "Per-case rows published in handoffs (full per-image X-Raydar JSON on HPC)",
            "DOC_VERIFIED",
        ],
    ]
    for r in summary_rows:
        row += 1
        _write_table_row(ws, row, r)

    row += 2
    _style_section(
        ws,
        row,
        "B. Uncertainty & Abstention Breakdown (undetermined reasons — X-Raydar Val & Test)",
        14,
    )
    row += 1
    ab_headers = [
        "split",
        "model_id",
        "threshold",
        "total_dets",
        "assigned",
        "undetermined",
        "coverage",
        "abstention_rate",
        "ambiguous_overlap",
        "ambiguous_margin",
        "low_assoc_score",
        "no_candidate",
        "insufficient_overlap",
        "source_doc",
    ]
    for idx, h in enumerate(ab_headers, start=1):
        ws.cell(row=row, column=idx, value=h)
    _style_header(ws, row, 14)

    for r in ABSTENTION_ROWS:
        row += 1
        _write_table_row(ws, row, r, num_fmt={7: "0.00%", 8: "0.00%"})

    ws.freeze_panes = "B3"
    _autofit_columns(ws, max_width=46)


def _export_error_buckets(
    out_dir: Path,
    s0: dict[str, Any],
    s1: dict[str, Any],
    ab: dict[str, Any],
    overlay_files: dict[str, str],
) -> dict[str, int]:
    bdir = out_dir / "02_error_buckets"
    bdir.mkdir(parents=True, exist_ok=True)

    s0_map = {im["image_id"]: im for im in s0["images"]}
    s1_map = {im["image_id"]: im for im in s1["images"]}
    worst_s1_ids = {
        x["image_id"] for x in ab["failure_cases"].get("worst_s1_cases", [])
    }

    img_headers = [
        "image_id",
        "dataset_split",
        "s0_model_id",
        "s1_model_id",
        "s0_checkpoint_sha256",
        "s1_checkpoint_sha256",
        "s0_macro_dice",
        "s1_macro_dice",
        "delta_macro_dice",
        "s0_macro_iou",
        "s1_macro_iou",
        "overlay_path",
    ]
    improved_rows: list[list[Any]] = []
    reg_or_worst_rows: list[list[Any]] = []
    for image_id in sorted(s0_map):
        i0, i1 = s0_map[image_id], s1_map[image_id]
        delta = i1["macro_dice"] - i0["macro_dice"]
        rec = [
            image_id,
            "vindr_holdout_49",
            S0_MODEL_ID,
            S1_MODEL_ID,
            S0_CKPT_SHA,
            S1_CKPT_SHA,
            f"{i0['macro_dice']:.6f}",
            f"{i1['macro_dice']:.6f}",
            f"{delta:+.6f}",
            f"{i0['macro_iou']:.6f}",
            f"{i1['macro_iou']:.6f}",
            overlay_files.get(image_id, "N/A"),
        ]
        if delta > 0:
            improved_rows.append(rec)
        if delta < 0 or image_id in worst_s1_ids:
            reg_or_worst_rows.append(rec)

    _write_csv(bdir / "seg_correct_improved_images.csv", img_headers, improved_rows)
    _write_csv(
        bdir / "seg_incorrect_regressed_and_worst_images.csv",
        img_headers,
        reg_or_worst_rows,
    )

    rib_headers = [
        "image_id",
        "dataset_split",
        "rib_label",
        "model_id",
        "checkpoint_sha256",
        "is_valid_gt",
        "is_pred_positive",
        "dice",
        "iou",
        "precision",
        "recall",
        "reason",
    ]
    s0_fn: list[list[Any]] = []
    s1_fn: list[list[Any]] = []
    fp_rows: list[list[Any]] = []
    s1_low: list[list[Any]] = []
    for image_id in sorted(s0_map):
        for rib in RIB_ORDER:
            r0 = s0_map[image_id]["per_rib"][rib]
            r1 = s1_map[image_id]["per_rib"][rib]
            if r0["is_valid_gt"] and not r0["is_pred_positive"]:
                s0_fn.append(
                    [
                        image_id,
                        "vindr_holdout_49",
                        rib,
                        S0_MODEL_ID,
                        S0_CKPT_SHA,
                        True,
                        False,
                        f"{r0['dice']:.6f}",
                        f"{r0['iou']:.6f}",
                        f"{r0['precision']:.6f}",
                        f"{r0['recall']:.6f}",
                        "EMPTY_CHANNEL_FN",
                    ]
                )
            if r1["is_valid_gt"] and not r1["is_pred_positive"]:
                s1_fn.append(
                    [
                        image_id,
                        "vindr_holdout_49",
                        rib,
                        S1_MODEL_ID,
                        S1_CKPT_SHA,
                        True,
                        False,
                        f"{r1['dice']:.6f}",
                        f"{r1['iou']:.6f}",
                        f"{r1['precision']:.6f}",
                        f"{r1['recall']:.6f}",
                        "EMPTY_CHANNEL_FN",
                    ]
                )
            if not r0["is_valid_gt"] and r0["is_pred_positive"]:
                fp_rows.append(
                    [
                        image_id,
                        "vindr_holdout_49",
                        rib,
                        S0_MODEL_ID,
                        S0_CKPT_SHA,
                        False,
                        True,
                        "N/A",
                        "N/A",
                        "N/A",
                        "N/A",
                        "FALSE_POSITIVE_RIB",
                    ]
                )
            if not r1["is_valid_gt"] and r1["is_pred_positive"]:
                fp_rows.append(
                    [
                        image_id,
                        "vindr_holdout_49",
                        rib,
                        S1_MODEL_ID,
                        S1_CKPT_SHA,
                        False,
                        True,
                        "N/A",
                        "N/A",
                        "N/A",
                        "N/A",
                        "FALSE_POSITIVE_RIB",
                    ]
                )
            if r1["is_valid_gt"] and r1["dice"] < 0.5:
                s1_low.append(
                    [
                        image_id,
                        "vindr_holdout_49",
                        rib,
                        S1_MODEL_ID,
                        S1_CKPT_SHA,
                        True,
                        r1["is_pred_positive"],
                        f"{r1['dice']:.6f}",
                        f"{r1['iou']:.6f}",
                        f"{r1['precision']:.6f}",
                        f"{r1['recall']:.6f}",
                        "LOW_DICE_LT_0_50",
                    ]
                )

    _write_csv(bdir / "seg_s0_false_negative_ribs.csv", rib_headers, s0_fn)
    _write_csv(bdir / "seg_s1_false_negative_ribs.csv", rib_headers, s1_fn)
    _write_csv(bdir / "seg_false_positive_ribs.csv", rib_headers, fp_rows)
    _write_csv(bdir / "seg_s1_low_dice_ribs.csv", rib_headers, s1_low)

    _write_csv(
        bdir / "det_and_assoc_documented_cases.csv",
        [
            "case_or_image_id",
            "dataset_split",
            "model_id",
            "checkpoint_sha256",
            "gt_summary",
            "prediction_summary",
            "outcome_bucket",
            "details",
            "source_doc",
        ],
        DOCUMENTED_DET_ASSOC_CASES,
    )
    _write_csv(
        bdir / "abstention_breakdown.csv",
        [
            "split",
            "model_id",
            "threshold",
            "total_dets",
            "assigned",
            "undetermined",
            "coverage",
            "abstention_rate",
            "ambiguous_overlap",
            "ambiguous_margin",
            "low_assoc_score",
            "no_candidate",
            "insufficient_overlap",
            "source_doc",
        ],
        ABSTENTION_ROWS,
    )

    return {
        "improved_images": len(improved_rows),
        "regressed_or_worst_images": len(reg_or_worst_rows),
        "s0_fn_ribs": len(s0_fn),
        "s1_fn_ribs": len(s1_fn),
        "seg_fp_ribs": len(fp_rows),
        "s1_low_dice_ribs": len(s1_low),
    }


def _stage_package_files(
    repo_root: Path,
    out_dir: Path,
    s0: dict[str, Any],
    s1: dict[str, Any],
    ab: dict[str, Any],
) -> dict[str, str]:
    # 01_segmentation/
    seg_dir = out_dir / "01_segmentation"
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_copies = [
        (
            "outputs/evaluation/s0_holdout/evaluation_full.json",
            "s0_holdout_evaluation_full.json",
        ),
        (
            "outputs/evaluation/s1_holdout/evaluation_full.json",
            "s1_holdout_evaluation_full.json",
        ),
        (
            "outputs/evaluation/ablation_holdout/ablation_report.json",
            "ablation_report.json",
        ),
        (
            "outputs/evaluation/ablation_holdout/ablation_summary.md",
            "ablation_summary.md",
        ),
        (
            "outputs/evaluation/ablation_holdout/paired_per_image.csv",
            "paired_per_image.csv",
        ),
    ]
    for src_rel, dst_name in seg_copies:
        src = repo_root / src_rel
        if src.is_file():
            shutil.copy2(src, seg_dir / dst_name)

    # 03_overlays/
    ov_src_dir = repo_root / "outputs/evaluation/ablation_holdout/overlays"
    ov_dst_dir = out_dir / "03_overlays"
    ov_dst_dir.mkdir(parents=True, exist_ok=True)
    s0_map = {im["image_id"]: im for im in s0["images"]}
    s1_map = {im["image_id"]: im for im in s1["images"]}
    tag_map: dict[str, list[str]] = {}
    for tag, key in [
        ("WORST_S1", "worst_s1_cases"),
        ("REGRESSION", "largest_regressions"),
        ("TOP_IMPROVEMENT", "largest_improvements"),
    ]:
        for item in ab["failure_cases"].get(key, []):
            tag_map.setdefault(item["image_id"], []).append(tag)

    overlay_files: dict[str, str] = {}
    index_rows: list[list[Any]] = []
    if ov_src_dir.is_dir():
        for src_png in sorted(ov_src_dir.glob("*.png")):
            dst_png = ov_dst_dir / src_png.name
            shutil.copy2(src_png, dst_png)
            # Filenames follow holdout_XXX_gt_s0_s1.png
            parts = src_png.stem.split("_")
            image_id = "_".join(parts[:2]) if len(parts) >= 2 else src_png.stem
            rel_path = f"03_overlays/{src_png.name}"
            overlay_files[image_id] = rel_path
            i0 = s0_map.get(image_id)
            i1 = s1_map.get(image_id)
            index_rows.append(
                [
                    image_id,
                    "vindr_holdout_49",
                    rel_path,
                    "3-panel: GT | SEG-S0 | SEG-S1 on original CXR",
                    f"{i0['macro_dice']:.6f}" if i0 else "N/A",
                    f"{i1['macro_dice']:.6f}" if i1 else "N/A",
                    f"{(i1['macro_dice'] - i0['macro_dice']):+.6f}"
                    if (i0 and i1)
                    else "N/A",
                    "; ".join(tag_map.get(image_id, [])),
                    dst_png.stat().st_size,
                    sha256_file(dst_png),
                ]
            )
    _write_csv(
        ov_dst_dir / "overlay_index.csv",
        [
            "image_id",
            "dataset_split",
            "overlay_path",
            "panel_layout",
            "s0_macro_dice",
            "s1_macro_dice",
            "delta_macro_dice",
            "failure_tags",
            "bytes",
            "sha256",
        ],
        index_rows,
    )

    # 04_reports_and_metadata/
    rep_dir = out_dir / "04_reports_and_metadata"
    rep_dir.mkdir(parents=True, exist_ok=True)
    for src_rel in [
        "docs/app03_validation_report.md",
        "docs/app_task3_handoff.md",
        "docs/app04_benchmark_summary.json",
        "docs/app04_release_checks.json",
    ]:
        src = repo_root / src_rel
        if src.is_file():
            shutil.copy2(src, rep_dir / src.name)

    return overlay_files


def _write_readme_and_checksums(out_dir: Path) -> tuple[int, list[str]]:
    readme = out_dir / "README.md"
    readme_text = (
        "# RibMap-X — APP-03 Scientific & End-to-End Validation Package\n\n"
        "- **Git baseline:** `19eb16d` (`main`, includes PR #20 `FRAC-04`, PR #21 `APP-02`, PR #22 `APP-01`, PR #23 `APP-04`)\n"
        "- **Generator:** `python scripts/build_app03_validation_workbook.py --output-dir outputs/app03_validation`\n"
        "- **Policy:** Off-Git restricted package. Do NOT publish medical overlays or patient-level artifacts publicly.\n\n"
        "## Directory Structure\n\n"
        "- `ribmapx_app03_validation.xlsx`: 9-sheet unified workbook (Training/Val/Test/Ablation, per-image, per-rib, fracture, blind DRR, app/benchmark, checksums, error buckets & abstention).\n"
        "- `01_segmentation/`: Official VinDr-RibCXR 49-holdout evaluation JSONs, ablation JSON/MD, and paired CSV.\n"
        "- `02_error_buckets/`: Separated CSV buckets (improved, regressed/worst, S0 FN, S1 FN, FP, S1 low-Dice `<0.50`, documented det/assoc cases, abstention breakdown).\n"
        "- `03_overlays/`: 13 side-by-side `GT | SEG-S0 | SEG-S1` holdout overlays + `overlay_index.csv` (with SHA-256).\n"
        "- `04_reports_and_metadata/`: Report, handoff doc, and APP-04 JSON metadata summaries.\n"
        "- `manifest.json` & `SHA256SUMS.txt`: Machine-readable integrity manifest for every file in this directory.\n\n"
        "## Integrity Notes\n\n"
        "- Real X-Raydar fracture-to-rib ground truth is unavailable -> explicitly marked `N/A`.\n"
        "- Historical S0/S1 holdout JSONs (`2026-12-12T11:10:10+07:00`) predate commit `03c1abe` (`13:40:05+07:00`); `HD95`/`ASSD` scale is marked `unverified` (holdout NOT rerun).\n"
        "- Per-image X-Raydar detection JSONs reside on HPC (cohort summaries & documented TP `604802` included from official handoffs).\n"
    )
    readme.write_text(readme_text, encoding="utf-8")

    files = sorted(
        p
        for p in out_dir.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "manifest.json")
    )
    lines = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in files]
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(files), [p.relative_to(out_dir).as_posix() for p in files]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the self-contained APP-03 scientific validation package."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/app03_validation"),
        help="Output directory for the workbook, buckets, overlays, and manifests.",
    )
    args = parser.parse_args()

    repo_root = Path.cwd()
    s0_path = repo_root / "outputs/evaluation/s0_holdout/evaluation_full.json"
    s1_path = repo_root / "outputs/evaluation/s1_holdout/evaluation_full.json"
    ab_path = repo_root / "outputs/evaluation/ablation_holdout/ablation_report.json"

    s0 = json.loads(s0_path.read_text(encoding="utf-8"))
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    ab = json.loads(ab_path.read_text(encoding="utf-8"))

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    overlay_files = _stage_package_files(repo_root, out_dir, s0, s1, ab)
    buckets = _export_error_buckets(out_dir, s0, s1, ab, overlay_files)

    wb = Workbook()
    build_overview_sheet(wb, s0, s1, ab)
    build_seg_per_image_sheet(wb, s0, s1, ab, overlay_files)
    build_seg_per_rib_sheet(wb, s0, s1)
    build_rib_summary_sheet(wb, s0, s1)
    build_fracture_sheet(wb)
    build_drr_association_sheet(wb)
    build_association_app_sheet(wb)
    build_provenance_sheet(wb, repo_root)
    build_error_buckets_sheet(wb, s0, s1, buckets)

    xlsx_path = out_dir / "ribmapx_app03_validation.xlsx"
    wb.save(xlsx_path)

    file_count, rel_files = _write_readme_and_checksums(out_dir)

    manifest = {
        "task": "APP-03",
        "git_baseline": "19eb16d",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "workbook": xlsx_path.name,
        "workbook_sha256": sha256_file(xlsx_path),
        "workbook_bytes": xlsx_path.stat().st_size,
        "sheets": wb.sheetnames,
        "error_bucket_counts": buckets,
        "overlay_count": len(overlay_files),
        "package_file_count": file_count,
        "sha256sums_file": "SHA256SUMS.txt",
        "files": rel_files,
        "inputs": {
            "s0_holdout_sha256": sha256_file(s0_path),
            "s1_holdout_sha256": sha256_file(s1_path),
            "ablation_report_sha256": sha256_file(ab_path),
        },
        "note": (
            "Real X-Raydar rib_id GT is unavailable (marked N/A). Historical S0/S1 holdout "
            "JSONs (2026-12-12T11:10:10+07:00) predate commit 03c1abe (13:40:05+07:00), so "
            "HD95/ASSD scale is unverified; 980/980 valid GT ribs confirmed. Synced with "
            "main @ 19eb16d (PR #23 APP-04)."
        ),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Generated: {xlsx_path} ({xlsx_path.stat().st_size:,} bytes)")
    print(
        f"Packaged:  {file_count} files + manifest.json + SHA256SUMS.txt in {out_dir}"
    )
    print(f"Overlays:  {len(overlay_files)} PNGs")
    print(f"Buckets:   {buckets}")
    print(f"Sheets:    {wb.sheetnames}")


if __name__ == "__main__":
    main()
