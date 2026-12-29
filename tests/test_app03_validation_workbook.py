"""Offline unit and integration tests for scripts/build_app03_validation_workbook.py."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from openpyxl import load_workbook

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts/build_app03_validation_workbook.py"
)


def _load_builder() -> Any:
    spec = importlib.util.spec_from_file_location("app03_builder", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_rib(
    rib: str,
    *,
    is_valid_gt: bool = True,
    is_pred_positive: bool = True,
    dice: float | None = 0.7,
) -> dict[str, Any]:
    return {
        "rib_label": rib,
        "is_valid_gt": is_valid_gt,
        "is_pred_positive": is_pred_positive,
        "dice": dice,
        "iou": (dice * 0.8) if dice is not None else None,
        "precision": dice,
        "recall": dice,
        "hd95": 10.0 if (is_valid_gt and is_pred_positive) else None,
        "assd": 3.0 if (is_valid_gt and is_pred_positive) else None,
    }


def _make_fixture_tree(
    tmp_path: Path,
    *,
    num_resamples: int = 500,
    p_value: float = 0.04,
    include_gpu_cost: bool = True,
    overlay_name: str = "vindr_case_001_gt_s0_s1.png",
) -> tuple[Path, Path, Path]:
    builder = _load_builder()
    repo_root = tmp_path / "repo"
    eval_dir = tmp_path / "eval"
    out_dir = tmp_path / "out_bundle"

    # Required Git-tracked files inside fake repo root
    for rel in builder.REQUIRED_REPORT_FILES:
        p = repo_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel}\n", encoding="utf-8")
    cfg = repo_root / "configs/association/xraydar_val_locked_v1.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("{}\n", encoding="utf-8")

    # 3 synthetic images: improved (+0.10), regressed (-0.05), tied (0.00)
    ids = ["vindr_case_001", "vindr_case_002", "vindr_case_003"]
    s0_scores = [0.40, 0.60, 0.50]
    s1_scores = [0.50, 0.55, 0.50]

    def _build_eval(scores: list[float], *, is_s1: bool) -> dict[str, Any]:
        images = []
        for idx, (img_id, sc) in enumerate(zip(ids, scores, strict=True)):
            per_rib = {}
            for r_idx, rib in enumerate(builder.RIB_ORDER):
                # Make R1 absent GT on image 0 to test S0_FP branch and absent count
                if idx == 0 and r_idx == 0:
                    per_rib[rib] = _make_rib(
                        rib,
                        is_valid_gt=False,
                        is_pred_positive=(not is_s1),
                        dice=None,
                    )
                # Make R2 FN on S0 image 1
                elif idx == 1 and r_idx == 1 and not is_s1:
                    per_rib[rib] = _make_rib(
                        rib, is_valid_gt=True, is_pred_positive=False, dice=0.0
                    )
                else:
                    per_rib[rib] = _make_rib(
                        rib, is_valid_gt=True, is_pred_positive=True, dice=sc
                    )
            valid_count = sum(1 for v in per_rib.values() if v["is_valid_gt"])
            images.append(
                {
                    "image_id": img_id,
                    "valid_rib_count": valid_count,
                    "macro_dice": sc,
                    "macro_iou": sc * 0.8,
                    "macro_precision": sc,
                    "macro_recall": sc,
                    "mean_hd95": None if idx == 2 else 12.0,
                    "mean_assd": None if idx == 2 else 4.0,
                    "undefined_hd95_count": 1 if (idx == 1 and not is_s1) else 0,
                    "false_positive_ribs_count": 1 if (idx == 0 and not is_s1) else 0,
                    "per_rib": per_rib,
                }
            )
        return {
            "num_images": len(images),
            "total_valid_ribs": sum(im["valid_rib_count"] for im in images),
            "dataset_macro_dice": sum(scores) / len(scores),
            "dataset_macro_iou": sum(s * 0.8 for s in scores) / len(scores),
            "dataset_macro_precision": sum(scores) / len(scores),
            "dataset_macro_recall": sum(scores) / len(scores),
            "dataset_mean_hd95": 12.0,
            "dataset_mean_assd": 4.0,
            "total_undefined_hd95_count": 1 if not is_s1 else 0,
            "per_rib_macro_dice": {r: 0.5 for r in builder.RIB_ORDER},
            "per_rib_macro_iou": {r: 0.4 for r in builder.RIB_ORDER},
            "rib_identification_recall": 0.5,
            "rib_localization_recall": 0.6,
            "wrong_side_count": 0,
            "wrong_index_count": 1 if is_s1 else 0,
            "images": images,
        }

    s0 = _build_eval(s0_scores, is_s1=False)
    s1 = _build_eval(s1_scores, is_s1=True)

    ab = {
        "protocol_version": "1.1",
        "seed": 42,
        "threshold": 0.50,
        "num_images": 3,
        "s0_macro": {
            "macro_dice": 0.50,
            "macro_iou": 0.40,
            "macro_precision": 0.50,
            "macro_recall": 0.50,
            "macro_hd95": 12.0,
            "macro_assd": 4.0,
            "rib_id_recall": 0.50,
        },
        "s1_macro": {
            "macro_dice": 0.5167,
            "macro_iou": 0.4133,
            "macro_precision": 0.5167,
            "macro_recall": 0.5167,
            "macro_hd95": 10.0,
            "macro_assd": 3.0,
            "rib_id_recall": 0.55,
        },
        "delta_macro": {
            "delta_macro_dice": 0.0167,
            "delta_macro_iou": 0.0133,
            "delta_macro_precision": 0.0167,
            "delta_macro_recall": 0.0167,
            "delta_macro_hd95": -2.0,
            "delta_macro_assd": -1.0,
            "delta_rib_id_recall": 0.05,
        },
        "bootstrap": {
            "macro_dice": {
                "observed_delta": 0.0167,
                "ci_low": -0.01,
                "ci_high": 0.05,
                "num_resamples": num_resamples,
                "p_value_two_sided": p_value,
            },
            "macro_iou": {
                "observed_delta": 0.0133,
                "ci_low": -0.01,
                "ci_high": 0.04,
                "num_resamples": num_resamples,
                "p_value_two_sided": p_value,
            },
        },
        "gpu_cost": (
            {
                "s0_gpu_hours": 1.0,
                "s1_stage_a_gpu_hours": 0.2,
                "s1_stage_b_gpu_hours": 0.5,
                "s1_total_gpu_hours": 0.7,
            }
            if include_gpu_cost
            else {}
        ),
        "failure_cases": {
            "worst_s1_cases": [
                {"image_id": "vindr_case_001", "delta_macro_dice": 0.10}
            ],
            # Deliberately include a positive delta inside largest_regressions!
            "largest_regressions": [
                {"image_id": "vindr_case_002", "delta_macro_dice": -0.05},
                {"image_id": "vindr_case_001", "delta_macro_dice": 0.10},
            ],
            "largest_improvements": [
                {"image_id": "vindr_case_001", "delta_macro_dice": 0.10}
            ],
        },
    }

    (eval_dir / "s0_holdout").mkdir(parents=True)
    (eval_dir / "s1_holdout").mkdir(parents=True)
    (eval_dir / "ablation_holdout/overlays").mkdir(parents=True)
    (eval_dir / "s0_holdout/evaluation_full.json").write_text(
        json.dumps(s0), encoding="utf-8"
    )
    (eval_dir / "s1_holdout/evaluation_full.json").write_text(
        json.dumps(s1), encoding="utf-8"
    )
    (eval_dir / "ablation_holdout/ablation_report.json").write_text(
        json.dumps(ab), encoding="utf-8"
    )
    (eval_dir / "ablation_holdout/ablation_summary.md").write_text(
        "# summary\n", encoding="utf-8"
    )
    (eval_dir / "ablation_holdout/paired_per_image.csv").write_text(
        "image_id\nvindr_case_001\n", encoding="utf-8"
    )
    (eval_dir / "ablation_holdout/overlays" / overlay_name).write_bytes(b"png")
    return repo_root, eval_dir, out_dir


def test_build_package_fixes_regression_tags_buckets_and_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder()
    repo_root, eval_dir, out_dir = _make_fixture_tree(tmp_path, include_gpu_cost=False)

    # Verify running from a completely different working directory succeeds.
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    manifest = builder.build_package(
        repo_root=repo_root,
        eval_dir=eval_dir,
        out_dir=out_dir,
        allow_unverified_inputs=True,
        allow_mismatch=True,
        git_baseline="testsha",
    )
    assert len(manifest["sheets"]) == 9
    assert manifest["overlay_count"] == 1
    assert manifest["error_bucket_counts"]["improved_images"] == 1
    assert manifest["error_bucket_counts"]["regressed_images"] == 1
    assert manifest["error_bucket_counts"]["unchanged_images"] == 1
    assert manifest["error_bucket_counts"]["worst_s1_images"] == 1
    assert manifest["error_bucket_counts"]["s0_fn_ribs"] == 1

    wb = load_workbook(out_dir / "ribmapx_app03_validation.xlsx")
    ws1 = wb["01_Overview_Metrics"]
    # Dynamic bootstrap text (500 resamples, p=0.04) — never hardcoded 0/2000.
    stats_col = [ws1.cell(r, 5).value for r in range(1, ws1.max_row + 1)]
    assert any("500 resamples" in str(v) and "0.0400" in str(v) for v in stats_col)
    # Integer count format & AP75 6-decimal format & em-dash tuple delta
    for r in range(1, ws1.max_row + 1):
        label = ws1.cell(r, 1).value
        if label == "Wrong Index Count":
            assert ws1.cell(r, 2).number_format == "0"
            assert ws1.cell(r, 4).number_format == "+#,##0;-#,##0;0"
        if label in ("Val: AP75", "TEST (188): AP75"):
            assert ws1.cell(r, 2).number_format == "0.000000"
        if label == "TEST @ 0.50: TP/FP/FN":
            assert ws1.cell(r, 4).value == "—"

    ws2 = wb["02_Seg_Per_Image"]
    rows_by_id = {
        ws2.cell(r, 1).value: {
            ws2.cell(1, c).value: ws2.cell(r, c).value
            for c in range(1, ws2.max_column + 1)
        }
        for r in range(2, ws2.max_row + 1)
    }
    # Positive delta inside largest_regressions gets LOWEST_GAIN, NOT REGRESSION.
    c1 = rows_by_id["vindr_case_001"]
    assert c1["outcome_group"] == "IMPROVED"
    assert "REGRESSION" not in c1["failure_tags"]
    assert "LOWEST_GAIN" in c1["failure_tags"]
    assert c1["overlay_path"] == "03_overlays/vindr_case_001_gt_s0_s1.png"
    assert rows_by_id["vindr_case_002"]["outcome_group"] == "REGRESSED"
    assert "REGRESSION" in rows_by_id["vindr_case_002"]["failure_tags"]
    # Tie case is UNCHANGED and None HD95 becomes "N/A"
    assert rows_by_id["vindr_case_003"]["outcome_group"] == "UNCHANGED"
    assert rows_by_id["vindr_case_003"]["s0_mean_hd95_unverified_unit"] == "N/A"

    # S0_FP branch recorded on 03_Seg_Per_Rib
    ws3 = wb["03_Seg_Per_Rib"]
    notes = {
        (ws3.cell(r, 1).value, ws3.cell(r, 3).value): ws3.cell(r, 25).value
        for r in range(2, ws3.max_row + 1)
    }
    assert "S0_FP" in notes[("vindr_case_001", "R1")]
    assert "S0_MISS (FN)" in notes[("vindr_case_002", "R2")]

    # Disjoint image CSV buckets exist with no "Correct" misnomer
    assert not (out_dir / "02_error_buckets/seg_correct_improved_images.csv").exists()
    with (out_dir / "02_error_buckets/seg_improved_vs_s0_images.csv").open(
        encoding="utf-8"
    ) as fh:
        assert len(list(csv.DictReader(fh))) == 1

    # Provenance of DOCUMENTED_DET_ASSOC_CASES matches HF F0 safetensors & both S1+F1 SHAs
    assert builder.F0_SAFETENSORS_SHA in builder.DOCUMENTED_DET_ASSOC_CASES[3][3]
    assert builder.F0_CKPT_SHA not in builder.DOCUMENTED_DET_ASSOC_CASES[3][3]
    assert builder.S1_CKPT_SHA in builder.DOCUMENTED_DET_ASSOC_CASES[0][3]
    assert builder.F1_FINETUNE_CKPT_SHA in builder.DOCUMENTED_DET_ASSOC_CASES[0][3]


def test_atomic_overwrite_excludes_stale_files(tmp_path: Path) -> None:
    builder = _load_builder()
    repo_root, eval_dir, out_dir = _make_fixture_tree(tmp_path)
    out_dir.mkdir(parents=True)
    # Mark out_dir as a recognized prior APP-03 bundle containing a stale leftover file.
    (out_dir / "manifest.json").write_text(
        json.dumps({"task": "APP-03"}), encoding="utf-8"
    )
    stale = out_dir / "stale_leftover.txt"
    stale.write_text("old junk", encoding="utf-8")

    with pytest.raises(FileExistsError):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=out_dir,
            overwrite=False,
            allow_unverified_inputs=True,
            allow_mismatch=True,
        )

    builder.build_package(
        repo_root=repo_root,
        eval_dir=eval_dir,
        out_dir=out_dir,
        overwrite=True,
        allow_unverified_inputs=True,
        allow_mismatch=True,
    )
    assert not stale.exists()
    sums = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert "stale_leftover.txt" not in sums


def test_overwrite_rejects_unrecognized_eval_cwd_root_and_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder()
    repo_root, eval_dir, _ = _make_fixture_tree(tmp_path)

    # 1. Unrecognized non-empty directory (missing APP-03 manifest) must NOT be deleted.
    foreign = tmp_path / "foreign_dir"
    foreign.mkdir()
    keep_file = foreign / "important.txt"
    keep_file.write_text("do not delete", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized non-empty directory"):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=foreign,
            overwrite=True,
            allow_unverified_inputs=True,
            allow_mismatch=True,
        )
    assert keep_file.read_text(encoding="utf-8") == "do not delete"

    # 2. Wrong task in manifest.json must also be rejected.
    (foreign / "manifest.json").write_text(
        json.dumps({"task": "OTHER"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unrecognized non-empty directory"):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=foreign,
            overwrite=True,
            allow_unverified_inputs=True,
            allow_mismatch=True,
        )
    assert keep_file.exists()

    # 3. eval_dir itself, parent containing eval_dir, and subdir inside eval_dir rejected.
    for bad_target in (eval_dir, eval_dir.parent, eval_dir / "nested_out"):
        with pytest.raises(ValueError, match="Refusing"):
            builder.build_package(
                repo_root=repo_root,
                eval_dir=eval_dir,
                out_dir=bad_target,
                overwrite=True,
                allow_unverified_inputs=True,
                allow_mismatch=True,
            )
    assert (eval_dir / "s0_holdout/evaluation_full.json").is_file()

    # 4. Filesystem root and cwd rejected.
    fs_root = Path(tmp_path.anchor)
    with pytest.raises(ValueError, match="Refusing"):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=fs_root,
            overwrite=True,
            allow_unverified_inputs=True,
            allow_mismatch=True,
        )

    cwd_dir = tmp_path / "active_cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    with pytest.raises(ValueError, match="Refusing"):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=cwd_dir,
            overwrite=True,
            allow_unverified_inputs=True,
            allow_mismatch=True,
        )

    # 5. Symlink passed through CLI main() must be caught BEFORE resolve().
    real_target = tmp_path / "symlink_target"
    real_target.mkdir()
    (real_target / "manifest.json").write_text(
        json.dumps({"task": "APP-03"}), encoding="utf-8"
    )
    link_path = tmp_path / "link_out"
    try:
        link_path.symlink_to(real_target, target_is_directory=True)
    except OSError:
        orig_is_symlink = Path.is_symlink

        def _fake_is_symlink(self: Path) -> bool:
            if self == link_path:
                return True
            return orig_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)

    with pytest.raises(ValueError, match="symlink"):
        builder.main(
            [
                "--repo-root",
                str(repo_root),
                "--eval-dir",
                str(eval_dir),
                "--output-dir",
                str(link_path),
                "--overwrite",
                "--allow-unverified-inputs",
                "--allow-mismatch",
            ]
        )
    assert (real_target / "manifest.json").is_file()


def test_tag_map_delta_zero_and_int_rib_delta(tmp_path: Path) -> None:
    builder = _load_builder()
    ab = {
        "failure_cases": {
            "worst_s1_cases": [],
            "largest_regressions": [
                {"image_id": "tie_img", "delta_macro_dice": 0.0},
                {"image_id": "neg_img", "delta_macro_dice": -0.02},
                {"image_id": "pos_img", "delta_macro_dice": 0.03},
            ],
            "largest_improvements": [
                {"image_id": "neg_only", "delta_macro_dice": -0.01},
                {"image_id": "good_img", "delta_macro_dice": 0.25},
            ],
        }
    }
    tags = builder._build_tag_map(ab)
    assert tags["tie_img"] == ["UNCHANGED"]
    assert tags["neg_img"] == ["REGRESSION"]
    assert tags["pos_img"] == ["LOWEST_GAIN"]
    assert "neg_only" not in tags
    assert tags["good_img"] == ["TOP_IMPROVEMENT"]

    repo_root, eval_dir, out_dir = _make_fixture_tree(tmp_path)
    s0_path = eval_dir / "s0_holdout/evaluation_full.json"
    s1_path = eval_dir / "s1_holdout/evaluation_full.json"
    s0 = json.loads(s0_path.read_text(encoding="utf-8"))
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    # Integer dice values (0 and 1): delta = 1 - 0 = 1.0 > 0.2 -> LARGE_GAIN (>0.2)
    s0["images"][2]["per_rib"]["R5"]["dice"] = 0
    s1["images"][2]["per_rib"]["R5"]["dice"] = 1
    s0_path.write_text(json.dumps(s0), encoding="utf-8")
    s1_path.write_text(json.dumps(s1), encoding="utf-8")

    builder.build_package(
        repo_root=repo_root,
        eval_dir=eval_dir,
        out_dir=out_dir,
        allow_unverified_inputs=True,
        allow_mismatch=True,
    )
    wb = load_workbook(out_dir / "ribmapx_app03_validation.xlsx")
    ws3 = wb["03_Seg_Per_Rib"]
    notes = {
        (ws3.cell(r, 1).value, ws3.cell(r, 3).value): ws3.cell(r, 25).value
        for r in range(2, ws3.max_row + 1)
    }
    assert notes[("vindr_case_003", "R5")] == "LARGE_GAIN (>0.2)"


def test_fail_closed_input_sha_and_provenance_mismatch(tmp_path: Path) -> None:
    builder = _load_builder()
    repo_root, eval_dir, out_dir = _make_fixture_tree(tmp_path)

    with pytest.raises(ValueError, match="Input JSON SHA-256"):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=out_dir,
            allow_unverified_inputs=False,
            allow_mismatch=True,
        )

    with pytest.raises(ValueError, match="Provenance verification failed"):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=out_dir,
            allow_unverified_inputs=True,
            allow_mismatch=False,
        )


def test_fail_closed_on_missing_required_file_and_bad_overlay(tmp_path: Path) -> None:
    builder = _load_builder()
    repo_root, eval_dir, out_dir = _make_fixture_tree(
        tmp_path, overlay_name="unmatched_patient_gt_s0_s1.png"
    )
    with pytest.raises(ValueError, match="does not match any image_id"):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=out_dir,
            allow_unverified_inputs=True,
            allow_mismatch=True,
        )

    (eval_dir / "ablation_holdout/overlays/unmatched_patient_gt_s0_s1.png").unlink()
    (repo_root / "docs/app04_release_checks.json").unlink()
    with pytest.raises(FileNotFoundError, match="app04_release_checks.json"):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=out_dir,
            allow_unverified_inputs=True,
            allow_mismatch=True,
        )


def test_fail_closed_on_s0_s1_parity_mismatch(tmp_path: Path) -> None:
    builder = _load_builder()
    repo_root, eval_dir, out_dir = _make_fixture_tree(tmp_path)
    s1_path = eval_dir / "s1_holdout/evaluation_full.json"
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    s1["images"][0]["per_rib"]["R1"]["is_valid_gt"] = True
    s1_path.write_text(json.dumps(s1), encoding="utf-8")

    with pytest.raises(ValueError, match="is_valid_gt mismatch"):
        builder.build_package(
            repo_root=repo_root,
            eval_dir=eval_dir,
            out_dir=out_dir,
            allow_unverified_inputs=True,
            allow_mismatch=True,
        )
