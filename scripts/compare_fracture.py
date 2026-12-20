"""Compare paired FRAC-03 validation summaries without reopening any images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.detection.release import CONFIG_SHA, read_json, require
from ribmapx.detection.trainer import load_state


def _best(run: Path, condition: str) -> tuple[dict, dict]:
    pipeline = read_json(run / "pipeline_metadata.json")
    ctx = pipeline["identity"]
    require(
        pipeline["status"] == "completed"
        and ctx["condition"] == condition
        and ctx["seed"] == 42
        and ctx["design_sha256"] == CONFIG_SHA,
        "Wrong condition, design or unfinished run",
    )
    source = None
    for name in ("pretrain", "finetune") if condition == "F1" else ("finetune",):
        directory = run / name
        summary = pipeline["stages"][name]
        meta = read_json(directory / "run_metadata.json")
        identity = meta["identity"]
        require(
            meta["status"] == summary["status"] == "completed"
            and identity["stage"] == name
            and all(identity[k] == value for k, value in ctx.items())
            and meta["best_sha256"] == summary["best_sha256"]
            and (source is None or identity["source_sha256"] == source),
            "Inconsistent stage history or F1 transfer",
        )
        source = summary["best_sha256"]
        state = load_state(directory / "best.pt", identity, source)
        require(
            state["epoch"] == meta["best_epoch"] == summary["best_epoch"],
            "Wrong selected epoch",
        )
        validation = state["validation"]
        del state
    return ctx, validation


def compare(f0: Path, f1: Path) -> dict:
    left, a = _best(f0, "F0")
    right, b = _best(f1, "F1")
    require(
        all(left[k] == right[k] for k in ("smoke", "real", "config_sha256", "workers"))
        and all(
            a[k] == b[k]
            for k in (
                "gt",
                "images",
                "negative_images",
                "ignore_regions",
                "score_threshold",
                "match_iou",
            )
        )
        and a["froc"].keys() == b["froc"].keys(),
        "Unpaired releases or real validation settings",
    )

    def row(x: float | None, y: float | None) -> dict:
        return {
            "F0": x,
            "F1": y,
            "F1_minus_F0": y - x if x is not None and y is not None else None,
        }

    return {
        "scope": "synthetic_only" if left["smoke"] else "selected_validation_only",
        "run_ids": [left["run_id"], right["run_id"]],
        "real": left["real"],
        "same_environment": left["environment"] == right["environment"],
        "images": a["images"],
        "gt": a["gt"],
        "metrics": {
            k: row(a[k], b[k])
            for k in (
                "map_50_95",
                "ap50",
                "ap75",
                "precision",
                "recall",
                "fp_per_image",
                "froc_mean",
                "tp",
                "fp",
                "fn",
            )
        },
        "froc": {budget: row(s, b["froc"][budget]) for budget, s in a["froc"].items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("f0", type=Path)
    parser.add_argument("f1", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.f0, args.f1), allow_nan=False, indent=2))
