"""Prepare the approved X-Raydar development release without staging its holdout."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.detection.release import approval, finalize_real, require
from ribmapx.detection.xraydar import fetch_plan, stage_development, validate_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--real-root",
        type=Path,
        help="Existing native PNG directory; otherwise stage from Hugging Face",
    )
    args = parser.parse_args()
    try:
        require(not args.output.exists(), "X-Raydar release already exists")
        gate = approval("F0")
        expected = gate["real"]["plan_sha256"]
        plan = fetch_plan()
        validate_plan(plan, expected)
        ctx = nullcontext(args.real_root) if args.real_root else stage_development(plan)
        with ctx as root:
            summary = finalize_real(
                plan, root, args.output, expected, gate["real"]["release_sha256"]
            )
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.error(f"X-Raydar file preparation failed ({type(exc).__name__})")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
