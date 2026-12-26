"""Run the local RibMap-X server with the unified FRAC-04/APP-01 inference engine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.app.cli import build_parser
from ribmapx.app.cli import main as cli_main
from ribmapx.app.cli import resolve_startup_pipeline as _resolve_startup_pipeline
from ribmapx.app.inference import DEFAULT_RELEASE, Pipeline


def resolve_startup_pipeline(args: argparse.Namespace) -> Pipeline:
    """Resolve CLI flags forwarding ``DEFAULT_RELEASE`` for compatibility."""
    return _resolve_startup_pipeline(args, default_release=DEFAULT_RELEASE)


def main(argv: list[str] | None = None) -> None:
    cli_main(argv)


__all__ = [
    "DEFAULT_RELEASE",
    "Pipeline",
    "build_parser",
    "main",
    "resolve_startup_pipeline",
]

if __name__ == "__main__":
    main()
