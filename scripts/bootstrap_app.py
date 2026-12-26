"""Thin CLI wrapper for automated RibMap-X setup, verification, and launch."""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.app.deploy import main

if __name__ == "__main__":
    raise SystemExit(main())
