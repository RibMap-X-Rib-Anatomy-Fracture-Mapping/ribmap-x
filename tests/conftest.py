"""Pytest configuration ensuring src/ is discoverable."""

import sys
from pathlib import Path

# Ensure src/ is always on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
