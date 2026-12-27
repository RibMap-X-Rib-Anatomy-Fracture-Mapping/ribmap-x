"""Shared Playwright browser launcher supporting Chrome locally and Chromium in CI."""

from __future__ import annotations

import os
from typing import Any

from playwright.sync_api import Error as PlaywrightError


def launch_browser(pw: Any) -> Any:
    """Launch system Chrome when requested/available, otherwise Playwright Chromium."""
    channel = os.environ.get("RIBMAPX_PLAYWRIGHT_CHANNEL")
    if channel:
        return pw.chromium.launch(channel=channel, headless=True)
    try:
        return pw.chromium.launch(channel="chrome", headless=True)
    except (PlaywrightError, OSError):
        return pw.chromium.launch(headless=True)
