"""Process-level I/O helpers shared by the weather scripts."""

from __future__ import annotations

import sys


def setup_utf8_stdout() -> None:
    """Reconfigure stdout to UTF-8 when supported (Windows console fix)."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
