"""Per-OS backends, selected once per process.

Importing the platform modules lazily keeps ``import deskagent`` free of ctypes
and pywin32 on the machines that do not need them, which matters for the tests
that run on every OS in CI.
"""

from __future__ import annotations

import sys
from functools import lru_cache

from deskagent.platformx.base import Capabilities, GenericBackend, PlatformBackend

__all__ = ["Capabilities", "GenericBackend", "PlatformBackend", "backend"]


@lru_cache(maxsize=1)
def backend() -> PlatformBackend:
    """The backend for this OS. Falls back to the portable Qt-only paths."""
    if sys.platform.startswith("win"):
        from deskagent.platformx.windows import WindowsBackend

        return WindowsBackend()
    if sys.platform == "darwin":
        from deskagent.platformx.macos import MacBackend

        return MacBackend()
    if sys.platform.startswith("linux"):
        from deskagent.platformx.linux import LinuxBackend

        return LinuxBackend()
    return GenericBackend()
