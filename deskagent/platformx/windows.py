"""Windows backend: DPI awareness, true monitor rects, capture exclusion.

The three calls here are the reason annotations land on the right pixel and the
overlay does not appear in its own screenshots.

``SetProcessDpiAwarenessContext(PER_MONITOR_AWARE_V2)``
    Without it, Windows lies about coordinates on a scaled display: a 1920x1080
    panel at 125% reports 1536x864 and every physical rect is 25% wrong. Qt 6
    already asks for this, but deskagent may be imported before Qt (or without
    it, in tests), and asking twice is harmless.
``EnumDisplayMonitors``
    Gives the real physical rect of each monitor. Qt's logical layout cannot be
    divided by a scale factor to recover it once monitors have *different* scale
    factors, so the rects are taken from the OS and paired by device name.
``SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)``
    Makes the overlay invisible to screen capture. Without it deskagent
    photographs its own annotations and the next answer describes them as part of
    the application.

``EnumWindows`` then answers "which application is this?" without spending a
screenshot on the question.
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os

from deskagent.platformx.base import (
    MAX_LISTED_WINDOWS,
    Capabilities,
    GenericBackend,
    WindowInfo,
    rank_windows,
)
from deskagent.vision.geometry import Rect

__all__ = ["WindowsBackend"]

log = logging.getLogger(__name__)

# Windows 10 1703+; -4 is DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2.
_PER_MONITOR_AWARE_V2 = -4
_PROCESS_PER_MONITOR_DPI_AWARE = 2
# Windows 10 2004+. Older builds only offer WDA_MONITOR, which paints the
# captured region black -- worse than being visible, so it is not used.
_WDA_EXCLUDEFROMCAPTURE = 0x00000011
# DwmGetWindowAttribute(DWMWA_CLOAKED): a window that is visible and titled but
# not actually on screen. Every Windows 10+ session has several -- Settings,
# Store, the "Windows Input Experience" -- and they would otherwise be listed as
# open applications the user is looking at.
_DWMWA_CLOAKED = 14


class WindowsBackend(GenericBackend):
    name = "windows"

    def capabilities(self) -> Capabilities:
        """What works on this machine right now, not what Windows could do.

        The UI tree and synthetic input live in optional extras. Reporting them as
        available when their package is missing would make ``doctor`` promise a
        feature that fails on first use, and would send the agent down a code path
        that cannot run instead of the degraded one that can.
        """
        has_uia = _available("comtypes")
        has_input = _available("pynput")
        notes = []
        if not has_uia:
            notes.append("no comtypes: install the [uia] extra for pixel-exact targets")
        if not has_input:
            notes.append("no pynput: install the [control] extra for hotkeys and control mode")
        return Capabilities(
            overlay_click_through=True,
            overlay_always_on_top=True,
            overlay_excluded_from_capture=True,
            physical_monitor_rects=True,
            active_window=True,
            ui_tree=has_uia,
            global_hotkeys=has_input,
            synthetic_input=has_input,
            notes=tuple(notes),
        )

    def set_dpi_awareness(self) -> None:
        """Ask for per-monitor v2 awareness, tolerating "already set"."""
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        except (AttributeError, OSError):  # pragma: no cover - non-Windows
            return
        try:
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(_PER_MONITOR_AWARE_V2)):
                return
        except AttributeError:  # pragma: no cover - Windows 8.1
            pass
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(  # type: ignore[attr-defined]
                _PROCESS_PER_MONITOR_DPI_AWARE
            )
        except (AttributeError, OSError) as exc:
            # E_ACCESSDENIED means someone (usually Qt) already set it.
            log.debug("dpi awareness already set or unavailable: %s", exc)

    def physical_monitor_rects(self) -> dict[str, Rect]:
        try:
            import win32api
        except ImportError:  # pragma: no cover - pywin32 is a win32 core dep
            log.warning("pywin32 missing: falling back to Qt's scaled monitor rects")
            return {}

        rects: dict[str, Rect] = {}
        for handle, _hdc, _rect in win32api.EnumDisplayMonitors():
            try:
                info = win32api.GetMonitorInfo(handle)
            except Exception as exc:
                log.debug("skipping monitor %s: %s", handle, exc)
                continue
            left, top, right, bottom = info["Monitor"]
            # Qt reports QScreen.name() as this same device string on Windows,
            # which is what lets the two lists be paired reliably.
            rects[str(info.get("Device", ""))] = Rect.from_ltrb(left, top, right, bottom)
        return rects

    def exclude_from_capture(self, window_id: int) -> bool:
        if not window_id:
            return False
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            ok = bool(user32.SetWindowDisplayAffinity(int(window_id), _WDA_EXCLUDEFROMCAPTURE))
        except (AttributeError, OSError, ValueError) as exc:  # pragma: no cover
            log.debug("SetWindowDisplayAffinity unavailable: %s", exc)
            return False
        if not ok:
            log.info(
                "this Windows build cannot exclude the overlay from capture; "
                "hiding it during screenshots instead"
            )
        return ok

    def list_windows(self, *, limit: int = MAX_LISTED_WINDOWS) -> tuple[WindowInfo, ...]:
        try:
            import win32con
            import win32gui
            import win32process
        except ImportError:  # pragma: no cover - pywin32 is a win32 core dep
            log.warning("pywin32 missing: cannot list windows")
            return ()

        foreground = win32gui.GetForegroundWindow()
        names: dict[int, str] = {}
        found: list[WindowInfo] = []

        def visit(handle: int, _extra: object) -> bool:
            if not win32gui.IsWindowVisible(handle):
                return True
            style = win32gui.GetWindowLong(handle, win32con.GWL_EXSTYLE)
            if style & win32con.WS_EX_TOOLWINDOW:
                # Palettes and helper windows. This is what keeps the NVIDIA
                # overlay and explorer's "Program Manager" out of the list.
                return True
            if _is_cloaked(handle):
                return True

            title = win32gui.GetWindowText(handle) or ""
            minimised = bool(win32gui.IsIconic(handle))
            _thread, pid = win32process.GetWindowThreadProcessId(handle)
            if pid not in names:
                names[pid] = _process_name(pid)
            found.append(
                WindowInfo(
                    title=title,
                    process=names[pid],
                    pid=int(pid),
                    rect=_window_rect(handle, minimised=minimised),
                    is_active=handle == foreground,
                    is_minimised=minimised,
                )
            )
            return True

        try:
            win32gui.EnumWindows(visit, None)
        except Exception as exc:  # pragma: no cover - EnumWindows aborts rarely
            # Partial results are still worth having: the callback may have failed
            # on one hostile window after filling most of the list.
            log.debug("EnumWindows stopped early: %s", exc)

        return rank_windows(found, own_pid=os.getpid(), limit=limit)


def _available(module: str) -> bool:
    """Whether an optional extra is importable, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # a broken or namespace-shadowed install
        return False


def _window_rect(handle: int, *, minimised: bool) -> Rect:
    """Where the window is, or where it would be if it were not minimised.

    ``GetWindowRect`` on a minimised window answers ``(-32000, -32000, ...)``,
    which is not a place. ``GetWindowPlacement`` remembers the restored position,
    which is both a real rect and the one that will be true a moment after the user
    clicks the taskbar.
    """
    import win32gui

    if minimised:
        try:
            _flags, _show, _minpos, _maxpos, normal = win32gui.GetWindowPlacement(handle)
            left, top, right, bottom = normal
            return Rect.from_ltrb(left, top, right, bottom)
        except Exception as exc:  # pywin32 raises its own error type, not OSError
            log.debug("no placement for window %s: %s", handle, exc)
    left, top, right, bottom = win32gui.GetWindowRect(handle)
    return Rect.from_ltrb(left, top, right, bottom)


def _is_cloaked(handle: int) -> bool:
    """True for windows the compositor is keeping off screen."""
    try:
        dwmapi = ctypes.windll.dwmapi  # type: ignore[attr-defined]
    except (AttributeError, OSError):  # pragma: no cover - non-Windows
        return False
    cloaked = ctypes.c_int(0)
    result = dwmapi.DwmGetWindowAttribute(
        ctypes.c_void_p(handle),
        ctypes.c_uint(_DWMWA_CLOAKED),
        ctypes.byref(cloaked),
        ctypes.sizeof(cloaked),
    )
    # A non-zero HRESULT means the attribute is unsupported on this build; treat
    # the window as visible rather than hiding everything.
    return result == 0 and cloaked.value != 0


def _process_name(pid: int) -> str:
    """``mixxx.exe`` for a pid, or an empty string if it cannot be read.

    Elevated processes refuse to answer, and a process can exit between being
    enumerated and being asked. Neither is worth failing the whole list over.
    """
    try:
        import psutil

        return psutil.Process(pid).name()
    except Exception as exc:  # psutil raises NoSuchProcess, AccessDenied, OSError...
        log.debug("no process name for pid %s: %s", pid, exc)
        return ""
