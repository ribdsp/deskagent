"""Linux backend, with the Wayland caveats stated rather than discovered.

On X11 everything deskagent needs works: override-redirect always-on-top
windows, input-transparent overlays, window enumeration through Xlib, and
synthetic input.

Wayland removes most of it on purpose. A client cannot force itself on top, there
is no protocol for "which window is focused", and screen capture goes through the
xdg-desktop-portal permission dialog. deskagent still runs -- the overlay becomes
an ordinary window -- but pretending otherwise would waste the user's time, so the
degradation is reported at startup.
"""

from __future__ import annotations

import os

from deskagent.platformx.base import Capabilities, GenericBackend

__all__ = ["LinuxBackend", "is_wayland"]


def is_wayland() -> bool:
    return "wayland" in os.environ.get("XDG_SESSION_TYPE", "").lower() or bool(
        os.environ.get("WAYLAND_DISPLAY")
    )


class LinuxBackend(GenericBackend):
    name = "linux"

    def capabilities(self) -> Capabilities:
        if is_wayland():
            return Capabilities(
                overlay_click_through=True,
                overlay_always_on_top=False,
                overlay_excluded_from_capture=False,
                physical_monitor_rects=False,
                active_window=False,
                ui_tree=False,
                global_hotkeys=False,
                synthetic_input=False,
                notes=(
                    "Wayland: the overlay cannot stay on top and becomes a normal window",
                    "Wayland: no API for the active window; deskagent captures the whole screen",
                    "Wayland: capture goes through xdg-desktop-portal and asks permission",
                    "X11 sessions support every deskagent feature",
                ),
            )
        return Capabilities(
            overlay_click_through=True,
            overlay_always_on_top=True,
            overlay_excluded_from_capture=False,
            physical_monitor_rects=False,
            active_window=True,
            ui_tree=True,
            global_hotkeys=True,
            synthetic_input=True,
            notes=(
                "X11: the UI tree needs an AT-SPI enabled desktop",
                "the overlay is hidden for a moment during each capture",
            ),
        )
