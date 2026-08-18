"""macOS backend.

Qt handles the overlay itself: a frameless translucent window with
``WindowTransparentForInput`` is click-through and stays on top without any
AppKit calls. What macOS does *not* offer is an equivalent of
``WDA_EXCLUDEFROMCAPTURE``, so the overlay manager hides the annotations for the
duration of a capture instead.

Screen recording, accessibility and input control each need explicit permission
in System Settings, which is why they are reported as capabilities rather than
assumed: the honest answer at startup is better than a mysterious blank
screenshot later.
"""

from __future__ import annotations

from deskagent.platformx.base import Capabilities, GenericBackend

__all__ = ["MacBackend"]


class MacBackend(GenericBackend):
    name = "macos"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            overlay_click_through=True,
            overlay_always_on_top=True,
            # No public API; the overlay is hidden while a capture is taken.
            overlay_excluded_from_capture=False,
            # Qt's logical layout matches the physical one at the integer scale
            # factors macOS uses, so no separate enumeration is needed.
            physical_monitor_rects=False,
            active_window=True,
            ui_tree=True,
            global_hotkeys=True,
            synthetic_input=True,
            notes=(
                "screen capture needs Screen Recording permission",
                "the UI tree and control mode need Accessibility permission",
                "the overlay is hidden for a moment during each capture",
            ),
        )
