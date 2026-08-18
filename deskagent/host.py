"""The real desktop, wired to the tools the model calls.

:class:`deskagent.core.tools.Host` says what the tools need; this says how it is
actually done -- ``mss`` for pixels, the overlay windows for ink, the platform
backend for window titles. It lives outside ``core/`` on purpose: ``core`` is the
part that has to be testable with no Qt at all, and this is the part that cannot
be.

Two decisions worth the words:

*The last capture is what an annotation means.* The model answers in fractions of
an image ("0.42 across"), and only this object knows which image that was. It
keeps the most recent :class:`Capture` and resolves against its geometry, so a
circle lands on the monitor and the crop the model was actually looking at.

*No capture, no ink.* Asked to annotate before anything has been captured, it
draws nothing and says so. Guessing that the fractions meant the primary screen
would put a confident circle in the wrong place, and a wrong mark is worse than
no mark -- the user trusts what is drawn more than what is said.
"""

from __future__ import annotations

import logging
from typing import Protocol

from deskagent.config import Settings
from deskagent.overlay.scene import NormResolver, Scene, build_scene
from deskagent.overlay.shapes import Shape
from deskagent.platformx.base import MAX_LISTED_WINDOWS, PlatformBackend, WindowInfo
from deskagent.vision.capture import Capture
from deskagent.vision.geometry import DesktopGeometry, Rect

__all__ = ["DesktopHost", "Surface"]

log = logging.getLogger(__name__)


class Surface(Protocol):
    """The bit of the Qt application the tools reach through.

    Narrow on purpose: a fake of this is six methods, which is what makes the
    grounding logic below testable without starting Qt.
    """

    settings: Settings
    desktop: DesktopGeometry

    def capture_screen(self, index: int | None = None, *, label: str = "") -> Capture: ...

    def capture_desktop(self, *, label: str = "all screens") -> Capture: ...

    def capture_rect(self, rect: Rect, *, label: str = "") -> Capture: ...

    def show_scene(self, scene: Scene) -> None: ...


class DesktopHost:
    """Implements :class:`deskagent.core.tools.Host` against the running app."""

    def __init__(self, surface: Surface, backend: PlatformBackend) -> None:
        self.surface = surface
        self.backend = backend
        # The image every later norm_point and norm_rect is a fraction of.
        self.last_capture: Capture | None = None

    # -- looking ------------------------------------------------------------
    def list_windows(self, *, limit: int = MAX_LISTED_WINDOWS) -> tuple[WindowInfo, ...]:
        return self.backend.list_windows(limit=limit)

    def capture_screen(self, index: int | None = None) -> Capture:
        return self._remember(self.surface.capture_screen(index))

    def capture_desktop(self) -> Capture:
        return self._remember(self.surface.capture_desktop())

    def capture_rect(self, rect: Rect, *, label: str = "") -> Capture:
        return self._remember(self.surface.capture_rect(rect, label=label))

    def read_ui_tree(self) -> str:
        """Empty until P5 teaches the platform backends to read one.

        Empty rather than an exception because the tool turns "" into a sentence
        that tells the model to use a text or norm target instead, and because
        :class:`deskagent.core.agent.Agent` withholds the tool entirely where the
        platform says it cannot work.
        """
        return ""

    # -- pointing -----------------------------------------------------------
    def annotate(self, shapes: tuple[Shape, ...]) -> int:
        """Draw ``shapes`` and return how many landed on screen."""
        capture = self.last_capture
        if capture is None:
            log.info("refused to annotate before anything was captured")
            return 0

        scene = build_scene(
            shapes,
            resolver=NormResolver(capture.geometry),
            desktop=self.surface.desktop,
            default_ttl_ms=self.surface.settings.overlay.default_ttl_ms,
        )
        self.surface.show_scene(scene)
        # One entry per shape that could not be placed, so this counts shapes --
        # unlike Scene.item_count, which counts a spotlight once per monitor.
        return len(shapes) - len(scene.unresolved)

    # -- the pieces ---------------------------------------------------------
    def _remember(self, capture: Capture) -> Capture:
        self.last_capture = capture
        return capture
