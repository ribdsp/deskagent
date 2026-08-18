"""The overlay windows: one per monitor, click-through, invisible to capture.

Why one window per monitor rather than one spanning the desktop: each monitor can
have its own scale factor, and a single window has a single
``devicePixelRatio``. A desktop-spanning window would draw correctly on the screen
it happens to belong to and be off by the ratio difference on the other.

Three window properties matter, and all three are load-bearing:

``WindowTransparentForInput``
    Clicks pass through to the application underneath. Without it deskagent's own
    annotations would block the buttons it is pointing at.
``WindowStaysOnTopHint`` + ``Tool``
    Stays above the application, never appears in the taskbar, never takes focus.
``exclude_from_capture``
    Windows can hide the overlay from screenshots outright. Everywhere else the
    overlay hides itself for the duration of a capture -- see :meth:`hidden`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QPainter, QPaintEvent, QScreen
from PySide6.QtWidgets import QWidget

from deskagent.overlay.painter import paint_scene
from deskagent.overlay.scene import DrawItem, Scene
from deskagent.overlay.theme import Theme, theme_by_name
from deskagent.platformx import backend
from deskagent.vision.geometry import DesktopGeometry, ScreenGeometry
from deskagent.vision.screens import desktop_from_qt

__all__ = ["OverlayManager", "OverlayWindow"]

log = logging.getLogger(__name__)

# How often expired shapes are swept. 100ms is invisible to the eye and costs
# nothing, and the timer only runs while something is on screen.
_SWEEP_MS = 100
# Long enough for the compositor to actually stop drawing the overlay before a
# screenshot is taken. Measured on Windows and X11; deliberately conservative,
# because a capture containing deskagent's own circles confuses the next answer.
_HIDE_SETTLE_S = 0.06


class OverlayWindow(QWidget):
    """A transparent canvas covering exactly one screen."""

    def __init__(
        self,
        screen: ScreenGeometry,
        qt_screen: QScreen,
        theme: Theme,
        *,
        click_through: bool = True,
    ) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if click_through:
            flags |= Qt.WindowType.WindowTransparentForInput
        super().__init__(None, flags)

        self.geometry_info = screen
        self._theme = theme
        self._items: tuple[DrawItem, ...] = ()

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        if click_through:
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setWindowTitle("deskagent overlay")

        # Assigning the screen before the first show keeps the window from being
        # created on the primary monitor and then migrated, which would briefly
        # paint at the wrong scale factor.
        self.setScreen(qt_screen)
        self.setGeometry(*screen.logical.as_int_tuple())

    @property
    def items(self) -> tuple[DrawItem, ...]:
        return self._items

    def set_items(self, items: Sequence[DrawItem]) -> None:
        self._items = tuple(items)
        if self._items:
            if not self.isVisible():
                self.show()
            self.update()
        elif self.isVisible():
            self.hide()

    def paintEvent(self, _event: QPaintEvent) -> None:  # Qt override, hence the camelCase
        if not self._items:
            return
        painter = QPainter(self)
        try:
            paint_scene(
                painter,
                self._items,
                theme=self._theme,
                width=float(self.width()),
                height=float(self.height()),
            )
        finally:
            painter.end()


class OverlayManager(QObject):
    """Owns one :class:`OverlayWindow` per screen and the shapes they show."""

    def __init__(
        self,
        *,
        theme: str | Theme = "graphite",
        click_through: bool = True,
        exclude_from_capture: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme if isinstance(theme, Theme) else theme_by_name(theme)
        self._click_through = click_through
        self._want_exclusion = exclude_from_capture
        self._excluded = False
        self._windows: dict[int, OverlayWindow] = {}
        self._deadlines: dict[int, list[tuple[float, DrawItem]]] = {}
        self._desktop: DesktopGeometry | None = None

        self._sweep = QTimer(self)
        self._sweep.setInterval(_SWEEP_MS)
        self._sweep.timeout.connect(self._drop_expired)

        # ``instance()`` is typed as the QCoreApplication base, which knows nothing
        # about screens; the isinstance check is what makes the signals reachable.
        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication):
            app.screenAdded.connect(lambda _s: self.refresh_screens())
            app.screenRemoved.connect(lambda _s: self.refresh_screens())

    # -- screens ------------------------------------------------------------
    @property
    def theme(self) -> Theme:
        return self._theme

    @property
    def desktop(self) -> DesktopGeometry:
        if self._desktop is None:
            self.refresh_screens()
        assert self._desktop is not None
        return self._desktop

    @property
    def excluded_from_capture(self) -> bool:
        """True when the OS hides these windows from screenshots for us."""
        return self._excluded

    def refresh_screens(self) -> DesktopGeometry:
        """Rebuild the windows to match the current monitor layout."""
        desktop = desktop_from_qt()
        qt_screens = QGuiApplication.screens()

        self.clear()
        for window in self._windows.values():
            window.hide()
            window.deleteLater()
        self._windows = {}

        excluded = bool(self._want_exclusion)
        platform = backend()
        for screen in desktop.screens:
            qt_screen = _match_screen(qt_screens, screen)
            if qt_screen is None:  # pragma: no cover - layout changed mid-refresh
                log.debug("no Qt screen for %r; skipping overlay", screen.name)
                continue
            window = OverlayWindow(
                screen, qt_screen, self._theme, click_through=self._click_through
            )
            self._windows[screen.index] = window
            if self._want_exclusion:
                # winId() creates the native window, which is required before the
                # affinity call can succeed.
                excluded = platform.exclude_from_capture(int(window.winId())) and excluded

        self._excluded = excluded and bool(self._windows)
        self._desktop = desktop
        log.debug(
            "overlay ready on %d screen(s), capture exclusion %s",
            len(self._windows),
            "on" if self._excluded else "off (will hide during captures)",
        )
        return desktop

    # -- content ------------------------------------------------------------
    def show_scene(self, scene: Scene) -> None:
        """Display a scene, replacing whatever was on screen."""
        if not self._windows:
            self.refresh_screens()

        now = time.monotonic()
        self._deadlines = {}
        for index, window in self._windows.items():
            items = scene.items_for(index)
            self._deadlines[index] = [(now + item.style.ttl_ms / 1000.0, item) for item in items]
            window.set_items(items)

        if scene.item_count:
            self._sweep.start()
        else:
            self._sweep.stop()

    def clear(self) -> None:
        self._sweep.stop()
        self._deadlines = {}
        for window in self._windows.values():
            window.set_items(())

    def _drop_expired(self) -> None:
        now = time.monotonic()
        remaining = 0
        for index, entries in self._deadlines.items():
            alive = [entry for entry in entries if entry[0] > now]
            if len(alive) != len(entries):
                self._deadlines[index] = alive
                window = self._windows.get(index)
                if window is not None:
                    window.set_items([item for _deadline, item in alive])
            remaining += len(alive)
        if not remaining:
            self._sweep.stop()

    # -- capture ------------------------------------------------------------
    @contextmanager
    def hidden(self) -> Iterator[None]:
        """Hide the overlay for the duration of a capture, if it must be.

        A no-op where the OS excludes these windows from capture, which is the
        case that matters: hiding and restoring makes the annotations flicker, and
        on Windows there is no reason to pay that.
        """
        if self._excluded:
            yield
            return

        visible = [w for w in self._windows.values() if w.isVisible()]
        for window in visible:
            window.hide()
        if visible:
            app = QGuiApplication.instance()
            if app is not None:
                app.processEvents()
            time.sleep(_HIDE_SETTLE_S)
        try:
            yield
        finally:
            for window in visible:
                window.show()


def _match_screen(qt_screens: Sequence[QScreen], screen: ScreenGeometry) -> QScreen | None:
    for qt_screen in qt_screens:
        if qt_screen.name() == screen.name:
            return qt_screen
    if 0 <= screen.index < len(qt_screens):  # pragma: no cover - unnamed screens
        return qt_screens[screen.index]
    return None
