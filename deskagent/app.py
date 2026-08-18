"""Process bootstrap: DPI first, then Qt, then the pieces that draw.

The ordering here is the load-bearing part. ``set_dpi_awareness()`` must run
before Qt creates any window, because on Windows the awareness mode of a process
is fixed the moment the first window appears -- get it wrong and every coordinate
is off by the scale factor, which on this machine's 125% display is a 20% error
in the direction that looks almost right.

:class:`DeskAgentApp` owns the long-lived objects and, importantly, is where the
overlay and the capturer are wired together: :meth:`DeskAgentApp.capture_screen`
hides the overlay for the duration of the grab where the OS cannot do it for us.
Callers that reach for ``ScreenCapturer`` directly lose that, which is why the
higher layers are given this object instead.

It is also the seam between Qt and asyncio. A Qt signal cannot await anything, so
:meth:`DeskAgentApp.attach_session` is where pressing the orb turns into a task on
the event loop and where the session's states turn back into a colour on the orb.
Both directions are one-way, which is what keeps the session testable with no Qt.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from deskagent.config import Settings
from deskagent.core.events import Event, StateChanged
from deskagent.overlay.scene import Scene
from deskagent.overlay.theme import theme_by_name
from deskagent.overlay.window import OverlayManager
from deskagent.platformx import backend
from deskagent.ui.icons import app_icon
from deskagent.ui.orb import Orb, OrbState
from deskagent.vision.capture import Capture, ScreenCapturer
from deskagent.vision.geometry import Rect

if TYPE_CHECKING:
    from deskagent.core.agent import Answer
    from deskagent.core.session import Session

__all__ = ["DeskAgentApp", "create_qt_app", "prepare_process"]

log = logging.getLogger(__name__)


def prepare_process() -> None:
    """Everything that must happen before Qt exists. Safe to call twice."""
    backend().set_dpi_awareness()


def create_qt_app(argv: Sequence[str] | None = None) -> QApplication:
    """The single :class:`QApplication`, configured for an overlay-style tool."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing

    # Qt would otherwise be free to round 1.25 to 1.0 on some platforms, which
    # silently shrinks the logical desktop and moves every annotation.
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(list(argv) if argv is not None else sys.argv[:1])
    app.setApplicationName("deskagent")
    app.setApplicationDisplayName("deskagent")
    app.setDesktopFileName("deskagent")
    # The orb and the overlay are not "the window"; closing a transcript must not
    # end the process.
    app.setQuitOnLastWindowClosed(False)
    return app


class DeskAgentApp:
    """Owns the Qt application, the overlay, the orb and the tray icon."""

    def __init__(self, settings: Settings, *, app: QApplication | None = None) -> None:
        self.settings = settings
        self.app = app if app is not None else create_qt_app()
        self.theme = theme_by_name(settings.overlay.theme)
        self.app.setWindowIcon(app_icon(self.theme))

        overlay_cfg = settings.overlay
        self.overlay = OverlayManager(
            theme=self.theme,
            click_through=overlay_cfg.click_through,
            exclude_from_capture=overlay_cfg.exclude_from_capture,
        )
        self.desktop = self.overlay.refresh_screens()
        self.capturer = ScreenCapturer.from_settings(settings, self.desktop)

        self.orb = self._build_orb() if settings.ui.orb.enabled else None
        self.tray = self._build_tray()

        # Set by attach_session: without one, the orb is honest about the fact
        # that nothing is listening.
        self._session: Session | None = None
        self._release: asyncio.Event | None = None
        self._turn: asyncio.Future[Answer | None] | None = None
        self._quit_hooks: list[Callable[[], None]] = []

        # Connected after OverlayManager's own handler, so by the time this runs
        # the manager has already rebuilt its windows and its desktop is current.
        self.app.screenAdded.connect(lambda _s: self._screens_changed())
        self.app.screenRemoved.connect(lambda _s: self._screens_changed())

        log.info(
            "deskagent ready: %d screen(s), overlay %s from capture, theme %s",
            len(self.desktop.screens),
            "excluded" if self.overlay.excluded_from_capture else "hidden during",
            self.theme.name,
        )

    # -- construction -------------------------------------------------------
    def _build_orb(self) -> Orb:
        cfg = self.settings.ui.orb
        orb = Orb(theme=self.theme, size_px=cfg.size_px, opacity=cfg.opacity)
        orb.place(cfg.position)
        orb.talk_started.connect(self._talk_started)
        orb.talk_finished.connect(self._talk_finished)
        orb.moved.connect(self._orb_moved)
        orb.menu_requested.connect(self._show_menu)
        return orb

    def _build_tray(self) -> QSystemTrayIcon | None:
        if not QSystemTrayIcon.isSystemTrayAvailable():  # pragma: no cover - headless
            log.debug("no system tray on this desktop; skipping the tray icon")
            return None
        tray = QSystemTrayIcon(app_icon(self.theme), self.app)
        tray.setToolTip("deskagent")
        tray.setContextMenu(self._menu())
        tray.activated.connect(self._tray_activated)
        return tray

    def _menu(self) -> QMenu:
        """The menu shown from the tray and from a right-click on the orb.

        Only actions that actually do something are listed; a menu full of greyed
        out promises is worse than a short menu.
        """
        menu = QMenu()
        status = menu.addAction(
            "overlay hidden from screenshots"
            if self.overlay.excluded_from_capture
            else "overlay hides itself during capture"
        )
        status.setEnabled(False)
        menu.addSeparator()
        menu.addAction("Clear annotations", self.clear_overlay)
        menu.addSeparator()
        menu.addAction("Quit deskagent", self.quit)
        return menu

    # -- overlay + capture --------------------------------------------------
    def show_scene(self, scene: Scene) -> None:
        self.overlay.show_scene(scene)
        for reason in scene.unresolved:
            log.info("not drawn: %s", reason)

    def clear_overlay(self) -> None:
        self.overlay.clear()

    def capture_screen(self, index: int | None = None, *, label: str = "") -> Capture:
        """Capture one monitor with deskagent's own annotations kept out of it."""
        with self.overlay.hidden():
            return self.capturer.capture_screen(index, label=label)

    def capture_desktop(self, *, label: str = "all screens") -> Capture:
        with self.overlay.hidden():
            return self.capturer.capture_desktop(label=label)

    def capture_rect(self, rect: Rect, *, label: str = "") -> Capture:
        """Capture one region -- in practice, the focused window.

        The monitor is worked out from the rect rather than asked for: a window
        can be dragged to the second screen between one question and the next,
        and capturing it against the wrong screen's scale factor would hand the
        model a stretched picture of the right window.
        """
        monitor = self.desktop.screen_for_physical(rect.center)
        with self.overlay.hidden():
            return self.capturer.capture_rect(rect, monitor_index=monitor.index, label=label)

    def _screens_changed(self) -> None:
        self.desktop = self.overlay.desktop
        self.capturer = replace(self.capturer, desktop=self.desktop)
        if self.orb is not None:
            # A removed monitor can leave the orb off-screen entirely.
            self.orb.place(self.settings.ui.orb.position)
        log.info("monitor layout changed: now %d screen(s)", len(self.desktop.screens))

    # -- orb ----------------------------------------------------------------
    def attach_session(self, session: Session) -> None:
        """Let the orb ask this session questions, and follow what it is doing.

        Call it before :meth:`start`. Holding the orb then puts a task on whatever
        asyncio loop is running at that moment, because a Qt slot cannot await.
        """
        self._session = session
        session.bus.subscribe(self._session_event)

    def _talk_started(self) -> None:
        if self._session is None:
            log.info("push-to-talk pressed, but no session is attached")
            return
        # A fresh event per turn: the one from the last question has been set and
        # would end this recording before it began.
        self._release = asyncio.Event()
        # Not awaited, by construction -- this is a Qt slot. A press arriving
        # while the last answer is still being spoken is meant to reach the
        # session, which is where interrupting is decided.
        self._turn = asyncio.ensure_future(
            self._session.listen(until=self._release, on_level=self.show_level)
        )
        self._turn.add_done_callback(_turn_finished)

    def _talk_finished(self) -> None:
        if self._release is not None:
            # Ends the recording. What happens next -- thinking, speaking, back to
            # idle -- comes back through _session_event, so the orb is never told
            # it is idle while the answer is still being read out.
            self._release.set()
        elif self.orb is not None:
            self.orb.set_state(OrbState.IDLE)

    def show_level(self, level: float) -> None:
        """Move the ring on the orb. Public because the wake word records too.

        A turn started by the phrase has no button being held, so nothing else
        would tell the user that deskagent is listening to them right now.
        """
        if self.orb is not None:
            self.orb.set_level(level)

    def _session_event(self, event: Event) -> None:
        """The session's state, as a colour on the orb.

        The two enums share their values on purpose; see
        :class:`deskagent.core.events.SessionState`.
        """
        if isinstance(event, StateChanged) and self.orb is not None:
            self.orb.set_state(OrbState(event.state.value))

    def _orb_moved(self, x: int, y: int) -> None:
        # Remembering this across restarts is the Settings window's job; logging
        # it means the position is at least recoverable by hand today.
        log.debug("orb moved to (%d, %d)", x, y)

    def _show_menu(self, position: QPoint) -> None:
        self._menu().exec(position)

    def _tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger and self.orb is not None:
            self.orb.show()
            self.orb.raise_()

    # -- lifecycle ----------------------------------------------------------
    def on_quit(self, hook: Callable[[], None]) -> None:
        """Register something to run when deskagent is asked to quit.

        The tray and the orb menu are the only ways out of a session, and the
        caller that owns the microphone and the HTTP client is not either of them.
        ``QApplication.aboutToQuit`` is not used for this: under ``qasync`` there is
        no ``exec()`` to emit it, so a shutdown hooked to it would never run.
        """
        self._quit_hooks.append(hook)

    def start(self) -> None:
        if self.tray is not None:
            self.tray.show()
        if self.orb is not None and not self.settings.ui.start_minimised:
            self.orb.show()

    def run(self) -> int:
        self.start()
        return int(self.app.exec())

    def quit(self) -> None:
        self.overlay.clear()
        if self._session is not None:
            # Quitting while an answer is being read out should be quiet at once,
            # not after the sentence in the device buffer.
            self._session.interrupt()
        for hook in tuple(self._quit_hooks):
            try:
                hook()
            except Exception:  # a hook that fails must not strand the process
                log.exception("a quit hook failed")
        if self.orb is not None:
            self.orb.hide()
        if self.tray is not None:
            self.tray.hide()
        self.app.quit()


def _turn_finished(turn: asyncio.Future[Answer | None]) -> None:
    """Log what a fire-and-forget turn ended with, since nobody awaits it."""
    if turn.cancelled():
        log.debug("the turn was cancelled")
        return
    failure = turn.exception()
    if failure is not None:  # pragma: no cover - a bug in Session, not a path
        log.error("the turn ended in an unhandled error", exc_info=failure)
