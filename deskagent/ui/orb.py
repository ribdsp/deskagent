"""The floating orb: press to talk, drag to move, and a readable state at a glance.

Why an always-on-top disc rather than a normal window: deskagent is used *while*
another application has focus, so its control surface has to be visible without
being a window you switch to. The orb is the one part of deskagent that is
deliberately **not** click-through -- it is the button.

Interaction, in full:

hold
    Press and hold to talk; releasing ends the utterance. This is the default and
    the one that cannot misfire.
tap
    A press shorter than :data:`TAP_MS` latches listening on, and the next tap
    ends it. Useful for a long question, or when you need both hands.
drag
    Moving more than :data:`DRAG_PX` while pressed moves the orb instead of
    starting a turn, and the move is reported so the position can be remembered.
right-click
    Asks for the menu; what is in that menu is the application's business, not
    the orb's.

The colours are the ones stated in the design direction: amber while listening,
cyan while speaking. Nothing else in deskagent uses those two colours, so a
glance at the orb is unambiguous.
"""

from __future__ import annotations

import logging
import math
from enum import Enum

from PySide6.QtCore import QElapsedTimer, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from deskagent.overlay.theme import Theme, theme_by_name
from deskagent.ui.icons import paint_mic

__all__ = ["DRAG_PX", "TAP_MS", "Orb", "OrbState", "default_position"]

log = logging.getLogger(__name__)

# A press shorter than this latches listening instead of ending it with the
# release. Long enough not to trigger on a deliberate hold, short enough that a
# tap feels like a tap.
TAP_MS = 250
# Movement past this many pixels while pressed means "drag", not "talk".
DRAG_PX = 4
# Frame interval for the pulse and the thinking sweep. 20fps is plenty for a
# 56px disc and keeps the orb off the CPU profile.
_FRAME_MS = 50
# Screen margin used when the orb has never been positioned.
_EDGE_MARGIN = 28


class OrbState(Enum):
    """What deskagent is doing, as far as the user needs to know."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    DISABLED = "disabled"


def default_position(available: QRect, size: QSize) -> QPoint:
    """Bottom-right of the work area, inside the taskbar."""
    return QPoint(
        available.right() - size.width() - _EDGE_MARGIN,
        available.bottom() - size.height() - _EDGE_MARGIN,
    )


class Orb(QWidget):
    """A draggable, always-on-top push-to-talk button."""

    talk_started = Signal()
    talk_finished = Signal()
    menu_requested = Signal(QPoint)
    moved = Signal(int, int)

    def __init__(
        self,
        *,
        theme: str | Theme = "graphite",
        size_px: int = 56,
        opacity: float = 0.92,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            parent,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self._theme = theme if isinstance(theme, Theme) else theme_by_name(theme)
        self._state = OrbState.IDLE
        self._level = 0.0
        self._phase = 0.0
        self._talking = False
        self._latched = False
        self._press_global: QPoint | None = None
        self._press_origin: QPoint | None = None
        self._dragging = False
        self._press_clock = QElapsedTimer()

        # The halo needs room outside the disc, so the window is larger than the
        # visible orb and the extra is transparent.
        self._halo = max(4.0, size_px * 0.18)
        extent = int(size_px + 2 * self._halo)

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setWindowTitle("deskagent")
        self.setWindowOpacity(opacity)
        self.setFixedSize(extent, extent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Hold to talk  ·  tap to latch  ·  drag to move")

        self._animation = QTimer(self)
        self._animation.setInterval(_FRAME_MS)
        self._animation.timeout.connect(self._advance)

    # -- state --------------------------------------------------------------
    @property
    def state(self) -> OrbState:
        return self._state

    def set_state(self, state: OrbState) -> None:
        if state is self._state:
            return
        self._state = state
        if state is not OrbState.LISTENING:
            self._level = 0.0
        if state in (OrbState.IDLE, OrbState.DISABLED):
            self._animation.stop()
            self._phase = 0.0
        elif not self._animation.isActive():
            self._animation.start()
        self.update()

    def set_level(self, level: float) -> None:
        """Report input loudness (0-1) so the halo tracks the voice."""
        self._level = min(1.0, max(0.0, level))
        if self._state is OrbState.LISTENING:
            self.update()

    @property
    def is_talking(self) -> bool:
        return self._talking

    def place(self, position: tuple[int, int] | None) -> None:
        """Move to a remembered position, or to the default corner."""
        if position is not None:
            self.move(QPoint(int(position[0]), int(position[1])))
            return
        screen = self.screen()
        if screen is not None:
            self.move(default_position(screen.availableGeometry(), self.size()))

    # -- talking ------------------------------------------------------------
    def _begin_talk(self) -> None:
        if self._talking:
            return
        self._talking = True
        self.set_state(OrbState.LISTENING)
        self.talk_started.emit()

    def _end_talk(self) -> None:
        if not self._talking:
            return
        self._talking = False
        self._latched = False
        self.talk_finished.emit()

    def stop_talking(self) -> None:
        """End a latched turn from outside -- a hotkey, or a cancel."""
        self._end_talk()

    # -- input --------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:  # Qt override
        if event.button() == Qt.MouseButton.RightButton:
            self.menu_requested.emit(event.globalPosition().toPoint())
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return

        self._press_global = event.globalPosition().toPoint()
        self._press_origin = self.pos()
        self._dragging = False
        self._press_clock.restart()
        if self._latched:
            # A press while latched is the "stop" tap; do not start a new turn.
            self._end_talk()
        else:
            self._begin_talk()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # Qt override
        if self._press_global is None or self._press_origin is None:
            event.ignore()
            return
        delta = event.globalPosition().toPoint() - self._press_global
        if not self._dragging and max(abs(delta.x()), abs(delta.y())) <= DRAG_PX:
            event.accept()
            return
        if not self._dragging:
            self._dragging = True
            # The press turned out to be a grab, so the turn it started never
            # happened. Ending it here keeps a drag from recording silence.
            self._end_talk()
            self.set_state(OrbState.IDLE)
        self.move(self._press_origin + delta)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # Qt override
        if event.button() != Qt.MouseButton.LeftButton or self._press_global is None:
            event.ignore()
            return

        was_dragging = self._dragging
        held_ms = self._press_clock.elapsed()
        self._press_global = None
        self._press_origin = None
        self._dragging = False

        if was_dragging:
            position = self.pos()
            self.moved.emit(position.x(), position.y())
        elif self._talking and held_ms < TAP_MS:
            self._latched = True  # tap: keep listening until the next tap
        else:
            self._end_talk()
        event.accept()

    # -- painting -----------------------------------------------------------
    def _advance(self) -> None:
        self._phase = (self._phase + _FRAME_MS / 1000.0) % 60.0
        self.update()

    def _accent(self) -> QColor:
        palette = self._theme.palette
        if self._state is OrbState.LISTENING:
            return QColor(palette.signal)
        if self._state is OrbState.SPEAKING:
            return QColor(palette.speak)
        if self._state is OrbState.THINKING:
            return QColor(palette.signal)
        if self._state is OrbState.DISABLED:
            return QColor(palette.panel_border)
        return QColor(palette.text_muted)

    def paintEvent(self, _event: QPaintEvent) -> None:  # Qt override
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            disc = QRectF(
                self._halo,
                self._halo,
                self.width() - 2 * self._halo,
                self.height() - 2 * self._halo,
            )
            accent = self._accent()
            if self._state is OrbState.LISTENING:
                self._paint_halo(painter, disc, accent)
            self._paint_disc(painter, disc, accent)
            if self._state is OrbState.THINKING:
                self._paint_sweep(painter, disc, accent)
            if self._state is OrbState.SPEAKING:
                self._paint_bars(painter, disc, accent)
            else:
                self._paint_glyph(painter, disc, accent)
        finally:
            painter.end()

    def _paint_halo(self, painter: QPainter, disc: QRectF, accent: QColor) -> None:
        # Breathes on its own, and swells with the voice when a level is fed in.
        breath = 0.5 + 0.5 * math.sin(self._phase * 2.4)
        reach = self._halo * (0.35 + 0.45 * breath + 0.9 * self._level)
        for step in (1.0, 0.6, 0.3):
            colour = QColor(accent)
            colour.setAlpha(int(38 * step))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colour)
            painter.drawEllipse(
                disc.adjusted(-reach * step, -reach * step, reach * step, reach * step)
            )

    def _paint_disc(self, painter: QPainter, disc: QRectF, accent: QColor) -> None:
        palette = self._theme.palette
        # Three faint rings stand in for a drop shadow: a real blur would cost a
        # pixmap pass every frame for something this small.
        for step, alpha in ((2.0, 26), (1.0, 34)):
            shade = QColor(palette.shadow)
            shade.setAlpha(alpha)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(shade)
            painter.drawEllipse(disc.adjusted(-step, -step + 1.0, step, step + 1.0))

        painter.setBrush(QColor(palette.panel))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(disc)

        ring = QColor(accent)
        if self._state is OrbState.IDLE:
            ring.setAlpha(150)
        width = self._theme.stroke_pt
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(ring, width))
        painter.drawEllipse(disc.adjusted(width / 2.0, width / 2.0, -width / 2.0, -width / 2.0))

    def _paint_sweep(self, painter: QPainter, disc: QRectF, accent: QColor) -> None:
        span = 90
        start = int(-self._phase * 300.0) % 360
        pen = QPen(
            accent, self._theme.stroke_pt + 0.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        inset = self._theme.stroke_pt / 2.0
        painter.drawArc(disc.adjusted(inset, inset, -inset, -inset), start * 16, span * 16)

    def _paint_glyph(self, painter: QPainter, disc: QRectF, accent: QColor) -> None:
        colour = accent if self._state is OrbState.LISTENING else QColor(self._theme.palette.text)
        if self._state is OrbState.DISABLED:
            colour = QColor(self._theme.palette.text_muted)
        inset = disc.width() * 0.28
        paint_mic(
            painter,
            disc.adjusted(inset, inset, -inset, -inset),
            colour,
            stroke=max(1.2, disc.width() * 0.045),
        )
        if self._state is not OrbState.DISABLED:
            return
        # A slash, so "off" is not merely a duller shade of "on".
        slash = QPen(QColor(self._theme.palette.warn), self._theme.stroke_pt)
        painter.setPen(slash)
        margin = disc.width() * 0.26
        painter.drawLine(
            QPointF(disc.left() + margin, disc.bottom() - margin),
            QPointF(disc.right() - margin, disc.top() + margin),
        )

    def _paint_bars(self, painter: QPainter, disc: QRectF, accent: QColor) -> None:
        count = 3
        bar_w = disc.width() * 0.09
        gap = bar_w * 0.9
        total = count * bar_w + (count - 1) * gap
        left = disc.center().x() - total / 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        for index in range(count):
            wobble = 0.5 + 0.5 * math.sin(self._phase * 6.0 + index * 1.7)
            height = disc.height() * (0.16 + 0.30 * wobble)
            bar = QRectF(
                left + index * (bar_w + gap),
                disc.center().y() - height / 2.0,
                bar_w,
                height,
            )
            painter.drawRoundedRect(bar, bar_w / 2.0, bar_w / 2.0)
