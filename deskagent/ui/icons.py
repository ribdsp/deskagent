"""Icons drawn in code rather than shipped as files.

Two reasons, both practical. Freshly downloaded binaries are blocked on this
machine's Smart App Control setup, and generated art scales to any DPI without a
set of @2x/@3x PNGs to keep in sync. The mic glyph here is the same one used by
the orb and the tray, so the two never drift apart.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from deskagent.overlay.theme import Theme, theme_by_name

__all__ = ["app_icon", "paint_mic"]


def paint_mic(painter: QPainter, rect: QRectF, color: QColor, *, stroke: float) -> None:
    """Draw a microphone inside ``rect``.

    The proportions are hand-tuned rather than derived: a mic drawn to scale
    reads as a lollipop at 16px, so the capsule is squatter and the cradle wider
    than life.
    """
    pen = QPen(color, stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)

    capsule_w = rect.width() * 0.34
    capsule_h = rect.height() * 0.46
    capsule = QRectF(
        rect.center().x() - capsule_w / 2.0,
        rect.top() + rect.height() * 0.10,
        capsule_w,
        capsule_h,
    )

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(capsule, capsule_w / 2.0, capsule_w / 2.0)

    cradle_w = rect.width() * 0.62
    cradle_h = rect.height() * 0.52
    cradle = QRectF(
        rect.center().x() - cradle_w / 2.0,
        capsule.center().y() - cradle_h * 0.25,
        cradle_w,
        cradle_h,
    )
    path = QPainterPath()
    # 200 deg to 340 deg: the open cradle under the capsule, drawn as an arc so
    # the stroke weight matches the base line below it.
    path.arcMoveTo(cradle, 200.0)
    path.arcTo(cradle, 200.0, 140.0)

    stem_top = cradle.bottom() - cradle_h * 0.06
    stem_bottom = rect.bottom() - rect.height() * 0.10
    path.moveTo(QPointF(rect.center().x(), stem_top))
    path.lineTo(QPointF(rect.center().x(), stem_bottom))

    base_w = rect.width() * 0.34
    path.moveTo(QPointF(rect.center().x() - base_w / 2.0, stem_bottom))
    path.lineTo(QPointF(rect.center().x() + base_w / 2.0, stem_bottom))

    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(pen)
    painter.drawPath(path)


def app_icon(theme: str | Theme = "graphite", size: int = 64) -> QIcon:
    """The tray / window icon: the mic glyph in the signal colour, no backdrop.

    No panel behind it on purpose -- amber on transparent stays legible on a light
    and a dark taskbar, while a graphite tile disappears into a dark one.
    """
    resolved = theme if isinstance(theme, Theme) else theme_by_name(theme)
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))

    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        inset = size * 0.16
        paint_mic(
            painter,
            QRectF(inset, inset, size - 2 * inset, size - 2 * inset),
            QColor(resolved.palette.signal),
            stroke=max(1.0, size * 0.075),
        )
    finally:
        painter.end()
    return QIcon(pixmap)
