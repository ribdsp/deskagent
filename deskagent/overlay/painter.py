"""Drawing the scene with Qt.

The painter is deliberately dumb: it receives logical coordinates already
localised to one window (see :mod:`deskagent.overlay.scene`) and never converts
anything. That split is what keeps DPI bugs out of the drawing code -- if a
shape is in the wrong place, the fault is in geometry or resolution, not here.

Two visual rules carry meaning rather than decoration:

* An **estimated** position is drawn dashed, an exact one solid. The user can see
  whether deskagent knows where a control is or is only guessing.
* Every stroke gets a soft glow underneath, because the overlay has no control
  over the colours of the application behind it and a bare 2px line disappears
  against a busy waveform.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)

from deskagent.overlay.scene import (
    DrawArrow,
    DrawBadge,
    DrawBox,
    DrawCallout,
    DrawCircle,
    DrawItem,
    DrawSpotlight,
    DrawUnderline,
    Style,
)
from deskagent.overlay.theme import Theme
from deskagent.vision.geometry import Rect

__all__ = ["label_font", "paint_scene"]

_ALIGN_LEFT_TOP_WRAP = (
    int(Qt.AlignmentFlag.AlignLeft) | int(Qt.AlignmentFlag.AlignTop) | int(Qt.TextFlag.TextWordWrap)
)
_ALIGN_CENTER = int(Qt.AlignmentFlag.AlignCenter)

# A ring smaller than this is invisible; a control can legitimately be 4px tall.
MIN_RING_PT = 18.0


def _color(hex_value: str, alpha: int = 255) -> QColor:
    color = QColor(hex_value)
    color.setAlpha(alpha)
    return color


def _qrect(rect: Rect) -> QRectF:
    return QRectF(rect.x, rect.y, rect.width, rect.height)


def label_font(theme: Theme, *, bold: bool = False) -> QFont:
    font = QFont()
    font.setFamilies(list(theme.label_families))
    font.setPointSizeF(theme.label_size_pt)
    font.setBold(bold)
    return font


def _pen(theme: Theme, style: Style, *, width: float | None = None, alpha: int = 255) -> QPen:
    pen = QPen(_color(theme.color_for(style.tone), alpha))
    pen.setWidthF(theme.stroke_pt if width is None else width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    if style.estimated:
        pen.setStyle(Qt.PenStyle.CustomDashLine)
        pen.setDashPattern(list(theme.dash_pattern))
    return pen


def _stroke(painter: QPainter, path: QPainterPath, theme: Theme, style: Style) -> None:
    """Glow pass, then the crisp line on top."""
    if theme.glow_alpha > 0:
        glow = _pen(theme, style, width=theme.stroke_pt + theme.glow_pt, alpha=theme.glow_alpha)
        glow.setStyle(Qt.PenStyle.SolidLine)
        painter.setPen(glow)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
    painter.setPen(_pen(theme, style))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(path)


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------
def _ring_rect(rect: Rect, theme: Theme) -> QRectF:
    grown = rect.inflated(theme.circle_margin_pt)
    width = max(grown.width, MIN_RING_PT)
    height = max(grown.height, MIN_RING_PT)
    center = rect.center
    return QRectF(center.x - width / 2, center.y - height / 2, width, height)


def _paint_circle(painter: QPainter, item: DrawCircle, theme: Theme) -> None:
    path = QPainterPath()
    path.addEllipse(_ring_rect(item.rect, theme))
    _stroke(painter, path, theme, item.style)
    _paint_label(painter, item.label, item.rect, theme, item.style)


def _paint_box(painter: QPainter, item: DrawBox, theme: Theme) -> None:
    path = QPainterPath()
    radius = theme.callout_radius_pt
    path.addRoundedRect(_qrect(item.rect.inflated(theme.stroke_pt)), radius, radius)
    _stroke(painter, path, theme, item.style)
    _paint_label(painter, item.label, item.rect, theme, item.style)


def _paint_underline(painter: QPainter, item: DrawUnderline, theme: Theme) -> None:
    y = item.rect.bottom + theme.underline_offset_pt
    path = QPainterPath(QPointF(item.rect.left, y))
    path.lineTo(QPointF(item.rect.right, y))
    _stroke(painter, path, theme, item.style)
    _paint_label(painter, item.label, item.rect, theme, item.style)


def _paint_arrow(painter: QPainter, item: DrawArrow, theme: Theme) -> None:
    start = QPointF(item.start.x, item.start.y)
    end = QPointF(item.end.x, item.end.y)
    line = QPainterPath(start)
    # A slight curve reads as "move this there" where a straight line reads as a
    # divider, and it also keeps the shaft off whatever sits between the two.
    dx, dy = end.x() - start.x(), end.y() - start.y()
    control = QPointF((start.x() + end.x()) / 2 - dy * 0.12, (start.y() + end.y()) / 2 + dx * 0.12)
    line.quadTo(control, end)
    _stroke(painter, line, theme, item.style)

    head = _arrow_head(control, end, theme.arrow_head_pt)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(_color(theme.color_for(item.style.tone))))
    painter.drawPolygon(head)

    if item.label:
        anchor = Rect.from_center(item.end, 1.0, 1.0)
        _paint_label(painter, item.label, anchor, theme, item.style)


def _arrow_head(from_point: QPointF, tip: QPointF, size: float) -> QPolygonF:
    dx, dy = tip.x() - from_point.x(), tip.y() - from_point.y()
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / length, dy / length
    base = QPointF(tip.x() - ux * size, tip.y() - uy * size)
    half = size * 0.42
    return QPolygonF(
        [
            tip,
            QPointF(base.x() - uy * half, base.y() + ux * half),
            QPointF(base.x() + uy * half, base.y() - ux * half),
        ]
    )


def _paint_badge(painter: QPainter, item: DrawBadge, theme: Theme) -> None:
    diameter = theme.badge_diameter_pt
    # Sits just outside the top-left corner, where controls rarely have content.
    center = QPointF(item.rect.left - diameter * 0.15, item.rect.top - diameter * 0.15)
    circle = QRectF(center.x() - diameter / 2, center.y() - diameter / 2, diameter, diameter)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(_color(theme.color_for(item.style.tone))))
    painter.drawEllipse(circle)

    painter.setPen(QPen(_color(theme.palette.panel)))
    painter.setFont(label_font(theme, bold=True))
    painter.drawText(circle, _ALIGN_CENTER, str(item.number))

    ring = QPainterPath()
    ring.addEllipse(_ring_rect(item.rect, theme))
    _stroke(painter, ring, theme, item.style)
    if item.label:
        _paint_label(painter, item.label, item.rect, theme, item.style)


def _paint_callout(painter: QPainter, item: DrawCallout, theme: Theme, bounds: QRectF) -> None:
    font = label_font(theme)
    metrics = QFontMetricsF(font)
    padding = theme.callout_padding_pt
    limit = QRectF(0, 0, theme.callout_max_width_pt - 2 * padding, 1e6)
    text_rect = metrics.boundingRect(limit, _ALIGN_LEFT_TOP_WRAP, item.text)

    card = QRectF(0, 0, text_rect.width() + 2 * padding, text_rect.height() + 2 * padding)
    target = _qrect(item.rect)
    card.moveCenter(QPointF(target.center().x(), target.top() - theme.callout_gap_pt))
    if card.top() < bounds.top() + 4:
        card.moveTop(target.bottom() + theme.callout_gap_pt)
    _clamp_into(card, bounds)

    leader = QPainterPath(QPointF(card.center().x(), card.center().y()))
    leader.lineTo(target.center())
    painter.setPen(_pen(theme, item.style, width=max(1.0, theme.stroke_pt - 0.5)))
    painter.drawPath(leader)

    painter.setPen(QPen(_color(theme.palette.panel_border), 1.0))
    painter.setBrush(QBrush(_color(theme.palette.panel, theme.callout_alpha)))
    painter.drawRoundedRect(card, theme.callout_radius_pt, theme.callout_radius_pt)

    painter.setPen(QPen(_color(theme.palette.text)))
    painter.setFont(font)
    painter.drawText(
        card.adjusted(padding, padding, -padding, -padding), _ALIGN_LEFT_TOP_WRAP, item.text
    )


def _paint_spotlights(
    painter: QPainter,
    holes: Sequence[Rect],
    theme: Theme,
    bounds: QRectF,
) -> None:
    """One dim layer with a hole per spotlight, so overlaps do not double-darken."""
    path = QPainterPath()
    path.addRect(bounds)
    for hole in holes:
        cut = QPainterPath()
        grown = hole.inflated(theme.spotlight_feather_pt)
        cut.addRoundedRect(_qrect(grown), theme.callout_radius_pt * 2, theme.callout_radius_pt * 2)
        path = path.subtracted(cut)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(_color(theme.palette.shadow, theme.spotlight_dim_alpha)))
    painter.drawPath(path)


def _paint_label(
    painter: QPainter,
    text: str | None,
    anchor: Rect,
    theme: Theme,
    style: Style,
) -> None:
    if not text:
        return
    font = label_font(theme)
    metrics = QFontMetricsF(font)
    padding = theme.callout_padding_pt * 0.6
    width = metrics.horizontalAdvance(text) + 2 * padding
    height = metrics.height() + padding

    chip = QRectF(0, 0, width, height)
    ring = _ring_rect(anchor, theme)
    chip.moveCenter(QPointF(ring.center().x(), ring.top() - height * 0.9))
    if chip.top() < 2:
        chip.moveTop(ring.bottom() + height * 0.4)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(_color(theme.palette.panel, theme.label_alpha)))
    painter.drawRoundedRect(chip, theme.callout_radius_pt, theme.callout_radius_pt)

    painter.setPen(QPen(_color(theme.color_for(style.tone))))
    painter.setFont(font)
    painter.drawText(chip, _ALIGN_CENTER, text)


def _clamp_into(card: QRectF, bounds: QRectF, margin: float = 6.0) -> None:
    if card.right() > bounds.right() - margin:
        card.moveRight(bounds.right() - margin)
    if card.left() < bounds.left() + margin:
        card.moveLeft(bounds.left() + margin)
    if card.bottom() > bounds.bottom() - margin:
        card.moveBottom(bounds.bottom() - margin)
    if card.top() < bounds.top() + margin:
        card.moveTop(bounds.top() + margin)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def paint_scene(
    painter: QPainter,
    items: Sequence[DrawItem],
    *,
    theme: Theme,
    width: float,
    height: float,
) -> None:
    """Draw one window's worth of items, in logical points."""
    bounds = QRectF(0.0, 0.0, width, height)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    holes = [item.hole for item in items if isinstance(item, DrawSpotlight)]
    if holes:
        _paint_spotlights(painter, holes, theme, bounds)

    for item in items:
        painter.save()
        if isinstance(item, DrawCircle):
            _paint_circle(painter, item, theme)
        elif isinstance(item, DrawBox):
            _paint_box(painter, item, theme)
        elif isinstance(item, DrawUnderline):
            _paint_underline(painter, item, theme)
        elif isinstance(item, DrawArrow):
            _paint_arrow(painter, item, theme)
        elif isinstance(item, DrawBadge):
            _paint_badge(painter, item, theme)
        elif isinstance(item, DrawCallout):
            _paint_callout(painter, item, theme, bounds)
        painter.restore()
