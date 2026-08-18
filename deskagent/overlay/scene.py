"""Turning shapes into per-screen drawing instructions.

This is the bridge between the model's intent (:mod:`deskagent.overlay.shapes`)
and the painter, and it is where the annotation either lands on the right pixel
or does not. Three things happen, in this order:

1. **Resolve.** Each target becomes a physical desktop rect, via a resolver that
   knows about the accessibility tree, OCR and the capture geometry.
2. **Split.** A shape is emitted once per screen it touches, because each monitor
   has its own overlay window and its own scale factor.
3. **Localise.** Physical rects become logical points relative to that window's
   top-left, which is the only coordinate space the painter understands.

Everything here is pure -- no Qt, no OS calls -- so the 125% and multi-monitor
cases can be asserted on any machine.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from deskagent.overlay.shapes import (
    Arrow,
    Callout,
    Circle,
    Shape,
    Spotlight,
    StepBadge,
    Target,
    Tone,
    Underline,
)
from deskagent.vision.geometry import CaptureGeometry, DesktopGeometry, Point, Rect, ScreenGeometry

__all__ = [
    "DrawArrow",
    "DrawBadge",
    "DrawBox",
    "DrawCallout",
    "DrawCircle",
    "DrawItem",
    "DrawSpotlight",
    "DrawUnderline",
    "NormResolver",
    "Resolved",
    "Scene",
    "Style",
    "TargetResolver",
    "build_scene",
]

# A point target has no extent, so one is invented. 72 physical pixels is about
# the size of a toolbar button at 100% scaling: big enough to be visible, small
# enough that it does not swallow its neighbours.
POINT_EXTENT_PX = 72.0


@dataclass(frozen=True, slots=True)
class Resolved:
    """Where a target actually is, and how much that position can be trusted."""

    rect: Rect
    estimated: bool
    source: str = ""

    @property
    def center(self) -> Point:
        return self.rect.center


class TargetResolver(Protocol):
    """Turns a target into physical desktop pixels.

    Implemented by :class:`NormResolver` here and by the grounding layer once
    OCR and the accessibility tree are available.
    """

    def resolve(self, target: Target) -> Resolved | None: ...


@dataclass(frozen=True, slots=True)
class NormResolver:
    """Resolves the model's own estimates against one capture.

    Handles ``norm_point`` and ``norm_rect`` only. ``text`` and ``ui_id`` return
    ``None`` here, which the scene reports as unresolved rather than guessing --
    the whole point of those target types is that they are not guesses.
    """

    capture: CaptureGeometry
    point_extent_px: float = POINT_EXTENT_PX

    def resolve(self, target: Target) -> Resolved | None:
        # Compared inline rather than through a local: the tag is what narrows the
        # union, and a type checker loses that the moment it is copied to a name.
        if target.type == "norm_point":
            center = self.capture.norm_to_physical(target.x, target.y)
            extent = self.point_extent_px
            return Resolved(
                Rect.from_center(center, extent, extent), estimated=True, source="norm_point"
            )
        if target.type == "norm_rect":
            rect = self.capture.norm_rect_to_physical(
                Rect(target.x, target.y, target.w, target.h),
            )
            return Resolved(rect, estimated=True, source="norm_rect")
        return None


# ---------------------------------------------------------------------------
# Draw items -- logical points, relative to one overlay window
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Style:
    tone: Tone = "signal"
    estimated: bool = False
    ttl_ms: int = 9000


@dataclass(frozen=True, slots=True)
class DrawCircle:
    rect: Rect
    label: str | None
    style: Style


@dataclass(frozen=True, slots=True)
class DrawBox:
    rect: Rect
    label: str | None
    style: Style


@dataclass(frozen=True, slots=True)
class DrawUnderline:
    rect: Rect
    label: str | None
    style: Style


@dataclass(frozen=True, slots=True)
class DrawArrow:
    start: Point
    end: Point
    label: str | None
    style: Style


@dataclass(frozen=True, slots=True)
class DrawCallout:
    rect: Rect
    text: str
    style: Style


@dataclass(frozen=True, slots=True)
class DrawSpotlight:
    """``hole`` is the part that stays bright; everything else is dimmed."""

    hole: Rect
    style: Style


@dataclass(frozen=True, slots=True)
class DrawBadge:
    rect: Rect
    number: int
    label: str | None
    style: Style


DrawItem = (
    DrawCircle | DrawBox | DrawUnderline | DrawArrow | DrawCallout | DrawSpotlight | DrawBadge
)


@dataclass(frozen=True, slots=True)
class Scene:
    """What each overlay window should draw, plus what could not be placed."""

    by_screen: dict[int, tuple[DrawItem, ...]] = field(default_factory=dict)
    unresolved: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not any(self.by_screen.values())

    @property
    def item_count(self) -> int:
        return sum(len(items) for items in self.by_screen.values())

    def items_for(self, screen_index: int) -> tuple[DrawItem, ...]:
        return self.by_screen.get(screen_index, ())

    @property
    def max_ttl_ms(self) -> int:
        """Longest-lived item, which is when the overlay may clear itself."""
        return max(
            (item.style.ttl_ms for items in self.by_screen.values() for item in items),
            default=0,
        )


def _describe(target: Target) -> str:
    if target.type == "text":
        return f"text {target.query!r}"
    if target.type == "ui_id":
        return f"ui element {target.id!r}"
    if target.type == "norm_point":
        return f"point ({target.x:.2f}, {target.y:.2f})"
    return f"area ({target.x:.2f}, {target.y:.2f}, {target.w:.2f}, {target.h:.2f})"


def _resolve_all(
    shape: Shape,
    resolver: TargetResolver,
    unresolved: list[str],
) -> tuple[Resolved, ...] | None:
    """Resolve every target of one shape, or report why it cannot be drawn.

    Partial success is refused on purpose: half an arrow points somewhere the
    model never meant.
    """
    found: list[Resolved] = []
    for target in shape.targets():
        resolved = resolver.resolve(target)
        if resolved is None or resolved.rect.is_empty:
            unresolved.append(f"{shape.type}: could not find {_describe(target)} on screen")
            return None
        found.append(resolved)
    return tuple(found)


def _bounds(items: Sequence[Resolved]) -> Rect:
    left = min(r.rect.left for r in items)
    top = min(r.rect.top for r in items)
    right = max(r.rect.right for r in items)
    bottom = max(r.rect.bottom for r in items)
    return Rect.from_ltrb(left, top, right, bottom)


def build_scene(
    shapes: Iterable[Shape],
    *,
    resolver: TargetResolver,
    desktop: DesktopGeometry,
    default_ttl_ms: int = 9000,
) -> Scene:
    """Resolve ``shapes`` and lay them out per overlay window.

    Shapes that cannot be resolved are collected in :attr:`Scene.unresolved`
    instead of being drawn at a guessed position. The agent hands that list back
    to the model so it can explain the answer in words -- a wrong circle is worse
    than no circle, because the user trusts the circle.
    """
    by_screen: dict[int, list[DrawItem]] = {screen.index: [] for screen in desktop.screens}
    unresolved: list[str] = []

    for shape in shapes:
        resolved = _resolve_all(shape, resolver, unresolved)
        if resolved is None:
            continue

        style = Style(
            tone=shape.tone,
            estimated=any(r.estimated for r in resolved),
            ttl_ms=shape.ttl_ms if shape.ttl_ms is not None else default_ttl_ms,
        )
        physical = _bounds(resolved)

        # A spotlight dims the whole desktop, so every window draws it; anything
        # else is only drawn by the screens it actually touches.
        if isinstance(shape, Spotlight):
            for screen in desktop.screens:
                local = _to_local(screen, physical)
                by_screen[screen.index].append(DrawSpotlight(local, style))
            continue

        touched = desktop.screens_intersecting(physical) or (
            desktop.screen_for_physical(physical.center),
        )
        for screen in touched:
            local = _to_local(screen, physical)
            if isinstance(shape, Arrow):
                start = _to_local_point(screen, resolved[0].center)
                end = _to_local_point(screen, resolved[1].center)
                by_screen[screen.index].append(DrawArrow(start, end, shape.label, style))
            elif isinstance(shape, Circle):
                by_screen[screen.index].append(DrawCircle(local, shape.label, style))
            elif isinstance(shape, Underline):
                by_screen[screen.index].append(DrawUnderline(local, shape.label, style))
            elif isinstance(shape, Callout):
                by_screen[screen.index].append(DrawCallout(local, shape.text, style))
            elif isinstance(shape, StepBadge):
                by_screen[screen.index].append(
                    DrawBadge(local, shape.number, shape.label, style),
                )
            else:  # Box, and anything added later that is rectangular
                by_screen[screen.index].append(DrawBox(local, shape.label, style))

    return Scene(
        {index: tuple(items) for index, items in by_screen.items()},
        tuple(unresolved),
    )


def _to_local(screen: ScreenGeometry, physical: Rect) -> Rect:
    """Physical desktop rect -> logical rect inside that screen's window."""
    logical = screen.physical_rect_to_logical(physical)
    return logical.translated(-screen.logical.x, -screen.logical.y)


def _to_local_point(screen: ScreenGeometry, physical: Point) -> Point:
    logical = screen.physical_to_logical(physical)
    return logical.translated(-screen.logical.x, -screen.logical.y)
