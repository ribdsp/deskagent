"""The only place in deskagent where coordinates are converted.

Four coordinate spaces exist, and mixing them up is the single most likely way
for an annotation to land 25% away from the button it was meant to circle:

``physical``
    True desktop pixels across all monitors. Origin is the primary monitor's
    top-left, so a monitor placed to the left has **negative** x. This is what
    ``mss`` and the DPI-aware Win32 APIs speak.
``logical``
    Points that Qt uses for widget geometry. Under per-monitor DPI each screen
    has its own ratio, so this is *not* a single global division -- it is an
    offset plus a per-screen divide.
``image``
    Pixels inside a captured (and usually downscaled) screenshot.
``norm``
    ``0.0-1.0`` relative to the captured image. The model only ever emits this,
    because it is the one space that survives resizing.

Everything here is pure: no Qt, no mss, no OS calls. That is what makes the
125%-scaling cases testable on any machine.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

__all__ = [
    "CaptureGeometry",
    "DesktopGeometry",
    "Point",
    "Rect",
    "ScreenGeometry",
    "clamp",
    "fit_within",
    "nearest_rect",
    "rect_distance",
]


def clamp(value: float, low: float, high: float) -> float:
    """Constrain ``value`` to ``[low, high]``."""
    if low > high:
        raise ValueError(f"empty range: low={low} high={high}")
    return max(low, min(high, value))


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float

    def translated(self, dx: float, dy: float) -> Point:
        return Point(self.x + dx, self.y + dy)

    def scaled(self, fx: float, fy: float | None = None) -> Point:
        return Point(self.x * fx, self.y * (fx if fy is None else fy))

    def rounded(self) -> Point:
        return Point(round(self.x), round(self.y))

    def distance_to(self, other: Point) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True, slots=True)
class Rect:
    """An axis-aligned rectangle. ``x``/``y`` may be negative (multi-monitor)."""

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        if self.width < 0 or self.height < 0:
            raise ValueError(f"rect cannot have negative size: {self!r}")

    # -- construction -------------------------------------------------------
    @classmethod
    def from_ltrb(cls, left: float, top: float, right: float, bottom: float) -> Rect:
        return cls(left, top, right - left, bottom - top)

    @classmethod
    def from_center(cls, center: Point, width: float, height: float) -> Rect:
        return cls(center.x - width / 2, center.y - height / 2, width, height)

    # -- derived values -----------------------------------------------------
    @property
    def left(self) -> float:
        return self.x

    @property
    def top(self) -> float:
        return self.y

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def center(self) -> Point:
        return Point(self.x + self.width / 2, self.y + self.height / 2)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def long_edge(self) -> float:
        return max(self.width, self.height)

    @property
    def is_empty(self) -> bool:
        return self.width <= 0 or self.height <= 0

    # -- transforms (all return new rects) ----------------------------------
    def translated(self, dx: float, dy: float) -> Rect:
        return replace(self, x=self.x + dx, y=self.y + dy)

    def scaled(self, fx: float, fy: float | None = None) -> Rect:
        sy = fx if fy is None else fy
        return Rect(self.x * fx, self.y * sy, self.width * fx, self.height * sy)

    def inflated(self, dx: float, dy: float | None = None) -> Rect:
        dy = dx if dy is None else dy
        return Rect(
            self.x - dx,
            self.y - dy,
            max(0.0, self.width + 2 * dx),
            max(0.0, self.height + 2 * dy),
        )

    def rounded(self) -> Rect:
        """Round to whole pixels without letting the rect collapse to nothing."""
        left = round(self.x)
        top = round(self.y)
        right = round(self.x + self.width)
        bottom = round(self.y + self.height)
        return Rect.from_ltrb(left, top, max(right, left + 1), max(bottom, top + 1))

    def contains(self, point: Point) -> bool:
        return self.x <= point.x < self.right and self.y <= point.y < self.bottom

    def intersection(self, other: Rect) -> Rect:
        left = max(self.left, other.left)
        top = max(self.top, other.top)
        right = min(self.right, other.right)
        bottom = min(self.bottom, other.bottom)
        if right <= left or bottom <= top:
            return Rect(left, top, 0.0, 0.0)
        return Rect.from_ltrb(left, top, right, bottom)

    def intersects(self, other: Rect) -> bool:
        return not self.intersection(other).is_empty

    def clamped_to(self, bounds: Rect) -> Rect:
        """Shrink to fit inside ``bounds``; returns an empty rect if disjoint."""
        return self.intersection(bounds)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.width, self.height)

    def as_int_tuple(self) -> tuple[int, int, int, int]:
        r = self.rounded()
        return (int(r.x), int(r.y), int(r.width), int(r.height))


def fit_within(width: int, height: int, max_long_edge: int) -> tuple[int, int]:
    """Scale ``width``x``height`` down so its long edge is at most the limit.

    Never upscales, never returns a zero dimension, and preserves aspect ratio
    as closely as integer pixels allow.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size: {width}x{height}")
    if max_long_edge <= 0:
        raise ValueError(f"max_long_edge must be positive, got {max_long_edge}")

    long_edge = max(width, height)
    if long_edge <= max_long_edge:
        return (width, height)
    factor = max_long_edge / long_edge
    return (max(1, round(width * factor)), max(1, round(height * factor)))


def rect_distance(rect: Rect, point: Point) -> float:
    """Euclidean distance from ``point`` to ``rect``; 0 when inside."""
    dx = max(rect.left - point.x, 0.0, point.x - rect.right)
    dy = max(rect.top - point.y, 0.0, point.y - rect.bottom)
    return math.hypot(dx, dy)


def nearest_rect(
    point: Point,
    rects: Sequence[Rect],
    max_distance: float | None = None,
) -> int | None:
    """Index of the rect nearest to ``point``, or ``None`` if none is close enough.

    Ties are broken by the smaller rect, which is what makes snapping prefer a
    button over the panel that contains it.
    """
    best: int | None = None
    best_key: tuple[float, float] | None = None
    for index, rect in enumerate(rects):
        if rect.is_empty:
            continue
        distance = rect_distance(rect, point)
        if max_distance is not None and distance > max_distance:
            continue
        key = (distance, rect.area)
        if best_key is None or key < best_key:
            best, best_key = index, key
    return best


@dataclass(frozen=True, slots=True)
class CaptureGeometry:
    """Ties one screenshot back to the physical pixels it came from.

    Stored alongside every capture so an annotation can be placed months later
    in the conversation without re-deriving where the image came from.
    """

    source: Rect
    image_width: int
    image_height: int
    monitor_index: int = 0

    def __post_init__(self) -> None:
        if self.source.is_empty:
            raise ValueError("capture source rect is empty")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError(f"invalid image size: {self.image_width}x{self.image_height}")

    @classmethod
    def for_source(
        cls,
        source: Rect,
        max_long_edge: int,
        monitor_index: int = 0,
    ) -> CaptureGeometry:
        """Geometry for capturing ``source`` downscaled to ``max_long_edge``."""
        rect = source.rounded()
        width, height = fit_within(int(rect.width), int(rect.height), max_long_edge)
        return cls(rect, width, height, monitor_index)

    @property
    def scale_x(self) -> float:
        """Image pixels per physical pixel, horizontally."""
        return self.image_width / self.source.width

    @property
    def scale_y(self) -> float:
        return self.image_height / self.source.height

    @property
    def is_uniform(self) -> bool:
        """True when the downscale preserved aspect ratio within a pixel."""
        return math.isclose(self.scale_x, self.scale_y, rel_tol=2e-3)

    # -- image pixels <-> physical -----------------------------------------
    def image_to_physical(self, point: Point) -> Point:
        return Point(
            self.source.x + point.x / self.scale_x,
            self.source.y + point.y / self.scale_y,
        )

    def physical_to_image(self, point: Point) -> Point:
        return Point(
            (point.x - self.source.x) * self.scale_x,
            (point.y - self.source.y) * self.scale_y,
        )

    def image_rect_to_physical(self, rect: Rect) -> Rect:
        return Rect(
            self.source.x + rect.x / self.scale_x,
            self.source.y + rect.y / self.scale_y,
            rect.width / self.scale_x,
            rect.height / self.scale_y,
        )

    def physical_rect_to_image(self, rect: Rect) -> Rect:
        return Rect(
            (rect.x - self.source.x) * self.scale_x,
            (rect.y - self.source.y) * self.scale_y,
            rect.width * self.scale_x,
            rect.height * self.scale_y,
        )

    # -- normalised <-> physical -------------------------------------------
    def norm_to_physical(self, nx: float, ny: float) -> Point:
        """Convert a model-supplied ``0-1`` point to physical desktop pixels.

        Values slightly outside ``0-1`` are clamped: models routinely emit
        ``1.02`` for something at the right edge, and refusing that would lose a
        usable answer.
        """
        return Point(
            self.source.x + clamp(nx, 0.0, 1.0) * self.source.width,
            self.source.y + clamp(ny, 0.0, 1.0) * self.source.height,
        )

    def physical_to_norm(self, point: Point) -> Point:
        return Point(
            (point.x - self.source.x) / self.source.width,
            (point.y - self.source.y) / self.source.height,
        )

    def norm_rect_to_physical(self, rect: Rect) -> Rect:
        left = clamp(rect.left, 0.0, 1.0)
        top = clamp(rect.top, 0.0, 1.0)
        right = clamp(rect.right, 0.0, 1.0)
        bottom = clamp(rect.bottom, 0.0, 1.0)
        return Rect.from_ltrb(
            self.source.x + left * self.source.width,
            self.source.y + top * self.source.height,
            self.source.x + right * self.source.width,
            self.source.y + bottom * self.source.height,
        )

    def physical_rect_to_norm(self, rect: Rect) -> Rect:
        return Rect(
            (rect.x - self.source.x) / self.source.width,
            (rect.y - self.source.y) / self.source.height,
            rect.width / self.source.width,
            rect.height / self.source.height,
        )


@dataclass(frozen=True, slots=True)
class ScreenGeometry:
    """One monitor, described in both physical pixels and Qt logical points."""

    index: int
    physical: Rect
    logical: Rect
    device_pixel_ratio: float = 1.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.device_pixel_ratio <= 0:
            raise ValueError(f"device_pixel_ratio must be positive: {self.device_pixel_ratio}")
        if self.physical.is_empty or self.logical.is_empty:
            raise ValueError(f"screen {self.index} has an empty rect")

    @classmethod
    def from_physical(
        cls,
        index: int,
        physical: Rect,
        device_pixel_ratio: float,
        logical_origin: Point | None = None,
        name: str = "",
    ) -> ScreenGeometry:
        """Derive the logical rect by dividing the physical size by the ratio.

        ``logical_origin`` defaults to the physical origin divided by the ratio,
        which is what Qt reports for a single-monitor setup. Pass it explicitly
        for mixed-DPI desktops, where Qt lays screens out side by side in
        logical space rather than scaling each origin.
        """
        if device_pixel_ratio <= 0:
            raise ValueError(f"device_pixel_ratio must be positive: {device_pixel_ratio}")
        origin = (
            logical_origin
            if logical_origin is not None
            else Point(physical.x / device_pixel_ratio, physical.y / device_pixel_ratio)
        )
        logical = Rect(
            origin.x,
            origin.y,
            physical.width / device_pixel_ratio,
            physical.height / device_pixel_ratio,
        )
        return cls(index, physical, logical, device_pixel_ratio, name)

    def contains_physical(self, point: Point) -> bool:
        return self.physical.contains(point)

    def physical_to_logical(self, point: Point) -> Point:
        return Point(
            self.logical.x + (point.x - self.physical.x) / self.device_pixel_ratio,
            self.logical.y + (point.y - self.physical.y) / self.device_pixel_ratio,
        )

    def logical_to_physical(self, point: Point) -> Point:
        return Point(
            self.physical.x + (point.x - self.logical.x) * self.device_pixel_ratio,
            self.physical.y + (point.y - self.logical.y) * self.device_pixel_ratio,
        )

    def physical_rect_to_logical(self, rect: Rect) -> Rect:
        origin = self.physical_to_logical(Point(rect.x, rect.y))
        return Rect(
            origin.x,
            origin.y,
            rect.width / self.device_pixel_ratio,
            rect.height / self.device_pixel_ratio,
        )

    def logical_rect_to_physical(self, rect: Rect) -> Rect:
        origin = self.logical_to_physical(Point(rect.x, rect.y))
        return Rect(
            origin.x,
            origin.y,
            rect.width * self.device_pixel_ratio,
            rect.height * self.device_pixel_ratio,
        )


@dataclass(frozen=True, slots=True)
class DesktopGeometry:
    """All monitors, with the per-screen lookup that DPI correctness needs."""

    screens: tuple[ScreenGeometry, ...]
    primary_index: int = 0

    def __post_init__(self) -> None:
        if not self.screens:
            raise ValueError("a desktop needs at least one screen")
        if not any(s.index == self.primary_index for s in self.screens):
            raise ValueError(f"no screen has index {self.primary_index}")

    @classmethod
    def single(cls, physical: Rect, device_pixel_ratio: float = 1.0) -> DesktopGeometry:
        return cls((ScreenGeometry.from_physical(0, physical, device_pixel_ratio),))

    @classmethod
    def from_screens(cls, screens: Iterable[ScreenGeometry], primary_index: int = 0):
        return cls(tuple(screens), primary_index)

    @property
    def primary(self) -> ScreenGeometry:
        return self.screen_at(self.primary_index)

    @property
    def bounding_physical(self) -> Rect:
        left = min(s.physical.left for s in self.screens)
        top = min(s.physical.top for s in self.screens)
        right = max(s.physical.right for s in self.screens)
        bottom = max(s.physical.bottom for s in self.screens)
        return Rect.from_ltrb(left, top, right, bottom)

    def screen_at(self, index: int) -> ScreenGeometry:
        for screen in self.screens:
            if screen.index == index:
                return screen
        raise KeyError(f"no screen with index {index}")

    def screen_for_physical(self, point: Point) -> ScreenGeometry:
        """The screen containing ``point``, or the nearest one if it is outside.

        Falling back to the nearest screen matters: a model estimate can land a
        few pixels off the desktop, and silently returning ``None`` there would
        turn a near-miss into a dropped annotation.
        """
        for screen in self.screens:
            if screen.contains_physical(point):
                return screen
        return min(self.screens, key=lambda s: rect_distance(s.physical, point))

    def physical_to_logical(self, point: Point) -> Point:
        return self.screen_for_physical(point).physical_to_logical(point)

    def logical_to_physical(self, point: Point, screen_index: int | None = None) -> Point:
        if screen_index is not None:
            return self.screen_at(screen_index).logical_to_physical(point)
        for screen in self.screens:
            if screen.logical.contains(point):
                return screen.logical_to_physical(point)
        nearest = min(self.screens, key=lambda s: rect_distance(s.logical, point))
        return nearest.logical_to_physical(point)

    def physical_rect_to_logical(self, rect: Rect) -> Rect:
        """Convert using the screen under the rect's centre.

        A rect straddling two monitors with different ratios cannot be one
        logical rect; the overlay draws per screen, so the centre's screen is
        the right choice for the shape that screen renders.
        """
        return self.screen_for_physical(rect.center).physical_rect_to_logical(rect)

    def screens_intersecting(self, rect: Rect) -> tuple[ScreenGeometry, ...]:
        """Screens the rect touches, so a wide shape can be drawn on each."""
        return tuple(s for s in self.screens if s.physical.intersects(rect))
