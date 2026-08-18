"""The annotation demo, as a pure function of the capture geometry.

This exists so ``deskagent demo-annotate`` can be checked with a ruler. Every
shape sits at a stated fraction of the screen, and the calibration set labels
each mark with the physical pixel it should land on -- so "the circles land on the
right pixel at 125% scaling" is something you can verify from a screenshot
instead of something the README asserts.

It is also the fixture the painter tests use: one place defines a scene that
exercises every shape type.
"""

from __future__ import annotations

from deskagent.overlay.shapes import (
    Arrow,
    Box,
    Callout,
    Circle,
    NormPointTarget,
    NormRectTarget,
    Shape,
    Spotlight,
    StepBadge,
    Underline,
)
from deskagent.vision.geometry import CaptureGeometry

__all__ = ["DEMO_KINDS", "calibration_shapes", "demo_shapes"]

DEMO_KINDS: tuple[str, ...] = (
    "all",
    "circle",
    "box",
    "underline",
    "arrow",
    "callout",
    "spotlight",
    "badge",
    "calibrate",
)


def _point(x: float, y: float) -> NormPointTarget:
    return NormPointTarget(type="norm_point", x=x, y=y)


def _rect(x: float, y: float, w: float, h: float) -> NormRectTarget:
    return NormRectTarget(type="norm_rect", x=x, y=y, w=w, h=h)


def calibration_shapes(geometry: CaptureGeometry) -> tuple[Shape, ...]:
    """Circles on the quarter grid, each labelled with its physical pixel.

    Read the label, measure the centre of the circle in a screenshot, compare.
    A DPI bug shows up as a constant ratio between the two -- 1.25 on this
    machine's display, which is exactly the failure this project was designed to
    avoid.
    """
    shapes: list[Shape] = []
    for fy in (0.25, 0.5, 0.75):
        for fx in (0.25, 0.5, 0.75):
            point = geometry.norm_to_physical(fx, fy)
            shapes.append(
                Circle(
                    type="circle",
                    target=_point(fx, fy),
                    label=f"{point.x:.0f},{point.y:.0f}",
                    tone="info" if (fx, fy) != (0.5, 0.5) else "signal",
                )
            )
    return tuple(shapes)


def demo_shapes(kind: str = "all", *, geometry: CaptureGeometry | None = None) -> tuple[Shape, ...]:
    """Shapes for one demo ``kind``; ``all`` returns a scene using every type."""
    if kind == "calibrate":
        if geometry is None:
            raise ValueError("the calibrate demo needs the capture geometry for its labels")
        return calibration_shapes(geometry)

    circle = Circle(type="circle", target=_point(0.5, 0.5), label="dead centre")
    box = Box(type="box", target=_rect(0.06, 0.08, 0.22, 0.09), label="a widget")
    underline = Underline(type="underline", target=_rect(0.30, 0.88, 0.18, 0.02), label="this word")
    arrow = Arrow(type="arrow", start=_point(0.22, 0.74), end=_point(0.48, 0.53), label="then here")
    callout = Callout(
        type="callout",
        target=_rect(0.56, 0.60, 0.20, 0.08),
        text=(
            "Estimated positions are drawn dashed, exact ones solid, "
            "so you can tell when deskagent is guessing."
        ),
    )
    spotlight = Spotlight(type="spotlight", target=_rect(0.62, 0.10, 0.28, 0.16), label="look here")
    badges = (
        StepBadge(type="step_badge", target=_rect(0.10, 0.30, 0.12, 0.07), number=1, label="first"),
        StepBadge(type="step_badge", target=_rect(0.10, 0.42, 0.12, 0.07), number=2, label="then"),
        StepBadge(type="step_badge", target=_rect(0.10, 0.54, 0.12, 0.07), number=3, label="last"),
    )

    by_kind: dict[str, tuple[Shape, ...]] = {
        "circle": (circle,),
        "box": (box,),
        "underline": (underline,),
        "arrow": (arrow,),
        "callout": (callout,),
        "spotlight": (spotlight,),
        "badge": badges,
        "all": (spotlight, box, circle, arrow, underline, callout, *badges),
    }
    try:
        return by_kind[kind]
    except KeyError:
        raise ValueError(f"unknown demo {kind!r}; choose from {', '.join(DEMO_KINDS)}") from None
