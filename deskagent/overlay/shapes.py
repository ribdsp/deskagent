"""The annotation contract: what the model may ask deskagent to draw.

This module is the schema and nothing else -- no Qt, no coordinate conversion.
It exists separately because the same definitions serve three callers: the tool
schema handed to the model, the resolver that turns targets into pixels, and the
painter that draws them.

A target says *what* to point at, ranked by how much deskagent can trust it:

``ui_id``
    An element id from the accessibility tree. Exact.
``text``
    On-screen text to match. Exact once found.
``norm_rect`` / ``norm_point``
    The model's own estimate, ``0-1`` relative to the screenshot. Useful, but
    routinely off by tens of pixels, which is why estimates get snapped to a real
    control when one is nearby and drawn dashed when they are not.

Pixel coordinates are deliberately *not* accepted. A model that emits ``x: 880``
has confused image pixels for a fraction, and silently treating that as ``1.0``
would put the circle in the wrong place with full confidence.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

__all__ = [
    "Annotation",
    "Arrow",
    "Box",
    "Callout",
    "Circle",
    "NormPointTarget",
    "NormRectTarget",
    "Shape",
    "ShapeError",
    "Spotlight",
    "StepBadge",
    "Target",
    "TextTarget",
    "Tone",
    "UiIdTarget",
    "Underline",
    "parse_shapes",
]

# A label is a nudge, not a paragraph: anything longer covers the thing it is
# labelling, and the spoken answer is where explanation belongs.
MAX_LABEL_CHARS = 48
MAX_CALLOUT_CHARS = 160

# Models overshoot the edge of an image by a hair all the time. Accept a little
# slack and clamp it; reject anything beyond, because that is a unit mistake.
NORM_TOLERANCE = 0.05

Tone = Literal["signal", "info", "warn"]


class ShapeError(ValueError):
    """An annotation payload could not be understood.

    Carries a message meant to be handed straight back to the model, so the next
    attempt can be correct instead of merely different.
    """


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
def _norm(value: float, field: str) -> float:
    if -NORM_TOLERANCE <= value <= 1.0 + NORM_TOLERANCE:
        return min(1.0, max(0.0, value))
    raise ValueError(
        f"{field}={value:g} is not a 0-1 fraction of the screenshot. "
        "Annotation coordinates are normalised, never pixels."
    )


class TextTarget(_Base):
    """On-screen text to point at, matched against OCR and the UI tree."""

    type: Literal["text"] = "text"
    query: str = Field(min_length=1, max_length=80)
    # Two identical "Play" buttons are common; 1 means the first match found.
    occurrence: int = Field(1, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _trim(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text target query must not be blank")
        return cleaned


class UiIdTarget(_Base):
    """An element id previously handed to the model by ``read_ui_tree``."""

    type: Literal["ui_id"] = "ui_id"
    id: str = Field(min_length=1, max_length=64)


class NormPointTarget(_Base):
    """The model's estimate of a single spot, ``0-1`` relative to the capture."""

    type: Literal["norm_point"] = "norm_point"
    x: float
    y: float

    @field_validator("x", "y")
    @classmethod
    def _check(cls, value: float, info: Any) -> float:
        return _norm(value, str(info.field_name))


class NormRectTarget(_Base):
    """The model's estimate of an area, ``0-1`` relative to the capture."""

    type: Literal["norm_rect"] = "norm_rect"
    x: float
    y: float
    w: float = Field(gt=0)
    h: float = Field(gt=0)

    @field_validator("x", "y", "w", "h")
    @classmethod
    def _check(cls, value: float, info: Any) -> float:
        return _norm(value, str(info.field_name))


Target = Annotated[
    UiIdTarget | TextTarget | NormRectTarget | NormPointTarget,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------
class _Shape(_Base):
    label: str | None = Field(None, max_length=MAX_LABEL_CHARS)
    tone: Tone = "signal"
    # None means "use overlay.default_ttl_ms"; the resolver fills it in so the
    # painter never has to know about configuration.
    ttl_ms: int | None = Field(None, ge=250, le=600_000)

    def targets(self) -> tuple[Target, ...]:
        raise NotImplementedError  # pragma: no cover - every subclass overrides


class _SingleTarget(_Shape):
    target: Target

    def targets(self) -> tuple[Target, ...]:
        return (self.target,)


class Circle(_SingleTarget):
    """A ring around a control. The default when pointing at one thing."""

    type: Literal["circle"] = "circle"


class Box(_SingleTarget):
    """A rectangle, for panels and regions rather than single controls."""

    type: Literal["box"] = "box"


class Underline(_SingleTarget):
    """A line under text, for pointing at a menu entry or a label."""

    type: Literal["underline"] = "underline"


class Spotlight(_SingleTarget):
    """Dim everything except the target, for "look here, ignore the rest"."""

    type: Literal["spotlight"] = "spotlight"


class StepBadge(_SingleTarget):
    """A numbered badge, for "first this, then that" instructions."""

    type: Literal["step_badge"] = "step_badge"
    number: int = Field(ge=1, le=99)


class Callout(_SingleTarget):
    """A short text card with a leader line to the target."""

    type: Literal["callout"] = "callout"
    text: str = Field(min_length=1, max_length=MAX_CALLOUT_CHARS)

    @field_validator("text")
    @classmethod
    def _trim(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("callout text must not be blank")
        return cleaned


class Arrow(_Shape):
    """An arrow from one place to another, for "drag this there"."""

    type: Literal["arrow"] = "arrow"
    start: Target
    end: Target

    def targets(self) -> tuple[Target, ...]:
        return (self.start, self.end)


Shape = Annotated[
    Circle | Box | Underline | Arrow | Callout | Spotlight | StepBadge,
    Field(discriminator="type"),
]


class Annotation(_Base):
    """A batch of shapes, as the model sends them."""

    shapes: list[Shape] = Field(min_length=1)
    ttl_ms: int | None = Field(None, ge=250, le=600_000)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _format(exc: ValidationError) -> str:
    """Flatten a pydantic error into one indented ``path: complaint`` per line.

    The path is kept whole. Because both unions here are discriminated, pydantic
    writes the tag the payload actually used -- ``shapes.0.circle.target.
    norm_point.x`` -- rather than a Python class name, so the path reads back as
    the model's own JSON and points at the field to fix.
    """
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  {location}: {error['msg']}")
    return "\n".join(lines)


def parse_shapes(payload: Any, *, max_shapes: int = 24) -> tuple[Shape, ...]:
    """Validate an annotation payload from the model.

    Accepts either a list of shapes or ``{"shapes": [...], "ttl_ms": ...}``.
    Raises :class:`ShapeError` with a message written for the model, never a
    bare pydantic traceback, because this input arrives from a language model
    and a clear complaint is the difference between a retry and a dead turn.
    """
    if isinstance(payload, Annotation):
        annotation = payload
    else:
        data = {"shapes": payload} if isinstance(payload, list) else payload
        if not isinstance(data, dict):
            raise ShapeError(
                "expected a list of shapes or an object with a 'shapes' list, "
                f"got {type(payload).__name__}"
            )
        try:
            annotation = Annotation.model_validate(data)
        except ValidationError as exc:
            raise ShapeError(f"invalid annotation:\n{_format(exc)}") from exc

    if len(annotation.shapes) > max_shapes:
        raise ShapeError(
            f"{len(annotation.shapes)} shapes requested but at most {max_shapes} "
            "may be drawn at once; point at what matters most"
        )

    if annotation.ttl_ms is None:
        return tuple(annotation.shapes)
    # A batch-level ttl is a default for the shapes that did not set their own.
    return tuple(
        shape
        if shape.ttl_ms is not None
        else shape.model_copy(update={"ttl_ms": annotation.ttl_ms})
        for shape in annotation.shapes
    )
