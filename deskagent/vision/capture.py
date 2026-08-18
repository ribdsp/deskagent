"""Taking screenshots, and remembering exactly where they came from.

Every capture carries its :class:`~deskagent.vision.geometry.CaptureGeometry`, so
an annotation requested three messages later can still be mapped back to physical
pixels without re-deriving anything. That pairing is the whole reason this module
exists rather than a two-line ``mss`` call at each call site.

Two limits are enforced here rather than left to the prompt, because a prompt is
a request and this is a bill: images are downscaled to
``vision.max_image_long_edge`` (1280px is roughly 1230 tokens), and captures are
not written to disk unless ``vision.save_captures`` is on.

The overlay must be excluded from -- or hidden during -- a capture; otherwise
deskagent photographs its own annotations and the next answer describes them as
part of the application. That is the caller's job, since only the caller knows
which overlay is showing.
"""

from __future__ import annotations

import base64
import io
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PIL import Image

from deskagent.vision.geometry import CaptureGeometry, DesktopGeometry, Rect, fit_within

__all__ = ["Capture", "Grabber", "ScreenCapturer", "mss_grabber"]

log = logging.getLogger(__name__)

# Grabs one physical desktop rect at full resolution. Swappable so the geometry
# and encoding paths can be tested without a display.
Grabber = Callable[[Rect], Image.Image]

_MEDIA_TYPES = {"png": "image/png", "jpeg": "image/jpeg"}


@dataclass(frozen=True, slots=True)
class Capture:
    """One screenshot, already downscaled, with its provenance attached."""

    image: Image.Image
    geometry: CaptureGeometry
    image_format: str = "png"
    jpeg_quality: int = 80
    label: str = ""

    @property
    def media_type(self) -> str:
        return _MEDIA_TYPES[self.image_format]

    @property
    def size(self) -> tuple[int, int]:
        return (self.geometry.image_width, self.geometry.image_height)

    def to_bytes(self) -> bytes:
        buffer = io.BytesIO()
        if self.image_format == "jpeg":
            self.image.convert("RGB").save(buffer, format="JPEG", quality=self.jpeg_quality)
        else:
            self.image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()

    def to_data_url(self) -> str:
        """``data:`` URL for an OpenAI-compatible ``image_url`` content block."""
        encoded = base64.b64encode(self.to_bytes()).decode("ascii")
        return f"data:{self.media_type};base64,{encoded}"

    def to_base64(self) -> str:
        """Bare base64, which is what the Anthropic ``image`` block expects."""
        return base64.b64encode(self.to_bytes()).decode("ascii")

    def save(self, directory: Path, *, stem: str | None = None) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        name = stem or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = directory / f"{name}.{self.image_format}"
        path.write_bytes(self.to_bytes())
        return path


def mss_grabber() -> Grabber:
    """A grabber backed by ``mss``.

    The ``mss`` instance is created on first use and reused, because setting up a
    capture session costs more than the grab itself. It is not thread-safe, so
    one grabber belongs to one thread.
    """
    import mss

    session: mss.base.MSSBase | None = None

    def grab(rect: Rect) -> Image.Image:
        nonlocal session
        if session is None:
            session = mss.mss()
        box = rect.rounded()
        shot = session.grab(
            {
                "left": int(box.x),
                "top": int(box.y),
                "width": int(box.width),
                "height": int(box.height),
            }
        )
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    return grab


@dataclass
class ScreenCapturer:
    """Captures rects, screens or the whole desktop at a bounded size."""

    desktop: DesktopGeometry
    max_long_edge: int = 1280
    image_format: str = "png"
    jpeg_quality: int = 80
    grab: Grabber = field(default_factory=mss_grabber)

    def __post_init__(self) -> None:
        if self.image_format not in _MEDIA_TYPES:
            raise ValueError(f"unsupported image format: {self.image_format!r}")

    @classmethod
    def from_settings(
        cls,
        settings,
        desktop: DesktopGeometry,
        grab: Grabber | None = None,
    ) -> ScreenCapturer:
        vision = settings.vision
        return cls(
            desktop=desktop,
            max_long_edge=vision.max_image_long_edge,
            image_format=vision.image_format,
            jpeg_quality=vision.jpeg_quality,
            grab=mss_grabber() if grab is None else grab,
        )

    # -- capture ------------------------------------------------------------
    def capture_rect(self, rect: Rect, *, monitor_index: int = 0, label: str = "") -> Capture:
        """Capture a physical desktop rect, downscaled to the configured limit."""
        # Checked before rounding: ``rounded()`` never returns an empty rect, so a
        # zero-width request would otherwise become a 1px grab with a scale factor
        # to match, and every annotation derived from it would be nonsense.
        if rect.is_empty:
            raise ValueError(f"cannot capture an empty rect: {rect!r}")
        source = rect.rounded()

        raw = self.grab(source)
        # Trust the pixels that came back rather than the rect that was asked
        # for: on a Retina display the grab is twice the requested size, and the
        # scale factor has to reflect that or every annotation halves.
        width, height = fit_within(raw.width, raw.height, self.max_long_edge)
        if (width, height) != (raw.width, raw.height):
            raw = raw.resize((width, height), Image.Resampling.LANCZOS)

        geometry = CaptureGeometry(
            source=source,
            image_width=width,
            image_height=height,
            monitor_index=monitor_index,
        )
        log.debug(
            "captured %s -> %dx%d (%.2fx) %s",
            source.as_int_tuple(),
            width,
            height,
            geometry.scale_x,
            label or "screen",
        )
        return Capture(
            image=raw,
            geometry=geometry,
            image_format=self.image_format,
            jpeg_quality=self.jpeg_quality,
            label=label,
        )

    def capture_screen(self, index: int | None = None, *, label: str = "") -> Capture:
        """Capture one monitor; the primary one by default."""
        screen = self.desktop.primary if index is None else self.desktop.screen_at(index)
        return self.capture_rect(
            screen.physical,
            monitor_index=screen.index,
            label=label or (screen.name or f"screen {screen.index}"),
        )

    def capture_desktop(self, *, label: str = "all screens") -> Capture:
        """Capture every monitor as one image.

        Useful when the model has to find out *which* screen something is on, and
        wasteful otherwise: a two-monitor desktop downscaled to 1280px leaves
        each window at half the detail of a single-screen capture.
        """
        return self.capture_rect(self.desktop.bounding_physical, label=label)
