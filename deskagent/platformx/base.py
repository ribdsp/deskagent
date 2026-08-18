"""What each operating system can and cannot do, behind one interface.

deskagent asks the platform for five things: process-wide DPI awareness, the true
physical rect of every monitor, hiding the overlay from screen capture, the list
of open windows, and (later) synthetic input. Windows can do all of it; macOS and
X11 can do most of it with permission prompts; Wayland refuses several by design.

Capabilities are reported rather than assumed, so ``deskagent doctor`` and the
README capability matrix come from the same source as the runtime behaviour.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Protocol

from deskagent.vision.geometry import Rect

__all__ = [
    "CAPABILITY_LABELS",
    "Capabilities",
    "GenericBackend",
    "PlatformBackend",
    "WindowInfo",
    "clean_title",
    "rank_windows",
]

# What the model is told about, at most. The list is context the model pays for on
# every turn, and past the first handful of windows it stops being informative.
MAX_LISTED_WINDOWS = 12
# Browser tabs put whole article headlines in the title bar. The application name
# is at one end or the other; the middle of a 400-character title is not.
MAX_TITLE_CHARS = 120


@dataclass(frozen=True, slots=True)
class Capabilities:
    """Honest answers, used by ``doctor`` and by degraded code paths."""

    overlay_click_through: bool = True
    overlay_always_on_top: bool = True
    overlay_excluded_from_capture: bool = False
    physical_monitor_rects: bool = False
    active_window: bool = False
    ui_tree: bool = False
    global_hotkeys: bool = False
    synthetic_input: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)


# What each flag means in the words the README uses. Kept next to the flags so
# ``deskagent doctor`` and the capability matrix cannot drift apart, and so a new
# capability is noticed here rather than printed as a bare attribute name.
CAPABILITY_LABELS: dict[str, str] = {
    "overlay_click_through": "annotations do not intercept clicks",
    "overlay_always_on_top": "annotations stay above other windows",
    "overlay_excluded_from_capture": "the OS hides the overlay from screenshots",
    "physical_monitor_rects": "true physical monitor rects (not Qt's scaled ones)",
    "active_window": "which window is focused",
    "ui_tree": "accessibility tree for pixel-exact targets",
    "global_hotkeys": "hotkeys while another application has focus",
    "synthetic_input": "clicking and typing (control mode)",
}


@dataclass(frozen=True, slots=True)
class WindowInfo:
    """One top-level window, as the model gets to hear about it.

    ``rect`` is in physical desktop pixels, the same space
    :class:`~deskagent.vision.capture.ScreenCapturer` grabs in, so a window can be
    captured directly from this without another conversion. For a minimised window
    it is where the window *would* be, since a minimised one reports a rect off the
    side of the desktop.
    """

    title: str
    process: str
    pid: int
    rect: Rect
    is_active: bool = False
    is_minimised: bool = False

    @property
    def area(self) -> float:
        return self.rect.width * self.rect.height


def clean_title(title: str) -> str:
    """Make a window title printable, and short enough to be worth sending.

    Titles are external text and they arrive stranger than one expects: a Chrome
    window on this machine carries a left-to-right mark (``U+200E``) in the middle
    of its title. That character reaches two places that mind about it -- a Windows
    console, whose default cp1252 codec raises on it rather than printing it, and
    the model's prompt, where it costs a token and means nothing.
    """
    characters: list[str] = []
    for character in title:
        category = unicodedata.category(character)
        if category == "Cc":  # tabs and newlines: keep the word break, lose the char
            characters.append(" ")
        elif category != "Cf":  # bidi marks, zero-width joiners: drop outright
            characters.append(character)
    return " ".join("".join(characters).split())[:MAX_TITLE_CHARS].rstrip()


def rank_windows(
    candidates: Iterable[WindowInfo],
    *,
    own_pid: int,
    limit: int = MAX_LISTED_WINDOWS,
) -> tuple[WindowInfo, ...]:
    """Drop the windows that would mislead, then put the likeliest one first.

    Kept pure and platform-free because this is the part with judgement in it, and
    the judgement is what needs testing:

    * deskagent's own orb and overlay are removed. They are always on top and
      always in the list, so leaving them in teaches the model that the user is
      "using deskagent" no matter what else is open.
    * untitled and zero-sized windows are removed. Every desktop carries a crowd
      of invisible message-only windows whose titles say nothing.
    * the focused window comes first, then windows that are actually on screen,
      then the largest. "What am I looking at" is answered by the window in front
      far more often than by any other, and never by a minimised one -- but a
      minimised Spotify is still worth knowing about, so those are sorted to the
      back rather than dropped.
    """
    kept: list[WindowInfo] = []
    seen: set[tuple[int, str]] = set()
    for window in candidates:
        title = clean_title(window.title)
        if window.pid == own_pid or not title or window.rect.is_empty:
            continue
        key = (window.pid, title)
        if key in seen:
            continue
        seen.add(key)
        kept.append(window if title == window.title else replace(window, title=title))

    kept.sort(key=lambda w: (not w.is_active, w.is_minimised, -w.area, w.title.lower()))
    return tuple(kept[: max(0, limit)])


class PlatformBackend(Protocol):
    name: str

    def capabilities(self) -> Capabilities: ...

    def set_dpi_awareness(self) -> None:
        """Must be called before Qt is initialised, and must not raise."""

    def physical_monitor_rects(self) -> dict[str, Rect]:
        """Map the platform's screen name to its rect in physical pixels."""

    def exclude_from_capture(self, window_id: int) -> bool:
        """Hide a window from screenshots. ``False`` means "not supported here"."""

    def list_windows(self, *, limit: int = MAX_LISTED_WINDOWS) -> tuple[WindowInfo, ...]:
        """Open top-level windows, focused first. Empty where the OS forbids it."""


class GenericBackend:
    """The portable subset: Qt does the work, the OS is not asked for favours.

    Used on any platform without a specific backend, and as the base the real
    backends override. Returning ``False`` from
    :meth:`exclude_from_capture` is what makes the overlay manager fall back to
    hiding itself for the duration of a capture.
    """

    name = "generic"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            notes=("no platform backend for this OS; using the portable Qt paths only",),
        )

    def set_dpi_awareness(self) -> None:
        return None

    def physical_monitor_rects(self) -> dict[str, Rect]:
        return {}

    def exclude_from_capture(self, window_id: int) -> bool:  # noqa: ARG002 - protocol shape
        return False

    def list_windows(self, *, limit: int = MAX_LISTED_WINDOWS) -> tuple[WindowInfo, ...]:  # noqa: ARG002
        """No window list without an OS backend.

        An empty tuple is a real answer here, not a failure: the agent reads it as
        "this platform will not tell me", says so to the model, and the model
        spends a capture instead of guessing from a list it never got.
        """
        return ()
