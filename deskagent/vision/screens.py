"""Building a :class:`DesktopGeometry` from what the OS reports.

Qt knows each screen's *logical* rect and scale factor; that is enough on a
uniform desktop, where the physical rect is the logical one multiplied by the
ratio. It is **not** enough once two monitors have different scale factors: Qt
then packs them side by side in logical space so they do not overlap, and no
single multiplication recovers where they really are. On those desktops the
physical rects come from the OS (see
:meth:`deskagent.platformx.base.PlatformBackend.physical_monitor_rects`) and are
paired with Qt's screens by device name.

The pairing logic is pure and takes plain data, so the mixed-DPI case is a unit
test rather than a second machine.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace

from deskagent.vision.geometry import DesktopGeometry, Rect, ScreenGeometry

__all__ = [
    "ScreenInfo",
    "attach_physical_rects",
    "build_desktop",
    "desktop_from_qt",
    "qt_screen_infos",
]

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ScreenInfo:
    """One screen as the windowing system describes it."""

    name: str
    logical: Rect
    device_pixel_ratio: float = 1.0
    # Filled in from the OS when it can be trusted; derived otherwise.
    physical: Rect | None = None
    primary: bool = False


def _derive_physical(info: ScreenInfo) -> Rect:
    ratio = info.device_pixel_ratio
    return Rect(
        info.logical.x * ratio,
        info.logical.y * ratio,
        info.logical.width * ratio,
        info.logical.height * ratio,
    )


def attach_physical_rects(
    infos: Sequence[ScreenInfo],
    rects: dict[str, Rect],
) -> tuple[ScreenInfo, ...]:
    """Pair OS-reported physical rects onto screens by name, then by size.

    Names usually match -- Qt reports ``\\\\.\\DISPLAY1`` on Windows and so does
    the OS -- but not always: a television reports its EDID name to Qt while
    ``EnumDisplayMonitors`` still calls it ``\\\\.\\DISPLAY5``. When the name is no
    help, a screen whose logical size times its scale factor matches exactly one
    unclaimed rect is that rect; anything more ambiguous than that is left to be
    derived. A wrong pairing moves every annotation on the monitor, while a
    derived rect is merely imprecise on an unusual layout, so the tie-break is
    deliberately conservative.
    """
    if not rects:
        return tuple(infos)

    unclaimed = dict(rects)
    matched: dict[int, Rect] = {}
    for index, info in enumerate(infos):
        physical = unclaimed.pop(info.name, None)
        if physical is not None:
            matched[index] = physical

    for index, info in enumerate(infos):
        if index in matched:
            continue
        expected = _expected_physical_size(info)
        candidates = [
            name
            for name, rect in unclaimed.items()
            if (round(rect.width), round(rect.height)) == expected
        ]
        if len(candidates) == 1:
            name = candidates[0]
            log.debug("paired screen %r with %r by size %dx%d", info.name, name, *expected)
            matched[index] = unclaimed.pop(name)

    paired: list[ScreenInfo] = []
    for index, info in enumerate(infos):
        physical = matched.get(index)
        if physical is None:
            log.debug("no OS rect for screen %r; deriving from Qt geometry", info.name)
            paired.append(info)
        else:
            paired.append(replace(info, physical=physical))
    return tuple(paired)


def _expected_physical_size(info: ScreenInfo) -> tuple[int, int]:
    ratio = info.device_pixel_ratio
    return (round(info.logical.width * ratio), round(info.logical.height * ratio))


def build_desktop(infos: Sequence[ScreenInfo]) -> DesktopGeometry:
    """Turn screen descriptions into the geometry the rest of deskagent uses."""
    if not infos:
        raise ValueError("no screens reported")

    screens: list[ScreenGeometry] = []
    primary_index = 0
    for index, info in enumerate(infos):
        if info.logical.is_empty:
            log.warning("ignoring screen %r with an empty rect", info.name)
            continue
        physical = info.physical if info.physical is not None else _derive_physical(info)
        screens.append(
            ScreenGeometry(
                index=index,
                physical=physical,
                logical=info.logical,
                device_pixel_ratio=info.device_pixel_ratio,
                name=info.name,
            )
        )
        if info.primary:
            primary_index = index

    if not screens:
        raise ValueError("every reported screen was empty")
    if not any(s.index == primary_index for s in screens):
        primary_index = screens[0].index
    return DesktopGeometry(tuple(screens), primary_index)


# ---------------------------------------------------------------------------
# Qt adapter
# ---------------------------------------------------------------------------
def qt_screen_infos() -> tuple[ScreenInfo, ...]:
    """Read the current screen layout from a live Qt application."""
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance()
    if app is None:
        raise RuntimeError("qt_screen_infos() needs a QGuiApplication to exist first")

    primary = QGuiApplication.primaryScreen()
    infos = []
    for screen in QGuiApplication.screens():
        geometry = screen.geometry()
        infos.append(
            ScreenInfo(
                name=screen.name(),
                logical=Rect(geometry.x(), geometry.y(), geometry.width(), geometry.height()),
                device_pixel_ratio=float(screen.devicePixelRatio()),
                primary=screen is primary,
            )
        )
    return tuple(infos)


def desktop_from_qt() -> DesktopGeometry:
    """The live desktop geometry, with OS physical rects where available."""
    from deskagent.platformx import backend

    infos = qt_screen_infos()
    platform = backend()
    if platform.capabilities().physical_monitor_rects:
        infos = attach_physical_rects(infos, platform.physical_monitor_rects())
    return build_desktop(infos)
