"""The bridge from the tools to the real desktop, without a real desktop.

What is worth testing here is not that ``mss`` works -- it is that an annotation
lands against the *right* picture. The model answers in fractions of an image, so
the only thing that turns "0.42 across" into a pixel is which capture was most
recent. Get that wrong and deskagent draws a confident circle in the wrong place,
which is worse than drawing nothing: the user believes the ink over the words.
"""

from __future__ import annotations

import logging

from PIL import Image

from deskagent.config import Settings
from deskagent.host import DesktopHost
from deskagent.overlay.scene import Scene
from deskagent.overlay.shapes import Shape, parse_shapes
from deskagent.platformx.base import Capabilities, GenericBackend, WindowInfo
from deskagent.vision.capture import Capture
from deskagent.vision.geometry import CaptureGeometry, DesktopGeometry, Rect, ScreenGeometry
from tests.test_tools import window

# This machine: a 1920x1080 panel at 125%, which is where the DPI bugs live.
RATIO = 1.25


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
def desktop(*count_and_size: tuple[int, int, int]) -> DesktopGeometry:
    """One 1920x1080 screen at 125%, or the (x, width, height) triples given."""
    layout = count_and_size or ((0, 1920, 1080),)
    return DesktopGeometry(
        screens=tuple(
            ScreenGeometry(
                index=index,
                physical=Rect(x, 0, width, height),
                logical=Rect(x / RATIO, 0, width / RATIO, height / RATIO),
                device_pixel_ratio=RATIO,
                name=f"fake-{index}",
            )
            for index, (x, width, height) in enumerate(layout)
        )
    )


def capture_of(source: Rect, *, width: int, height: int, monitor_index: int = 0) -> Capture:
    """A capture of ``source`` scaled to ``width`` x ``height``, as ``mss`` would."""
    return Capture(
        image=Image.new("RGB", (width, height), "black"),
        geometry=CaptureGeometry(
            source=source,
            image_width=width,
            image_height=height,
            monitor_index=monitor_index,
        ),
    )


class FakeSurface:
    """The four things :class:`DesktopHost` needs from the Qt application."""

    def __init__(self, *, settings: Settings | None = None) -> None:
        self.settings = settings if settings is not None else Settings()
        self.desktop = desktop()
        self.scenes: list[Scene] = []
        self.asked: list[str] = []

    def capture_screen(self, index: int | None = None, *, label: str = "") -> Capture:
        self.asked.append(f"screen:{index}")
        # Downscaled from 1920 to 960, which is what the 1280px cap does to a
        # 1080p screen and what makes the fractions worth getting right.
        return capture_of(Rect(0, 0, 1920, 1080), width=960, height=540)

    def capture_desktop(self, *, label: str = "all screens") -> Capture:
        self.asked.append("desktop")
        return capture_of(Rect(0, 0, 1920, 1080), width=640, height=360)

    def capture_rect(self, rect: Rect, *, label: str = "") -> Capture:
        self.asked.append(f"rect:{int(rect.x)},{int(rect.y)}")
        return capture_of(rect, width=800, height=450)

    def show_scene(self, scene: Scene) -> None:
        self.scenes.append(scene)


class FakeBackend(GenericBackend):
    """A platform that lists windows, so the host has something to hand over."""

    name = "fake"

    def __init__(self, *windows: WindowInfo) -> None:
        self.windows = windows
        self.limits: list[int] = []

    def capabilities(self) -> Capabilities:
        return Capabilities(list_windows=True, active_window=True)

    def list_windows(self, *, limit: int = 12) -> tuple[WindowInfo, ...]:
        self.limits.append(limit)
        return self.windows[:limit]


def host(*windows: WindowInfo) -> DesktopHost:
    return DesktopHost(FakeSurface(), FakeBackend(*windows))


def surface_of(desktop_host: DesktopHost) -> FakeSurface:
    """Typed access to the fake, so the assertions below need no ignores."""
    surface = desktop_host.surface
    assert isinstance(surface, FakeSurface)
    return surface


def circle(x: float = 0.5, y: float = 0.5) -> tuple[Shape, ...]:
    return parse_shapes(
        {"shapes": [{"type": "circle", "target": {"type": "norm_point", "x": x, "y": y}}]}
    )


# ---------------------------------------------------------------------------
# Looking
# ---------------------------------------------------------------------------
class TestLooking:
    def test_windows_come_from_the_platform_backend(self):
        desktop_host = host(window("Mixxx", active=True), window("Firefox"))

        listed = desktop_host.list_windows()

        assert [w.title for w in listed] == ["Mixxx", "Firefox"]

    def test_the_limit_is_passed_through(self):
        backend = FakeBackend(*(window(f"w{i}") for i in range(20)))
        desktop_host = DesktopHost(FakeSurface(), backend)

        assert len(desktop_host.list_windows(limit=3)) == 3
        assert backend.limits == [3]

    def test_every_capture_route_is_remembered(self):
        desktop_host = host()

        desktop_host.capture_screen(1)
        assert desktop_host.last_capture is not None

        desktop_host.capture_desktop()
        assert desktop_host.last_capture.geometry.image_width == 640

        desktop_host.capture_rect(Rect(10, 20, 400, 300))
        assert desktop_host.last_capture.geometry.image_width == 800

    def test_the_ui_tree_is_honestly_empty_until_it_is_implemented(self):
        # Empty rather than raising: the tool turns "" into a sentence telling the
        # model to use a text or norm target instead.
        assert host().read_ui_tree() == ""


# ---------------------------------------------------------------------------
# Pointing
# ---------------------------------------------------------------------------
class TestPointing:
    def test_a_shape_is_drawn_and_counted(self):
        desktop_host = host()
        desktop_host.capture_screen()

        drawn = desktop_host.annotate(circle())

        assert drawn == 1
        surface = surface_of(desktop_host)
        assert len(surface.scenes) == 1
        assert not surface.scenes[0].is_empty

    def test_nothing_is_drawn_before_anything_has_been_captured(self, caplog):
        # The fractions would have to be guessed against a screen the model never
        # saw. A wrong circle is worse than no circle.
        desktop_host = host()

        with caplog.at_level(logging.INFO, logger="deskagent.host"):
            drawn = desktop_host.annotate(circle())

        assert drawn == 0
        assert surface_of(desktop_host).scenes == []
        assert "before anything was captured" in caplog.text

    def test_the_mark_lands_in_the_capture_that_was_taken_last(self):
        # The model says "0.5 across" about the picture it was just shown. If the
        # host resolved against an older capture the circle would be off by the
        # difference between the two crops -- exactly the "40px to the left" bug.
        desktop_host = host()
        desktop_host.capture_screen()  # the whole 1920x1080 screen
        desktop_host.capture_rect(Rect(800, 400, 400, 200))  # then a small window

        desktop_host.annotate(circle(0.5, 0.5))

        items = surface_of(desktop_host).scenes[-1].items_for(0)
        centre = items[0].rect.center
        # Overlay items carry logical points local to their screen, so the middle
        # of the window -- physical (1000, 500) -- lands at 1000/1.25, 500/1.25.
        # Resolved against the earlier full-screen capture it would be (768, 432).
        assert 795 <= centre.x <= 805
        assert 395 <= centre.y <= 405

    def test_only_the_shapes_that_landed_are_counted(self):
        # The model is told how many marks it got, and answers accordingly ("the
        # circled knob"). Over-counting makes it describe ink that is not there.
        desktop_host = host()
        desktop_host.capture_screen()
        shapes = parse_shapes(
            {
                "shapes": [
                    {"type": "circle", "target": {"type": "norm_point", "x": 0.5, "y": 0.5}},
                    # No OCR or UI tree yet, so a text target cannot be resolved.
                    {"type": "circle", "target": {"type": "text", "query": "CUE"}},
                ]
            }
        )

        drawn = desktop_host.annotate(shapes)

        assert drawn == 1
        assert len(surface_of(desktop_host).scenes[-1].unresolved) == 1

    def test_a_spotlight_counts_once_however_many_screens_it_dims(self):
        # Scene.item_count would say two here: a spotlight is drawn on every
        # monitor. The model asked for one shape and must be told it got one.
        surface = FakeSurface()
        surface.desktop = DesktopGeometry(
            screens=(
                desktop().screens[0],
                ScreenGeometry(
                    index=1,
                    physical=Rect(1920, 0, 1920, 1080),
                    logical=Rect(1536, 0, 1536, 864),
                    device_pixel_ratio=1.25,
                    name="fake-1",
                ),
            )
        )
        desktop_host = DesktopHost(surface, FakeBackend())
        desktop_host.capture_screen()
        shapes = parse_shapes(
            {
                "shapes": [
                    {
                        "type": "spotlight",
                        "target": {"type": "norm_point", "x": 0.5, "y": 0.5},
                    }
                ]
            }
        )

        drawn = desktop_host.annotate(shapes)

        assert drawn == 1
        assert surface.scenes[-1].item_count == 2

    def test_the_configured_ttl_is_used_for_shapes_that_do_not_set_one(self):
        surface = FakeSurface(
            settings=Settings.model_validate({"overlay": {"default_ttl_ms": 1234}})
        )
        desktop_host = DesktopHost(surface, FakeBackend())
        desktop_host.capture_screen()

        desktop_host.annotate(circle())

        assert surface.scenes[-1].max_ttl_ms == 1234


class TestTheHostProtocol:
    def test_it_is_what_the_tools_expect(self):
        # The tools are typed against core.tools.Host; this is the only
        # implementation that runs in front of a user.
        from deskagent.core.tools import Host

        assert isinstance(host(), Host)

    def test_the_capture_geometry_is_carried_all_the_way_through(self):
        # Without this the annotation code would have to re-derive where the
        # image came from, which is how the "everything is off by 25%" bug starts.
        desktop_host = host()

        capture = desktop_host.capture_rect(Rect(100, 50, 800, 600), label="Mixxx")

        assert isinstance(capture.geometry, CaptureGeometry)
        assert capture.geometry.source == Rect(100, 50, 800, 600)
