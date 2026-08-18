"""What actually reaches the screen, measured in pixels.

The overlay is excluded from screenshots on purpose, so its correctness cannot be
checked by photographing the desktop -- the annotations are invisible to every
capture API, which is exactly the property that keeps the model from seeing its
own ink. So the scene is rendered offscreen here instead, into an image, and the
ink is measured there. Same painter, same raster engine, same fonts.

The claim under test is the one the whole P1 milestone rests on: a fraction the
model emitted has to arrive at the pixel it named, on a 125% display. Chain for
the primary panel: norm 0.5 -> physical 960 -> window-local logical 768.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from deskagent.overlay.painter import MIN_RING_PT, paint_scene
from deskagent.overlay.scene import DrawItem, NormResolver, build_scene
from deskagent.overlay.shapes import parse_shapes
from deskagent.overlay.theme import theme_by_name
from deskagent.vision.geometry import CaptureGeometry, DesktopGeometry, Rect, ScreenGeometry

pytestmark = pytest.mark.gui

PANEL = ScreenGeometry(
    index=0,
    physical=Rect(0, 0, 1920, 1080),
    logical=Rect(0, 0, 1536, 864),
    device_pixel_ratio=1.25,
    name=r"\\.\DISPLAY1",
)
TV = ScreenGeometry(
    index=1,
    physical=Rect(-1366, 187, 1366, 768),
    logical=Rect(-1366, 187, 1366, 768),
    device_pixel_ratio=1.0,
    name="2D HD LG TV",
)
DESKTOP = DesktopGeometry((PANEL, TV), primary_index=0)

PANEL_CAPTURE = CaptureGeometry(source=Rect(0, 0, 1920, 1080), image_width=1920, image_height=1080)
TV_CAPTURE = CaptureGeometry(
    source=Rect(-1366, 187, 1366, 768), image_width=1366, image_height=768, monitor_index=1
)
THEME = theme_by_name("graphite")


def paint(items: list[DrawItem], *, screen: ScreenGeometry = PANEL) -> Image.Image:
    """Draw items the way one overlay window would, and return its pixels."""
    from PySide6.QtCore import QBuffer
    from PySide6.QtGui import QImage, QPainter

    width, height = int(screen.logical.width), int(screen.logical.height)
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)  # transparent, exactly like the real translucent window

    painter = QPainter(image)
    try:
        paint_scene(painter, items, theme=THEME, width=float(width), height=float(height))
    finally:
        painter.end()

    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.ReadWrite)
    image.save(buffer, "PNG")
    return Image.open(io.BytesIO(bytes(buffer.data()))).convert("RGBA")


def render(
    payload: object,
    *,
    capture: CaptureGeometry = PANEL_CAPTURE,
    screen: ScreenGeometry = PANEL,
) -> Image.Image:
    """Run a model payload through the whole chain and return the pixels."""
    scene = build_scene(
        parse_shapes(payload),
        resolver=NormResolver(capture),
        desktop=DESKTOP,
        default_ttl_ms=9000,
    )
    return paint(list(scene.items_for(screen.index)), screen=screen)


def ink(image: Image.Image) -> Image.Image:
    """The alpha channel: everywhere deskagent drew, and nowhere it did not."""
    return image.getchannel("A")


def ink_box(image: Image.Image) -> tuple[int, int, int, int]:
    box = ink(image).getbbox()
    assert box is not None, "nothing was drawn"
    return box


def ink_center(image: Image.Image) -> tuple[float, float]:
    """Centre of the drawn region's bounding box.

    A ring, its glow and its antialiasing are all symmetric about the target, so
    this is the target -- without reimplementing the painter to find it.
    """
    left, top, right, bottom = ink_box(image)
    return ((left + right - 1) / 2, (top + bottom - 1) / 2)


def ink_pixels(alpha: Image.Image, *, above: int = 0) -> int:
    """How many pixels carry ink. ``histogram`` counts in C; a Python loop over a
    1536x864 image does not."""
    return sum(alpha.histogram()[above + 1 :])


def circle(x: float, y: float, **extra: object) -> dict[str, object]:
    return {"type": "circle", "target": {"type": "norm_point", "x": x, "y": y}, **extra}


def ringed(side: float) -> dict[str, object]:
    """A circle around a square target of ``side``, as a fraction of the capture."""
    return {
        "type": "circle",
        "target": {"type": "norm_rect", "x": 0.5, "y": 0.5, "w": side, "h": side},
    }


def arrow(start: tuple[float, float], end: tuple[float, float]) -> dict[str, object]:
    return {
        "type": "arrow",
        "start": {"type": "norm_point", "x": start[0], "y": start[1]},
        "end": {"type": "norm_point", "x": end[0], "y": end[1]},
    }


class TestTheMilestone:
    def test_the_middle_of_the_screenshot_is_drawn_in_the_middle_of_the_window(
        self, qt_app
    ) -> None:
        # The one number this phase exists to get right. A missing DPI divide puts
        # this at 960, which is off by exactly enough to look deliberate.
        assert ink_center(render([circle(0.5, 0.5)])) == pytest.approx((768.0, 432.0), abs=1.0)

    @pytest.mark.parametrize(
        ("fraction", "expected"),
        [
            ((0.25, 0.25), (384.0, 216.0)),
            ((0.75, 0.25), (1152.0, 216.0)),
            ((0.25, 0.75), (384.0, 648.0)),
            ((0.75, 0.75), (1152.0, 648.0)),
        ],
    )
    def test_every_quarter_of_the_screen(
        self, qt_app, fraction: tuple[float, float], expected: tuple[float, float]
    ) -> None:
        # A constant offset would still pass the centre test; a wrong scale factor
        # shows up as error growing with distance from the origin.
        assert ink_center(render([circle(*fraction)])) == pytest.approx(expected, abs=1.0)

    def test_the_same_fraction_on_an_unscaled_monitor_lands_somewhere_else(self, qt_app) -> None:
        # Proof the transform is per-screen rather than one global divide: the very
        # same payload has a different answer on the 1.0 monitor.
        panel = ink_center(render([circle(0.5, 0.5)]))
        tv = ink_center(render([circle(0.5, 0.5)], capture=TV_CAPTURE, screen=TV))
        # 1366 * 0.5 = 683 physical, and at 1.0 that is 683 logical too.
        assert tv == pytest.approx((683.0, 384.0), abs=1.0)
        assert tv != pytest.approx(panel, abs=1.0)

    def test_an_arrow_puts_its_head_at_the_end_and_not_the_start(self, qt_app) -> None:
        # The filled head is the only part that says which way to look, so a
        # reversed arrow is a wrong answer rather than an ugly one. Solid ink is
        # the tell: the head is a filled triangle, the shaft a thin line under a
        # soft glow. Swapping the ends has to move that solid patch.
        far_end = (1132, 628, 1172, 668)  # around 0.75 -> logical (1152, 648)
        forwards = ink(render([arrow((0.25, 0.25), (0.75, 0.75))])).crop(far_end)
        backwards = ink(render([arrow((0.75, 0.75), (0.25, 0.25))])).crop(far_end)
        assert ink_pixels(backwards) > 0, "the shaft should reach the far end either way"
        assert ink_pixels(forwards, above=200) > ink_pixels(backwards, above=200) * 2


class TestInkDiscipline:
    def test_an_empty_scene_leaves_the_window_completely_transparent(self, qt_app) -> None:
        # Anything else is a grey film over the user's application, and this is the
        # path a target the resolver could not place takes.
        image = render([{"type": "circle", "target": {"type": "text", "query": "CUE"}}])
        assert ink(image).getbbox() is None

    def test_one_circle_marks_a_control_rather_than_the_screen(self, qt_app) -> None:
        left, top, right, bottom = ink_box(render([circle(0.5, 0.5)]))
        assert (right - left) < 120
        assert (bottom - top) < 120

    def test_nothing_is_drawn_where_a_shape_was_not_asked_for(self, qt_app) -> None:
        alpha = ink(render([circle(0.2, 0.2)]))
        assert alpha.crop((900, 500, 1536, 864)).getbbox() is None

    def test_a_control_too_small_to_ring_still_gets_a_ring_worth_seeing(self, qt_app) -> None:
        # A 4px-tall menu entry is a legitimate target; a 4px ring is not a mark.
        # Below the floor the ring stops tracking the control, so two targets of
        # very different sizes have to come out identical -- which is what tells
        # this test apart from one that is only measuring the glow.
        def extent(side: float) -> tuple[int, int]:
            left, top, right, bottom = ink_box(render([ringed(side)]))
            return (right - left, bottom - top)

        assert extent(0.0001) == extent(0.003)
        assert min(extent(0.0001)) >= MIN_RING_PT


class TestVisualRulesThatCarryMeaning:
    def test_an_estimate_is_dashed_and_an_exact_position_is_solid(self, qt_app) -> None:
        # The user has to be able to tell "here" from "about here", so the
        # difference has to exist in the pixels and not only in the style object.
        from deskagent.overlay.scene import DrawCircle, Style

        rect = Rect(700, 400, 60, 60)
        solid, dashed = (
            ink_pixels(ink(paint([DrawCircle(rect, None, Style(estimated=estimated))])), above=200)
            for estimated in (False, True)
        )
        assert 0 < dashed < solid, "a dashed ring lays down less ink than a solid one"

    def test_a_spotlight_dims_the_screen_but_not_its_hole(self, qt_app) -> None:
        alpha = ink(
            render(
                [
                    {
                        "type": "spotlight",
                        "target": {"type": "norm_rect", "x": 0.4, "y": 0.4, "w": 0.2, "h": 0.2},
                    }
                ]
            )
        )
        assert alpha.getpixel((20, 20)) > 40, "the surround should be dimmed"
        assert alpha.getpixel((768, 432)) == 0, "the target should stay untouched"

    def test_a_label_puts_its_chip_above_the_ring(self, qt_app) -> None:
        bare = ink_box(render([circle(0.5, 0.5)]))
        labelled = ink_box(render([circle(0.5, 0.5, label="crossfader")]))
        assert labelled[1] < bare[1], "the chip should extend the ink upwards"
        assert labelled[3] == pytest.approx(bare[3], abs=2), "and not downwards"

    def test_a_label_at_the_top_edge_flips_below_the_ring(self, qt_app) -> None:
        # Above a control at y=0 there is no room, so the chip has to go under it.
        # Otherwise the label the user needs is the part that gets clipped away.
        bare = ink_box(render([circle(0.5, 0.0)]))
        labelled = ink_box(render([circle(0.5, 0.0, label="master gain")]))
        assert labelled[3] > bare[3], "the ink should grow downwards here"
        assert labelled[1] == pytest.approx(bare[1], abs=2)

    def test_a_callout_near_the_edge_is_nudged_inside_rather_than_clipped(self, qt_app) -> None:
        # Ink stopping short of the window edge is the proof: ink that reaches the
        # edge exactly is a card whose last words the window cut off.
        left, _, right, _ = ink_box(
            render(
                [
                    {
                        "type": "callout",
                        "target": {"type": "norm_rect", "x": 0.97, "y": 0.02, "w": 0.02, "h": 0.02},
                        "text": "this control is over here on the far right of the screen",
                    }
                ]
            )
        )
        assert right < 1536
        # Nudged, not shrunk: the whole card is still on screen.
        assert right - left > 150
