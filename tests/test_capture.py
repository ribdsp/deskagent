"""Screenshots, and the arithmetic that keeps them pinned to real pixels.

No display is needed: ``Grabber`` is a plain callable, so a fake one returning a
known image lets the geometry, the downscale and the encoding all be asserted
exactly. What is worth testing here is not "does mss work" but the three things
that quietly ruin annotations -- a scale factor derived from the wrong size, a
downscale that drifts off aspect ratio, and a source rect that no longer matches
the image it produced.
"""

from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from deskagent.vision.capture import Capture, ScreenCapturer
from deskagent.vision.geometry import (
    CaptureGeometry,
    DesktopGeometry,
    Point,
    Rect,
    ScreenGeometry,
)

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
    name="2D HD LG TV",
)
DESKTOP = DesktopGeometry((PANEL, TV), primary_index=0)


def _gradient(size: tuple[int, int]) -> Image.Image:
    """A cheap two-axis gradient at any size.

    Built by resizing a 256x256 tile rather than writing pixels, because a
    per-pixel fill of a 1920x1080 grab dominates the runtime of the whole file.
    """
    ramp = Image.linear_gradient("L")
    tile = Image.merge(
        "RGB",
        (ramp, ramp.transpose(Image.Transpose.ROTATE_90), Image.new("L", ramp.size, 0)),
    )
    return tile.resize(size, Image.Resampling.BILINEAR)


class FakeGrabber:
    """Returns an image the size of the rect it was asked for, and records asks."""

    def __init__(self, *, oversample: float = 1.0) -> None:
        self.oversample = oversample
        self.calls: list[Rect] = []

    def __call__(self, rect: Rect) -> Image.Image:
        self.calls.append(rect)
        return _gradient(
            (round(rect.width * self.oversample), round(rect.height * self.oversample))
        )


def capturer(*, oversample: float = 1.0, **kwargs) -> tuple[ScreenCapturer, FakeGrabber]:
    grabber = FakeGrabber(oversample=oversample)
    return ScreenCapturer(desktop=DESKTOP, grab=grabber, **kwargs), grabber


class TestGeometryTracking:
    def test_the_source_rect_is_what_was_asked_for(self) -> None:
        capture, grabber = capturer()
        result = capture.capture_rect(Rect(100, 200, 300, 400))
        assert grabber.calls == [Rect(100, 200, 300, 400)]
        assert result.geometry.source == Rect(100, 200, 300, 400)

    def test_a_fractional_rect_is_rounded_before_grabbing(self) -> None:
        # mss wants whole pixels, and the geometry has to record the rect that was
        # actually grabbed or the scale factor is subtly wrong.
        capture, grabber = capturer()
        result = capture.capture_rect(Rect(10.4, 20.6, 300.5, 400.2))
        assert grabber.calls == [Rect(10, 21, 301, 400)]
        assert result.geometry.source == Rect(10, 21, 301, 400)

    def test_capturing_a_screen_uses_its_physical_rect_not_its_logical_one(self) -> None:
        # The 125% trap: grabbing the logical 1536x864 would silently lose a fifth
        # of the screen and put every annotation 25% off.
        capture, grabber = capturer()
        result = capture.capture_screen(0)
        assert grabber.calls == [Rect(0, 0, 1920, 1080)]
        assert result.geometry.monitor_index == 0

    def test_the_default_screen_is_the_primary_one(self) -> None:
        capture, grabber = capturer()
        capture.capture_screen()
        assert grabber.calls == [PANEL.physical]

    def test_a_screen_with_negative_x_is_captured_where_it_is(self) -> None:
        capture, grabber = capturer()
        result = capture.capture_screen(1)
        assert grabber.calls == [Rect(-1366, 187, 1366, 768)]
        assert result.geometry.monitor_index == 1

    def test_the_whole_desktop_spans_both_monitors(self) -> None:
        capture, grabber = capturer()
        capture.capture_desktop()
        assert grabber.calls == [Rect(-1366, 0, 3286, 1080)]

    def test_the_label_defaults_to_the_screen_name(self) -> None:
        capture, _ = capturer()
        assert capture.capture_screen(1).label == "2D HD LG TV"

    def test_an_unknown_screen_index_is_refused(self) -> None:
        capture, _ = capturer()
        with pytest.raises(KeyError):
            capture.capture_screen(7)

    def test_an_empty_rect_is_refused_rather_than_grabbed(self) -> None:
        capture, grabber = capturer()
        with pytest.raises(ValueError, match="empty rect"):
            capture.capture_rect(Rect(10, 10, 0, 40))
        assert grabber.calls == []


class TestDownscale:
    def test_a_big_screen_comes_back_within_the_limit(self) -> None:
        capture, _ = capturer(max_long_edge=1280)
        result = capture.capture_screen(0)
        assert result.size == (1280, 720)
        assert result.image.size == (1280, 720)
        # The resize resampled real content rather than handing back a blank
        # image, which is the way a downscale bug would otherwise still pass.
        assert len(result.image.convert("RGB").getcolors(maxcolors=1 << 20) or ()) > 1

    def test_a_small_capture_is_never_upscaled(self) -> None:
        # Upscaling costs tokens and adds no detail.
        capture, _ = capturer(max_long_edge=1280)
        result = capture.capture_rect(Rect(0, 0, 400, 300))
        assert result.size == (400, 300)

    def test_a_tall_capture_is_limited_by_its_long_edge(self) -> None:
        capture, _ = capturer(max_long_edge=1000)
        result = capture.capture_rect(Rect(0, 0, 500, 2000))
        assert result.size == (250, 1000)

    def test_the_scale_factor_describes_the_downscale(self) -> None:
        capture, _ = capturer(max_long_edge=1280)
        geometry = capture.capture_screen(0).geometry
        assert geometry.scale_x == pytest.approx(1280 / 1920)
        assert geometry.is_uniform

    def test_a_retina_grab_is_measured_by_the_pixels_it_returned(self) -> None:
        # A macOS grab of a 1000x1000 rect comes back 2000x2000. Deriving the
        # scale from the requested rect instead of the returned image would halve
        # every annotation.
        capture, _ = capturer(oversample=2.0, max_long_edge=4000)
        result = capture.capture_rect(Rect(0, 0, 1000, 1000))
        assert result.size == (2000, 2000)
        assert result.geometry.scale_x == 2.0
        # And the round trip still lands where it started.
        assert result.geometry.image_to_physical(Point(1000, 1000)).as_tuple() == (500.0, 500.0)

    def test_a_retina_grab_is_still_capped(self) -> None:
        capture, _ = capturer(oversample=2.0, max_long_edge=1280)
        result = capture.capture_rect(Rect(0, 0, 1000, 800))
        assert result.size == (1280, 1024)


class TestNormRoundTrip:
    def test_the_centre_of_a_downscaled_capture_is_the_centre_of_the_screen(self) -> None:
        capture, _ = capturer(max_long_edge=1280)
        geometry = capture.capture_screen(0).geometry
        assert geometry.norm_to_physical(0.5, 0.5).as_tuple() == (960.0, 540.0)

    def test_a_fraction_on_the_negative_monitor_resolves_into_that_monitor(self) -> None:
        capture, _ = capturer(max_long_edge=1280)
        geometry = capture.capture_screen(1).geometry
        point = geometry.norm_to_physical(0.5, 0.5)
        assert point.as_tuple() == (-683.0, 571.0)
        assert TV.contains_physical(point)

    def test_a_fraction_of_a_whole_desktop_capture_finds_the_right_screen(self) -> None:
        capture, _ = capturer(max_long_edge=1280)
        geometry = capture.capture_desktop().geometry
        # A quarter of the way across a two-monitor desktop is still the TV.
        left = geometry.norm_to_physical(0.25, 0.5)
        assert DESKTOP.screen_for_physical(left).index == 1
        right = geometry.norm_to_physical(0.9, 0.5)
        assert DESKTOP.screen_for_physical(right).index == 0


class TestEncoding:
    def test_png_is_the_default_and_decodes_back_to_the_same_size(self) -> None:
        capture, _ = capturer()
        result = capture.capture_rect(Rect(0, 0, 40, 30))
        assert result.media_type == "image/png"
        decoded = Image.open(io.BytesIO(result.to_bytes()))
        assert decoded.format == "PNG"
        assert decoded.size == (40, 30)

    def test_jpeg_when_asked_for(self) -> None:
        capture, _ = capturer(image_format="jpeg", jpeg_quality=60)
        result = capture.capture_rect(Rect(0, 0, 40, 30))
        assert result.media_type == "image/jpeg"
        assert Image.open(io.BytesIO(result.to_bytes())).format == "JPEG"

    def test_a_transparent_capture_can_still_be_sent_as_jpeg(self) -> None:
        # JPEG has no alpha channel, so PIL raises on an RGBA image. A capture
        # composited with an overlay can carry one, and refusing to encode it at
        # the moment of upload would kill the turn.
        image = Image.new("RGBA", (8, 6), (255, 0, 0, 128))
        geometry = CaptureGeometry(source=Rect(0, 0, 8, 6), image_width=8, image_height=6)
        capture = Capture(image=image, geometry=geometry, image_format="jpeg")
        assert Image.open(io.BytesIO(capture.to_bytes())).format == "JPEG"

    def test_the_data_url_is_what_an_openai_image_block_expects(self) -> None:
        capture, _ = capturer()
        url = capture.capture_rect(Rect(0, 0, 40, 30)).to_data_url()
        assert url.startswith("data:image/png;base64,")
        payload = url.split(",", 1)[1]
        assert Image.open(io.BytesIO(base64.b64decode(payload))).size == (40, 30)

    def test_bare_base64_is_what_an_anthropic_image_block_expects(self) -> None:
        capture, _ = capturer()
        result = capture.capture_rect(Rect(0, 0, 40, 30))
        assert result.to_base64() == base64.b64encode(result.to_bytes()).decode("ascii")
        assert not result.to_base64().startswith("data:")

    def test_an_unsupported_format_is_refused_at_construction(self) -> None:
        # Better than discovering it at the moment of the first capture.
        with pytest.raises(ValueError, match="unsupported image format"):
            ScreenCapturer(desktop=DESKTOP, grab=FakeGrabber(), image_format="webp")


class TestSaving:
    def test_a_capture_writes_itself_where_told(self, tmp_path) -> None:
        image = Image.new("RGB", (8, 6), "black")
        geometry = CaptureGeometry(source=Rect(0, 0, 8, 6), image_width=8, image_height=6)
        path = Capture(image=image, geometry=geometry).save(tmp_path / "shots", stem="one")
        assert path == tmp_path / "shots" / "one.png"
        assert Image.open(path).size == (8, 6)

    def test_the_extension_follows_the_format(self, tmp_path) -> None:
        image = Image.new("RGB", (8, 6), "black")
        geometry = CaptureGeometry(source=Rect(0, 0, 8, 6), image_width=8, image_height=6)
        capture = Capture(image=image, geometry=geometry, image_format="jpeg")
        assert capture.save(tmp_path, stem="one").suffix == ".jpeg"

    def test_nothing_is_written_unless_save_is_called(self, tmp_path) -> None:
        # Screenshots are the most sensitive thing deskagent touches; the default
        # has to be that they only ever live in memory.
        capture, _ = capturer()
        capture.capture_screen(0)
        assert list(tmp_path.iterdir()) == []
