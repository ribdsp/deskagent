"""Coordinate transforms.

The numbers here are not invented: 1920x1080 physical at 125% scaling gives
1536x864 logical, which is the display this project was developed on. Every
"the circle is 25% off" bug shows up as a failure in this file.
"""

from __future__ import annotations

import math

import pytest

from deskagent.vision.geometry import (
    CaptureGeometry,
    DesktopGeometry,
    Point,
    Rect,
    ScreenGeometry,
    clamp,
    fit_within,
    nearest_rect,
    rect_distance,
)

FULL_HD = Rect(0, 0, 1920, 1080)


# ---------------------------------------------------------------------------
# Rect
# ---------------------------------------------------------------------------
def test_rect_edges_and_centre():
    rect = Rect(100, 200, 300, 400)

    assert (rect.left, rect.top, rect.right, rect.bottom) == (100, 200, 400, 600)
    assert rect.center == Point(250, 400)
    assert rect.area == 120_000


def test_rect_from_ltrb_round_trips():
    rect = Rect.from_ltrb(-1920, 0, 0, 1080)

    assert rect == Rect(-1920, 0, 1920, 1080)


def test_rect_rejects_negative_size():
    with pytest.raises(ValueError, match="negative size"):
        Rect(0, 0, -1, 10)


def test_rect_contains_is_right_and_bottom_exclusive():
    rect = Rect(0, 0, 10, 10)

    assert rect.contains(Point(0, 0))
    assert rect.contains(Point(9.99, 9.99))
    assert not rect.contains(Point(10, 5))
    assert not rect.contains(Point(5, 10))


def test_rect_intersection_of_disjoint_rects_is_empty():
    a = Rect(0, 0, 10, 10)
    b = Rect(100, 100, 10, 10)

    assert a.intersection(b).is_empty
    assert not a.intersects(b)


def test_rect_intersection_clips_to_bounds():
    rect = Rect(-50, -50, 200, 200)

    clipped = rect.clamped_to(Rect(0, 0, 100, 100))

    assert clipped == Rect(0, 0, 100, 100)


def test_rect_rounded_never_collapses_a_thin_rect():
    hairline = Rect(10.4, 20.4, 0.2, 0.2)

    rounded = hairline.rounded()

    assert rounded.width >= 1
    assert rounded.height >= 1


def test_rect_transforms_do_not_mutate_the_original():
    rect = Rect(10, 10, 100, 100)

    rect.translated(5, 5)
    rect.scaled(2)
    rect.inflated(20)

    assert rect == Rect(10, 10, 100, 100)


# ---------------------------------------------------------------------------
# fit_within
# ---------------------------------------------------------------------------
def test_fit_within_downscales_full_hd_to_the_capture_limit():
    assert fit_within(1920, 1080, 1280) == (1280, 720)


def test_fit_within_never_upscales():
    assert fit_within(800, 600, 1280) == (800, 600)


def test_fit_within_handles_extreme_aspect_ratios_without_zero_dimensions():
    width, height = fit_within(100, 3000, 1280)

    assert height == 1280
    assert width >= 1


@pytest.mark.parametrize("size", [(0, 100), (100, 0), (-1, 10)])
def test_fit_within_rejects_invalid_sizes(size):
    with pytest.raises(ValueError, match="invalid image size"):
        fit_within(size[0], size[1], 1280)


def test_clamp_rejects_an_empty_range():
    with pytest.raises(ValueError, match="empty range"):
        clamp(1, 10, 0)


# ---------------------------------------------------------------------------
# CaptureGeometry: image / norm <-> physical
# ---------------------------------------------------------------------------
def test_capture_of_full_screen_downscales_and_keeps_the_source_rect():
    capture = CaptureGeometry.for_source(FULL_HD, max_long_edge=1280)

    assert (capture.image_width, capture.image_height) == (1280, 720)
    assert capture.source == FULL_HD
    assert capture.is_uniform
    assert math.isclose(capture.scale_x, 2 / 3, rel_tol=1e-9)


def test_norm_centre_maps_to_the_centre_of_the_captured_region():
    capture = CaptureGeometry.for_source(FULL_HD, max_long_edge=1280)

    assert capture.norm_to_physical(0.5, 0.5) == Point(960, 540)


def test_norm_coordinates_are_relative_to_the_window_not_the_desktop():
    """A window capture must not resolve to desktop-absolute fractions."""
    window = Rect(200, 100, 800, 600)
    capture = CaptureGeometry.for_source(window, max_long_edge=1280)

    # No downscale: the long edge already fits.
    assert (capture.image_width, capture.image_height) == (800, 600)
    assert capture.norm_to_physical(0.5, 0.5) == Point(600, 400)
    assert capture.norm_to_physical(0.0, 0.0) == Point(200, 100)


def test_image_pixel_to_physical_accounts_for_the_downscale():
    capture = CaptureGeometry.for_source(FULL_HD, max_long_edge=1280)

    point = capture.image_to_physical(Point(640, 360))

    assert point.x == pytest.approx(960, abs=0.01)
    assert point.y == pytest.approx(540, abs=0.01)


@pytest.mark.parametrize(
    "source",
    [
        FULL_HD,
        Rect(200, 100, 800, 600),
        Rect(-1920, 0, 1920, 1080),
        Rect(-500, -300, 2560, 1440),
    ],
)
@pytest.mark.parametrize("nx,ny", [(0.0, 0.0), (0.37, 0.62), (0.5, 0.5), (1.0, 1.0)])
def test_norm_physical_round_trip(source, nx, ny):
    capture = CaptureGeometry.for_source(source, max_long_edge=1280)

    back = capture.physical_to_norm(capture.norm_to_physical(nx, ny))

    assert back.x == pytest.approx(nx, abs=1e-9)
    assert back.y == pytest.approx(ny, abs=1e-9)


def test_image_physical_round_trip_stays_sub_pixel():
    capture = CaptureGeometry.for_source(FULL_HD, max_long_edge=1280)

    for x, y in ((0, 0), (1, 1), (639, 359), (1279, 719)):
        back = capture.physical_to_image(capture.image_to_physical(Point(x, y)))
        assert back.x == pytest.approx(x, abs=1e-6)
        assert back.y == pytest.approx(y, abs=1e-6)


def test_out_of_range_model_estimates_are_clamped_to_the_capture():
    capture = CaptureGeometry.for_source(FULL_HD, max_long_edge=1280)

    point = capture.norm_to_physical(1.05, -0.02)

    assert point == Point(1920, 0)


def test_norm_rect_maps_onto_a_physical_region():
    capture = CaptureGeometry.for_source(FULL_HD, max_long_edge=1280)

    rect = capture.norm_rect_to_physical(Rect(0.25, 0.5, 0.25, 0.25))

    assert rect == Rect(480, 540, 480, 270)


def test_negative_origin_monitor_capture_keeps_its_offset():
    left_monitor = Rect(-1920, 0, 1920, 1080)
    capture = CaptureGeometry.for_source(left_monitor, max_long_edge=1280, monitor_index=1)

    point = capture.norm_to_physical(0.5, 0.5)

    assert point == Point(-960, 540)
    assert capture.monitor_index == 1


def test_capture_rejects_an_empty_source():
    with pytest.raises(ValueError, match="empty"):
        CaptureGeometry(Rect(0, 0, 0, 0), 10, 10)


# ---------------------------------------------------------------------------
# Snapping: the fix for unreliable model coordinates
# ---------------------------------------------------------------------------
def test_rect_distance_is_zero_inside_and_euclidean_outside():
    rect = Rect(100, 100, 50, 50)

    assert rect_distance(rect, Point(120, 120)) == 0
    assert rect_distance(rect, Point(100, 70)) == pytest.approx(30)
    assert rect_distance(rect, Point(60, 60)) == pytest.approx(math.hypot(40, 40))


def test_a_near_miss_estimate_snaps_onto_the_button():
    button = Rect(1200, 900, 80, 30)
    estimate = Point(1160, 880)  # 44.7 px away, the classic "floating circle"

    index = nearest_rect(estimate, [button], max_distance=48)

    assert index == 0


def test_a_wild_estimate_does_not_snap():
    button = Rect(1200, 900, 80, 30)

    assert nearest_rect(Point(300, 200), [button], max_distance=48) is None


def test_snapping_prefers_the_smaller_control_over_its_container():
    panel = Rect(1000, 850, 400, 200)
    button = Rect(1200, 900, 80, 30)
    estimate = Point(1210, 910)  # inside both

    index = nearest_rect(estimate, [panel, button], max_distance=48)

    assert index == 1


def test_nearest_rect_ignores_empty_candidates():
    assert nearest_rect(Point(0, 0), [Rect(0, 0, 0, 0)], max_distance=100) is None


def test_nearest_rect_without_a_limit_always_returns_something():
    assert nearest_rect(Point(0, 0), [Rect(5000, 5000, 10, 10)]) == 0


# ---------------------------------------------------------------------------
# ScreenGeometry: physical <-> Qt logical under DPI scaling
# ---------------------------------------------------------------------------
def test_dev_machine_125_percent_scaling_matches_the_probed_logical_size():
    screen = ScreenGeometry.from_physical(0, FULL_HD, device_pixel_ratio=1.25)

    assert screen.logical == Rect(0, 0, 1536, 864)


@pytest.mark.parametrize("ratio", [1.0, 1.25, 1.5, 1.75, 2.0])
def test_physical_logical_round_trip_at_every_common_scale(ratio):
    screen = ScreenGeometry.from_physical(0, FULL_HD, device_pixel_ratio=ratio)

    for x, y in ((0, 0), (1, 1), (960, 540), (1919, 1079)):
        back = screen.logical_to_physical(screen.physical_to_logical(Point(x, y)))
        assert back.x == pytest.approx(x, abs=1e-6)
        assert back.y == pytest.approx(y, abs=1e-6)


def test_annotation_rect_shrinks_by_the_dpi_ratio_for_qt():
    screen = ScreenGeometry.from_physical(0, FULL_HD, device_pixel_ratio=1.25)

    logical = screen.physical_rect_to_logical(Rect(1200, 900, 80, 30))

    assert logical == Rect(960, 720, 64, 24)


def test_screen_rejects_a_non_positive_ratio():
    with pytest.raises(ValueError, match="device_pixel_ratio"):
        ScreenGeometry.from_physical(0, FULL_HD, device_pixel_ratio=0)


# ---------------------------------------------------------------------------
# DesktopGeometry: multi-monitor, including negative coordinates
# ---------------------------------------------------------------------------
def _mixed_desktop() -> DesktopGeometry:
    """Left monitor at negative x and 100%, primary at 125%."""
    left = ScreenGeometry.from_physical(1, Rect(-1920, 0, 1920, 1080), 1.0, name="left")
    primary = ScreenGeometry.from_physical(0, FULL_HD, 1.25, name="primary")
    return DesktopGeometry((primary, left), primary_index=0)


def test_desktop_dispatches_to_the_screen_that_owns_the_point():
    desktop = _mixed_desktop()

    on_primary = desktop.physical_to_logical(Point(100, 100))
    on_left = desktop.physical_to_logical(Point(-100, 500))

    assert on_primary == Point(80, 80)
    assert on_left == Point(-100, 500)


def test_bounding_box_spans_negative_coordinates():
    assert _mixed_desktop().bounding_physical == Rect(-1920, 0, 3840, 1080)


def test_a_point_just_off_the_desktop_falls_back_to_the_nearest_screen():
    desktop = _mixed_desktop()

    screen = desktop.screen_for_physical(Point(1920, 540))

    assert screen.index == 0


def test_a_rect_spanning_two_monitors_reports_both():
    desktop = _mixed_desktop()

    touched = desktop.screens_intersecting(Rect(-100, 400, 400, 200))

    assert {s.index for s in touched} == {0, 1}


def test_a_rect_is_converted_with_the_screen_under_its_centre():
    desktop = _mixed_desktop()

    # Centre at x = -50, so this belongs to the left 100% screen.
    logical = desktop.physical_rect_to_logical(Rect(-200, 400, 300, 100))

    assert logical == Rect(-200, 400, 300, 100)


def test_mixed_dpi_desktops_need_an_explicit_logical_origin():
    """Qt packs screens side by side in logical space, not scaled space."""
    primary = ScreenGeometry.from_physical(0, FULL_HD, 1.25)
    hidpi = ScreenGeometry.from_physical(
        1,
        Rect(1920, 0, 2560, 1440),
        device_pixel_ratio=2.0,
        logical_origin=Point(1536, 0),
    )
    desktop = DesktopGeometry((primary, hidpi))

    assert hidpi.logical == Rect(1536, 0, 1280, 720)
    assert desktop.physical_to_logical(Point(3200, 720)) == Point(2176, 360)


def test_logical_to_physical_can_be_pinned_to_a_screen():
    desktop = _mixed_desktop()

    assert desktop.logical_to_physical(Point(80, 80), screen_index=0) == Point(100, 100)


def test_desktop_requires_at_least_one_screen():
    with pytest.raises(ValueError, match="at least one screen"):
        DesktopGeometry(())


def test_desktop_rejects_a_primary_index_that_does_not_exist():
    screen = ScreenGeometry.from_physical(0, FULL_HD, 1.0)

    with pytest.raises(ValueError, match="no screen has index"):
        DesktopGeometry((screen,), primary_index=3)


# ---------------------------------------------------------------------------
# The full chain: what actually has to be right for a circle to land
# ---------------------------------------------------------------------------
def test_model_estimate_to_qt_paint_rect_at_125_percent():
    """norm point -> physical -> snapped to a real control -> Qt logical rect."""
    desktop = DesktopGeometry.single(FULL_HD, device_pixel_ratio=1.25)
    capture = CaptureGeometry.for_source(FULL_HD, max_long_edge=1280)
    crossfader = Rect(880, 980, 160, 40)  # a real-ish control, physical pixels

    estimate = capture.norm_to_physical(0.47, 0.93)  # model guesses nearby
    index = nearest_rect(estimate, [crossfader], max_distance=48)
    assert index == 0, "the estimate should have snapped onto the control"

    paint = desktop.physical_rect_to_logical(crossfader)

    assert paint == Rect(704, 784, 128, 32)
