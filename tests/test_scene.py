"""Where the annotation actually lands.

This is the layer the whole project's credibility rests on: the model says
"circle the middle of the screenshot" and something has to turn that into a
logical point inside one particular overlay window, on a desktop where one
monitor is scaled 125% and another starts at a negative x. The numbers below are
worked from this machine's real layout, so a regression here reads as an
arithmetic disagreement rather than a vague "annotation looks off".

Chain for the primary panel: norm 0.5 -> physical 960 -> window-local logical
768, because 960 / 1.25 = 768.
"""

from __future__ import annotations

from dataclasses import dataclass

from deskagent.overlay.scene import (
    POINT_EXTENT_PX,
    DrawArrow,
    DrawBadge,
    DrawBox,
    DrawCallout,
    DrawCircle,
    DrawSpotlight,
    DrawUnderline,
    NormResolver,
    Resolved,
    build_scene,
)
from deskagent.overlay.shapes import Target, parse_shapes
from deskagent.vision.geometry import (
    CaptureGeometry,
    DesktopGeometry,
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
    device_pixel_ratio=1.0,
    name="2D HD LG TV",
)
DESKTOP = DesktopGeometry((PANEL, TV), primary_index=0)

# A capture of the panel at 1:1, which is what demo-annotate builds.
PANEL_CAPTURE = CaptureGeometry(source=Rect(0, 0, 1920, 1080), image_width=1920, image_height=1080)
# The same panel downscaled the way a real capture is, to prove the fractions
# survive the resize.
PANEL_DOWNSCALED = CaptureGeometry(
    source=Rect(0, 0, 1920, 1080), image_width=1280, image_height=720
)


def scene_for(payload: object, *, capture: CaptureGeometry = PANEL_CAPTURE, ttl_ms: int = 9000):
    return build_scene(
        parse_shapes(payload),
        resolver=NormResolver(capture),
        desktop=DESKTOP,
        default_ttl_ms=ttl_ms,
    )


def circle(x: float, y: float, **extra: object) -> dict[str, object]:
    return {"type": "circle", "target": {"type": "norm_point", "x": x, "y": y}, **extra}


class TestTheDpiClaim:
    def test_the_centre_of_a_125_percent_screen(self) -> None:
        scene = scene_for([circle(0.5, 0.5)])
        (item,) = scene.items_for(0)
        assert isinstance(item, DrawCircle)
        # 1920 * 0.5 = 960 physical; 960 / 1.25 = 768 logical inside the window.
        assert item.rect.center.as_tuple() == (768.0, 432.0)

    def test_a_downscaled_capture_lands_in_the_same_place(self) -> None:
        # The model never knows the image was resized, so the answer must not
        # depend on it.
        exact = scene_for([circle(0.25, 0.75)])
        resized = scene_for([circle(0.25, 0.75)], capture=PANEL_DOWNSCALED)
        assert exact.items_for(0)[0].rect == resized.items_for(0)[0].rect

    def test_a_point_gets_a_button_sized_extent_in_physical_pixels(self) -> None:
        # 72 physical pixels is 57.6 logical ones at 1.25: the invented extent
        # has to be divided too, or the ring is 25% too big on this screen.
        scene = scene_for([circle(0.5, 0.5)])
        rect = scene.items_for(0)[0].rect
        assert rect.width == POINT_EXTENT_PX / 1.25
        assert rect.height == POINT_EXTENT_PX / 1.25

    def test_the_far_corner_stays_inside_the_window(self) -> None:
        scene = scene_for([{"type": "box", "target": _norm_rect(0.0, 0.0, 1.0, 1.0)}])
        item = scene.items_for(0)[0]
        assert item.rect == Rect(0, 0, 1536, 864)

    def test_a_target_on_the_unscaled_monitor_is_not_divided(self) -> None:
        # Same fraction, different monitor: a global scale factor would put this
        # 25% off. The TV's own ratio is 1.0.
        tv_capture = CaptureGeometry(
            source=Rect(-1366, 187, 1366, 768),
            image_width=1366,
            image_height=768,
            monitor_index=1,
        )
        scene = scene_for([circle(0.5, 0.5)], capture=tv_capture)
        assert scene.items_for(1)[0].rect.center.as_tuple() == (683.0, 384.0)
        assert scene.items_for(0) == ()


class TestSplittingAcrossScreens:
    def test_a_shape_straddling_both_monitors_is_drawn_on_both(self) -> None:
        # The TV ends at x=0 and the panel begins there, so a capture spanning
        # -200..200 with a rect across its middle covers physical -100..100 and
        # belongs to both windows -- each in its own coordinate space, at its own
        # scale factor.
        scene = scene_for(
            [{"type": "box", "target": _norm_rect(0.25, 0.3, 0.5, 0.2)}],
            capture=CaptureGeometry(
                source=Rect(-200, 300, 400, 400), image_width=400, image_height=400
            ),
        )
        assert len(scene.items_for(0)) == 1
        assert len(scene.items_for(1)) == 1

        panel, tv = scene.items_for(0)[0], scene.items_for(1)[0]
        # On the panel it starts 100 physical pixels left of the window, which is
        # 80 logical ones at 1.25, and Qt clips the overhang.
        assert (panel.rect.left, panel.rect.width) == (-80.0, 160.0)
        # On the TV the same 200 physical pixels are 200 logical ones, ending
        # exactly at that window's right edge.
        assert (tv.rect.left, tv.rect.width) == (1266.0, 200.0)
        assert tv.rect.right == 1466.0

    def test_a_spotlight_dims_every_screen(self) -> None:
        # Otherwise the "everything else goes dark" promise is broken on the
        # monitor the target does not happen to be on.
        scene = scene_for([{"type": "spotlight", "target": _norm_rect(0.4, 0.4, 0.2, 0.2)}])
        assert isinstance(scene.items_for(0)[0], DrawSpotlight)
        assert isinstance(scene.items_for(1)[0], DrawSpotlight)

    def test_a_shape_touching_neither_screen_still_gets_drawn_once(self) -> None:
        # A capture whose source has drifted off the desktop should degrade to
        # the nearest monitor, not vanish silently.
        off = CaptureGeometry(source=Rect(6000, 6000, 200, 200), image_width=200, image_height=200)
        scene = scene_for([circle(0.5, 0.5)], capture=off)
        assert scene.item_count == 1


class TestShapeMapping:
    def test_each_shape_becomes_its_own_draw_item(self) -> None:
        scene = scene_for(
            [
                circle(0.5, 0.5),
                {"type": "box", "target": _norm_rect(0.1, 0.1, 0.2, 0.2)},
                {"type": "underline", "target": _norm_rect(0.1, 0.5, 0.2, 0.02)},
                {
                    "type": "arrow",
                    "start": {"type": "norm_point", "x": 0.2, "y": 0.2},
                    "end": {"type": "norm_point", "x": 0.8, "y": 0.8},
                },
                {"type": "callout", "target": _norm_rect(0.3, 0.3, 0.1, 0.1), "text": "here"},
                {"type": "step_badge", "target": _norm_rect(0.6, 0.6, 0.1, 0.1), "number": 3},
            ]
        )
        assert [type(item) for item in scene.items_for(0)] == [
            DrawCircle,
            DrawBox,
            DrawUnderline,
            DrawArrow,
            DrawCallout,
            DrawBadge,
        ]

    def test_an_arrow_keeps_its_two_ends_rather_than_its_bounds(self) -> None:
        # Drawing the bounding box's corners would reverse an arrow pointing
        # up-and-left.
        scene = scene_for(
            [
                {
                    "type": "arrow",
                    "start": {"type": "norm_point", "x": 0.75, "y": 0.75},
                    "end": {"type": "norm_point", "x": 0.25, "y": 0.25},
                }
            ]
        )
        arrow = scene.items_for(0)[0]
        assert isinstance(arrow, DrawArrow)
        assert arrow.start.as_tuple() == (1152.0, 648.0)
        assert arrow.end.as_tuple() == (384.0, 216.0)

    def test_the_callout_carries_its_text_and_the_badge_its_number(self) -> None:
        scene = scene_for(
            [
                {"type": "callout", "target": _norm_rect(0.3, 0.3, 0.1, 0.1), "text": "press this"},
                {"type": "step_badge", "target": _norm_rect(0.6, 0.6, 0.1, 0.1), "number": 7},
            ]
        )
        callout, badge = scene.items_for(0)
        assert isinstance(callout, DrawCallout)
        assert callout.text == "press this"
        assert isinstance(badge, DrawBadge)
        assert badge.number == 7


class TestStyle:
    def test_a_model_estimate_is_marked_estimated(self) -> None:
        # Which is what makes the painter draw it dashed: the user should be able
        # to see the difference between "here" and "about here".
        scene = scene_for([circle(0.5, 0.5)])
        assert scene.items_for(0)[0].style.estimated is True

    def test_an_exact_resolution_is_not(self) -> None:
        scene = build_scene(
            parse_shapes([{"type": "circle", "target": {"type": "ui_id", "id": "e42"}}]),
            resolver=_FakeExactResolver(Rect(100, 100, 40, 20)),
            desktop=DESKTOP,
        )
        assert scene.items_for(0)[0].style.estimated is False

    def test_an_arrow_is_estimated_if_either_end_is(self) -> None:
        scene = build_scene(
            parse_shapes(
                [
                    {
                        "type": "arrow",
                        "start": {"type": "ui_id", "id": "e1"},
                        "end": {"type": "norm_point", "x": 0.5, "y": 0.5},
                    }
                ]
            ),
            resolver=_MixedResolver(),
            desktop=DESKTOP,
        )
        assert scene.items_for(0)[0].style.estimated is True

    def test_the_tone_is_carried_through(self) -> None:
        scene = scene_for([circle(0.5, 0.5, tone="warn")])
        assert scene.items_for(0)[0].style.tone == "warn"

    def test_the_default_ttl_fills_in_and_an_explicit_one_wins(self) -> None:
        scene = scene_for([circle(0.5, 0.5), circle(0.6, 0.6, ttl_ms=2000)], ttl_ms=5000)
        assert [item.style.ttl_ms for item in scene.items_for(0)] == [5000, 2000]
        assert scene.max_ttl_ms == 5000


class TestUnresolved:
    def test_text_is_reported_not_guessed(self) -> None:
        # NormResolver has no OCR, so a text target cannot be placed. Inventing a
        # position here is the failure mode this whole design exists to avoid.
        scene = scene_for([{"type": "circle", "target": {"type": "text", "query": "CUE"}}])
        assert scene.is_empty
        assert scene.unresolved == ("circle: could not find text 'CUE' on screen",)

    def test_a_ui_id_is_reported_with_its_id(self) -> None:
        scene = scene_for([{"type": "circle", "target": {"type": "ui_id", "id": "e42"}}])
        assert "ui element 'e42'" in scene.unresolved[0]

    def test_half_an_arrow_is_no_arrow(self) -> None:
        # A partial arrow points somewhere the model never meant.
        scene = scene_for(
            [
                {
                    "type": "arrow",
                    "start": {"type": "norm_point", "x": 0.1, "y": 0.1},
                    "end": {"type": "text", "query": "PLAY"},
                }
            ]
        )
        assert scene.is_empty
        assert len(scene.unresolved) == 1

    def test_one_bad_shape_does_not_take_the_others_down(self) -> None:
        scene = scene_for(
            [
                circle(0.5, 0.5),
                {"type": "box", "target": {"type": "text", "query": "CUE"}},
                circle(0.2, 0.2),
            ]
        )
        assert scene.item_count == 2
        assert len(scene.unresolved) == 1

    def test_the_reason_names_the_shape_so_the_model_can_retry(self) -> None:
        scene = scene_for([{"type": "spotlight", "target": {"type": "text", "query": "Deck A"}}])
        assert scene.unresolved[0].startswith("spotlight:")
        assert "Deck A" in scene.unresolved[0]

    def test_an_empty_resolution_counts_as_unresolved(self) -> None:
        # A zero-area rect from OCR would otherwise be drawn as an invisible
        # circle and look like the annotation silently failed.
        scene = build_scene(
            parse_shapes([{"type": "circle", "target": {"type": "ui_id", "id": "e9"}}]),
            resolver=_FakeExactResolver(Rect(100, 100, 0, 0)),
            desktop=DESKTOP,
        )
        assert scene.is_empty
        assert len(scene.unresolved) == 1

    def test_an_estimate_describes_the_fraction_it_could_not_place(self) -> None:
        scene = build_scene(
            parse_shapes([circle(0.42, 0.63)]),
            resolver=_NeverResolves(),
            desktop=DESKTOP,
        )
        assert scene.unresolved == ("circle: could not find point (0.42, 0.63) on screen",)


class TestSceneShape:
    def test_every_screen_gets_an_entry_even_when_empty(self) -> None:
        # The overlay manager iterates screens, so a missing key would mean a
        # stale annotation staying on the monitor nothing was drawn on.
        scene = scene_for([circle(0.5, 0.5)])
        assert set(scene.by_screen) == {0, 1}
        assert scene.items_for(1) == ()

    def test_an_unknown_screen_index_is_empty_rather_than_an_error(self) -> None:
        assert scene_for([circle(0.5, 0.5)]).items_for(7) == ()

    def test_max_ttl_of_nothing_is_zero(self) -> None:
        scene = scene_for([{"type": "circle", "target": {"type": "text", "query": "CUE"}}])
        assert scene.max_ttl_ms == 0


def _norm_rect(x: float, y: float, w: float, h: float) -> dict[str, object]:
    return {"type": "norm_rect", "x": x, "y": y, "w": w, "h": h}


@dataclass(frozen=True)
class _FakeExactResolver:
    """Stands in for the grounding layer: everything resolves, nothing is a guess."""

    rect: Rect

    def resolve(self, target: Target) -> Resolved | None:
        return Resolved(self.rect, estimated=False, source="fake")


class _MixedResolver:
    """Exact for ``ui_id``, an estimate for anything else."""

    def resolve(self, target: Target) -> Resolved | None:
        if target.type == "ui_id":
            return Resolved(Rect(100, 100, 40, 20), estimated=False, source="uia")
        return Resolved(Rect(500, 500, 40, 20), estimated=True, source="norm_point")


class _NeverResolves:
    def resolve(self, target: Target) -> Resolved | None:
        return None
