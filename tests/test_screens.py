"""Turning what the OS says about monitors into geometry we can trust.

The layout used throughout is this development machine's, because it is the one
that breaks naive code: a 125% laptop panel as primary and a 100% television
placed to the *left*, so its x is negative and Qt's logical packing no longer
matches physical-divided-by-ratio. Qt also names the two screens differently
from the OS -- device name for the panel, EDID friendly name for the TV -- which
is exactly the case the size-based pairing pass exists for.
"""

from __future__ import annotations

import pytest

from deskagent.vision.geometry import Rect
from deskagent.vision.screens import ScreenInfo, attach_physical_rects, build_desktop

# The panel: 1920x1080 of real pixels that Qt reports as 1536x864 at 1.25.
PANEL = ScreenInfo(
    name=r"\\.\DISPLAY1",
    logical=Rect(0, 0, 1536, 864),
    device_pixel_ratio=1.25,
    primary=True,
)
# The television, left of the panel and vertically offset. dpr 1.0, so logical
# and physical agree -- which is why a pairing bug here stays invisible.
TV = ScreenInfo(
    name="2D HD LG TV",
    logical=Rect(-1366, 187, 1366, 768),
    device_pixel_ratio=1.0,
)

OS_RECTS = {
    r"\\.\DISPLAY1": Rect(0, 0, 1920, 1080),
    r"\\.\DISPLAY5": Rect(-1366, 187, 1366, 768),
}


class TestPairing:
    def test_a_matching_name_wins(self) -> None:
        paired = attach_physical_rects([PANEL], {r"\\.\DISPLAY1": Rect(0, 0, 1920, 1080)})
        assert paired[0].physical == Rect(0, 0, 1920, 1080)

    def test_a_friendly_name_is_paired_by_its_size(self) -> None:
        # Qt says "2D HD LG TV", EnumDisplayMonitors says "\\.\DISPLAY5". Only
        # the size connects them, and here it is unambiguous.
        paired = attach_physical_rects([PANEL, TV], OS_RECTS)
        assert paired[0].physical == Rect(0, 0, 1920, 1080)
        assert paired[1].physical == Rect(-1366, 187, 1366, 768)

    def test_names_are_claimed_before_sizes_are_guessed(self) -> None:
        # Two screens of the same physical size, one of which matches by name.
        # The named pairing must not be stolen by the size pass.
        twin = ScreenInfo(name="ACME 24", logical=Rect(1920, 0, 1920, 1080))
        rects = {
            r"\\.\DISPLAY1": Rect(0, 0, 1920, 1080),
            r"\\.\DISPLAY2": Rect(1920, 0, 1920, 1080),
        }
        panel_100 = ScreenInfo(name=r"\\.\DISPLAY1", logical=Rect(0, 0, 1920, 1080))
        paired = attach_physical_rects([panel_100, twin], rects)
        assert paired[0].physical == Rect(0, 0, 1920, 1080)
        assert paired[1].physical == Rect(1920, 0, 1920, 1080)

    def test_an_ambiguous_size_is_left_to_be_derived(self) -> None:
        # Two unnamed screens, two identically sized rects: nothing distinguishes
        # them, and guessing would move every annotation on one monitor.
        a = ScreenInfo(name="TV A", logical=Rect(0, 0, 1366, 768))
        b = ScreenInfo(name="TV B", logical=Rect(1366, 0, 1366, 768))
        rects = {
            r"\\.\DISPLAY4": Rect(0, 0, 1366, 768),
            r"\\.\DISPLAY5": Rect(1366, 0, 1366, 768),
        }
        paired = attach_physical_rects([a, b], rects)
        assert [info.physical for info in paired] == [None, None]

    def test_no_os_rects_at_all_changes_nothing(self) -> None:
        paired = attach_physical_rects([PANEL, TV], {})
        assert [info.physical for info in paired] == [None, None]

    def test_a_scaled_screen_is_paired_by_its_physical_size(self) -> None:
        # The size pass has to multiply by the ratio: comparing 1536x864 against
        # a 1920x1080 rect would never match on precisely the screen that matters.
        renamed = ScreenInfo(
            name="Built-in Display",
            logical=Rect(0, 0, 1536, 864),
            device_pixel_ratio=1.25,
        )
        paired = attach_physical_rects([renamed], {r"\\.\DISPLAY1": Rect(0, 0, 1920, 1080)})
        assert paired[0].physical == Rect(0, 0, 1920, 1080)


class TestBuildDesktop:
    def test_the_real_layout(self) -> None:
        desktop = build_desktop(attach_physical_rects([PANEL, TV], OS_RECTS))
        assert desktop.primary_index == 0
        assert desktop.primary.physical == Rect(0, 0, 1920, 1080)
        assert desktop.primary.device_pixel_ratio == 1.25
        # The TV sits to the left, so the desktop starts at a negative x.
        assert desktop.bounding_physical == Rect(-1366, 0, 3286, 1080)

    def test_an_unpaired_screen_falls_back_to_multiplying(self) -> None:
        desktop = build_desktop([PANEL])
        assert desktop.primary.physical == Rect(0, 0, 1920, 1080)

    def test_derivation_cannot_place_a_scaled_screen_that_is_not_at_the_origin(self) -> None:
        # The reason OS rects are asked for at all. Qt packs mixed-DPI screens
        # side by side in *logical* space so they do not overlap; multiplying
        # that logical origin by the ratio lands somewhere no monitor is.
        tv = ScreenInfo(name="2D HD LG TV", logical=Rect(0, 0, 1366, 768))
        panel = ScreenInfo(
            name="Built-in Display",  # not a device name, so no name pairing
            logical=Rect(1366, 0, 1536, 864),
            device_pixel_ratio=1.25,
            primary=True,
        )
        rects = {
            r"\\.\DISPLAY5": Rect(0, 0, 1366, 768),
            r"\\.\DISPLAY1": Rect(1366, 0, 1920, 1080),
        }

        derived = build_desktop([tv, panel])
        assert derived.screen_at(1).physical == Rect(1707.5, 0, 1920, 1080)  # 341px adrift

        paired = build_desktop(attach_physical_rects([tv, panel], rects))
        assert paired.screen_at(1).physical == Rect(1366, 0, 1920, 1080)

    def test_an_empty_screen_is_skipped(self) -> None:
        # Windows briefly reports 0x0 rects while a monitor is waking up.
        blank = ScreenInfo(name="waking up", logical=Rect(0, 0, 0, 0))
        desktop = build_desktop([blank, PANEL])
        assert [screen.name for screen in desktop.screens] == [r"\\.\DISPLAY1"]

    def test_indices_survive_a_skipped_screen(self) -> None:
        # The index has to keep addressing the same screen Qt does, or --screen 1
        # draws on the wrong monitor.
        blank = ScreenInfo(name="waking up", logical=Rect(0, 0, 0, 0))
        desktop = build_desktop([blank, PANEL, TV])
        assert [screen.index for screen in desktop.screens] == [1, 2]

    def test_the_primary_is_tracked_through_a_skip(self) -> None:
        blank = ScreenInfo(name="waking up", logical=Rect(0, 0, 0, 0))
        desktop = build_desktop([blank, TV, PANEL])
        assert desktop.primary.name == r"\\.\DISPLAY1"

    def test_a_desktop_with_no_primary_flag_picks_the_first(self) -> None:
        desktop = build_desktop([TV])
        assert desktop.primary.name == "2D HD LG TV"

    def test_no_screens_at_all(self) -> None:
        with pytest.raises(ValueError, match="no screens"):
            build_desktop([])

    def test_every_screen_empty(self) -> None:
        blank = ScreenInfo(name="waking up", logical=Rect(0, 0, 0, 0))
        with pytest.raises(ValueError, match="every reported screen was empty"):
            build_desktop([blank])
