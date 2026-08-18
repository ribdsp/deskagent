"""Which windows the model is told about, and in what order.

This list is the cheap answer to "what am I looking at" -- it costs no screenshot
and no vision tokens. Everything asserted here was observed on a real desktop
first: an NVIDIA overlay claiming to be a window, a cloaked "Windows Input
Experience" that is titled but not on screen, five minimised applications, and a
Chrome title with a left-to-right mark buried in it that a Windows console refuses
to print.

The platform calls themselves are not tested here -- ``EnumWindows`` cannot be
faked usefully. What is tested is the judgement applied to whatever the OS hands
back, which is where a mistake would quietly mislead every answer.
"""

from __future__ import annotations

from dataclasses import fields

from deskagent.platformx import windows as windows_backend
from deskagent.platformx.base import (
    CAPABILITY_LABELS,
    MAX_TITLE_CHARS,
    Capabilities,
    GenericBackend,
    WindowInfo,
    clean_title,
    rank_windows,
)
from deskagent.vision.geometry import Rect

OWN_PID = 4242


def window(
    title: str = "Mixxx",
    *,
    process: str = "mixxx.exe",
    pid: int = 100,
    rect: Rect | None = None,
    active: bool = False,
    minimised: bool = False,
) -> WindowInfo:
    return WindowInfo(
        title=title,
        process=process,
        pid=pid,
        rect=Rect(0, 0, 800, 600) if rect is None else rect,
        is_active=active,
        is_minimised=minimised,
    )


def titles(windows: tuple[WindowInfo, ...]) -> list[str]:
    return [w.title for w in windows]


class TestWhatIsHidden:
    def test_deskagents_own_windows_are_never_listed(self) -> None:
        # The overlay and the orb are always on top and always enumerated. Left in,
        # they would teach the model that the user is using deskagent, whatever else
        # is open.
        listed = rank_windows(
            [
                window("deskagent overlay", process="python.exe", pid=OWN_PID),
                window("Mixxx", pid=100),
            ],
            own_pid=OWN_PID,
        )
        assert titles(listed) == ["Mixxx"]

    def test_untitled_windows_are_dropped(self) -> None:
        # A desktop carries hundreds of message-only windows; 293 top-level windows
        # on the machine this was written on, of which 11 had a title.
        listed = rank_windows(
            [window(""), window("   "), window("Blender", pid=101)],
            own_pid=OWN_PID,
        )
        assert titles(listed) == ["Blender"]

    def test_zero_sized_windows_are_dropped(self) -> None:
        listed = rank_windows(
            [window("ghost", rect=Rect(0, 0, 0, 0)), window("Blender", pid=101)],
            own_pid=OWN_PID,
        )
        assert titles(listed) == ["Blender"]

    def test_the_same_window_twice_is_listed_once(self) -> None:
        listed = rank_windows([window("Mixxx"), window("Mixxx")], own_pid=OWN_PID)
        assert titles(listed) == ["Mixxx"]

    def test_two_windows_of_one_application_are_both_listed(self) -> None:
        # Two Explorer windows or two browser windows are a normal thing to be
        # asked about, so the identity is the title, not the process.
        listed = rank_windows(
            [window("Downloads", pid=7), window("Documents", pid=7)],
            own_pid=OWN_PID,
        )
        assert sorted(titles(listed)) == ["Documents", "Downloads"]


class TestOrder:
    def test_the_focused_window_comes_first_even_when_small(self) -> None:
        listed = rank_windows(
            [
                window("Chrome", pid=1, rect=Rect(0, 0, 1920, 1080)),
                window("Mixxx", pid=2, rect=Rect(0, 0, 400, 300), active=True),
            ],
            own_pid=OWN_PID,
        )
        assert titles(listed)[0] == "Mixxx"

    def test_windows_on_screen_outrank_minimised_ones(self) -> None:
        # A minimised window is worth knowing about and is never the answer to
        # "what am I looking at".
        listed = rank_windows(
            [
                window("Spotify", pid=1, rect=Rect(0, 0, 1920, 1080), minimised=True),
                window("Mixxx", pid=2, rect=Rect(0, 0, 400, 300)),
            ],
            own_pid=OWN_PID,
        )
        assert titles(listed) == ["Mixxx", "Spotify"]

    def test_the_bigger_window_comes_first_among_equals(self) -> None:
        listed = rank_windows(
            [
                window("Notes", pid=1, rect=Rect(0, 0, 300, 200)),
                window("Blender", pid=2, rect=Rect(0, 0, 1600, 900)),
            ],
            own_pid=OWN_PID,
        )
        assert titles(listed) == ["Blender", "Notes"]

    def test_the_limit_keeps_the_windows_that_matter(self) -> None:
        crowd = [window(f"win{i}", pid=i, rect=Rect(0, 0, 100 + i, 100)) for i in range(20)]
        crowd.append(window("Mixxx", pid=99, rect=Rect(0, 0, 10, 10), active=True))
        listed = rank_windows(crowd, own_pid=OWN_PID, limit=3)
        assert len(listed) == 3
        assert titles(listed)[0] == "Mixxx"

    def test_a_limit_of_zero_lists_nothing(self) -> None:
        listed = rank_windows([window("Mixxx")], own_pid=OWN_PID, limit=0)
        assert listed == ()


class TestTitles:
    def test_the_invisible_mark_a_real_chrome_window_carries_is_removed(self) -> None:
        # Observed live: "‎LANGGANANKU @ ‎Rikoo". Printing it to a cp1252
        # console raises UnicodeEncodeError, which would take down a log line rather
        # than a pixel.
        assert clean_title("‎LANGGANANKU @ ‎Rikoo") == "LANGGANANKU @ Rikoo"

    def test_tabs_and_newlines_become_single_spaces(self) -> None:
        assert clean_title("Untitled\t- \n Notepad") == "Untitled - Notepad"

    def test_a_headline_length_title_is_capped(self) -> None:
        cleaned = clean_title("x" * (MAX_TITLE_CHARS + 50))
        assert len(cleaned) == MAX_TITLE_CHARS

    def test_titles_are_cleaned_before_they_are_compared(self) -> None:
        # Otherwise the same window enumerated twice, once with a bidi mark, is two
        # windows -- and the model is told the user has two copies of one app open.
        listed = rank_windows(
            [window("Rikoo"), window("‎Rikoo")],
            own_pid=OWN_PID,
        )
        assert titles(listed) == ["Rikoo"]


class TestTheGenericBackend:
    def test_no_backend_means_an_empty_list_not_a_crash(self) -> None:
        # Wayland has no API for this at all. The agent reads the empty list as
        # "this platform will not tell me" and spends a capture instead.
        assert GenericBackend().list_windows() == ()


class TestWhatWindowsAdmitsTo:
    """Capabilities must describe this machine, not the operating system.

    Pure Python and ``find_spec``, so this runs on every CI platform.
    """

    def test_the_ui_tree_is_not_promised_without_its_extra(self, monkeypatch) -> None:
        # A "yes" here sends the agent to read_ui_tree, which then fails on the
        # import -- instead of the OCR path that would have worked.
        monkeypatch.setattr(windows_backend, "_available", lambda _module: False)
        capabilities = windows_backend.WindowsBackend().capabilities()

        assert not capabilities.ui_tree
        assert not capabilities.synthetic_input
        assert not capabilities.global_hotkeys
        assert any("comtypes" in note for note in capabilities.notes)

    def test_everything_is_offered_once_the_extras_are_installed(self, monkeypatch) -> None:
        monkeypatch.setattr(windows_backend, "_available", lambda _module: True)
        capabilities = windows_backend.WindowsBackend().capabilities()

        assert capabilities.ui_tree
        assert capabilities.synthetic_input
        assert capabilities.notes == ()

    def test_the_capabilities_that_do_not_depend_on_an_extra_stay_true(self, monkeypatch) -> None:
        monkeypatch.setattr(windows_backend, "_available", lambda _module: False)
        capabilities = windows_backend.WindowsBackend().capabilities()

        # These are Win32 calls deskagent makes itself; no extra can remove them.
        assert capabilities.overlay_excluded_from_capture
        assert capabilities.physical_monitor_rects
        assert capabilities.active_window

    def test_every_flag_is_something_doctor_can_name(self) -> None:
        # A capability added without a label is invisible in ``deskagent doctor``.
        flags = {f.name for f in fields(Capabilities)} - {"notes"}

        assert flags == set(CAPABILITY_LABELS)
