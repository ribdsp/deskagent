"""Where the global options may be typed.

``-p/--profile`` and ``--log-level`` apply to the whole run, but argparse only
accepts an option at the level that declared it. Declared on the top parser
alone, ``deskagent listen -p mine`` -- the order a person actually types, with
the command first and its options after -- dies with *unrecognized arguments*
and no hint that the same words in the other order would have worked.

So both orders are supported, and that is what these tests hold in place. The
subtle half is the second one: the subcommand's copy of each option must default
to ``SUPPRESS``, or it writes its own ``None`` over a profile given *before* the
subcommand and ``deskagent -p mine listen`` quietly runs against the default
provider instead. That failure is silent -- the wrong endpoint, no error -- which
is exactly the kind this file exists to catch.
"""

from __future__ import annotations

import pytest

from deskagent import __main__ as cli

# Every subcommand, with the smallest valid tail each one needs. ``ask`` takes a
# positional question; the rest take none.
COMMANDS: tuple[tuple[str, list[str]], ...] = (
    ("config", []),
    ("doctor", []),
    ("demo-annotate", []),
    ("ask", ["what is this"]),
    ("listen", []),
)


def parse(argv: list[str]):
    return cli._build_parser().parse_args(argv)


class TestTheProfileOption:
    @pytest.mark.parametrize(("command", "tail"), COMMANDS, ids=[c for c, _ in COMMANDS])
    def test_it_is_accepted_before_the_subcommand(self, command: str, tail: list[str]) -> None:
        assert parse(["-p", "mine", command, *tail]).profile == "mine"

    @pytest.mark.parametrize(("command", "tail"), COMMANDS, ids=[c for c, _ in COMMANDS])
    def test_it_is_accepted_after_the_subcommand(self, command: str, tail: list[str]) -> None:
        # The order that used to fail with "unrecognized arguments: -p mine".
        assert parse([command, *tail, "-p", "mine"]).profile == "mine"

    def test_the_long_spelling_works_in_both_places_too(self) -> None:
        assert parse(["--profile", "mine", "doctor"]).profile == "mine"
        assert parse(["doctor", "--profile", "mine"]).profile == "mine"

    def test_a_profile_given_first_survives_the_subcommand(self) -> None:
        # The regression this file was written for: the subcommand must not
        # overwrite it with its own default.
        assert parse(["-p", "mine", "listen"]).profile == "mine"

    def test_the_later_one_wins_when_it_is_given_twice(self) -> None:
        # Not a case worth designing for, but it should resolve the way every
        # other repeated option does rather than picking surprisingly.
        assert parse(["-p", "first", "doctor", "-p", "second"]).profile == "second"

    def test_no_profile_stays_unset_so_the_default_config_is_used(self) -> None:
        assert parse(["doctor"]).profile is None


class TestTheLogLevelOption:
    def test_it_is_accepted_on_either_side_of_the_subcommand(self) -> None:
        assert parse(["--log-level", "INFO", "listen"]).log_level == "INFO"
        assert parse(["listen", "--log-level", "INFO"]).log_level == "INFO"

    def test_it_stays_unset_when_not_given(self) -> None:
        assert parse(["listen"]).log_level is None

    def test_an_invalid_level_is_still_refused_after_the_subcommand(self) -> None:
        # The choices must travel with the option, not be lost in the copy.
        with pytest.raises(SystemExit):
            parse(["listen", "--log-level", "LOUD"])


class TestTheSubcommandsOwnOptions:
    def test_they_still_work_alongside_a_trailing_profile(self) -> None:
        args = parse(["listen", "--no-wake", "-p", "mine", "--window"])

        assert args.no_wake is True
        assert args.window is True
        assert args.profile == "mine"

    def test_a_question_is_not_eaten_by_the_shared_options(self) -> None:
        args = parse(["ask", "-p", "mine", "what", "am", "I", "looking", "at"])

        assert args.profile == "mine"
        assert args.question == ["what", "am", "I", "looking", "at"]
