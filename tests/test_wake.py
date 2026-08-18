"""The wake phrase, scored against what a transcriber actually hears.

Two things are tested here and they fail in different ways.

:func:`~deskagent.speech.wake.find_phrase` is pure, so it is tested against real
Whisper output rather than against ideal strings: the name arrives split ("hey desk
agent"), mangled ("hey the skagent"), or wrapped in a sentence, and something in
the room says "hey desk lamp". The scores in these tests are measured, not
imagined, which is what makes them worth writing down -- they are the evidence for
the shipped ``min_score`` of 82 and against the scorers that were tried first.

:class:`~deskagent.speech.wake.WakeListener` is tested for the sequencing, which is
where the consequences a user would notice live:

* the microphone is **closed** before the turn starts, because one device cannot
  feed a wake listener and a question at once
* nothing said while deskagent is speaking, or just after, is transcribed -- that
  is how it avoids waking on its own answer
* the room is transcribed **locally** whatever ``speech.stt.backend`` says
* a dead device stops it once, with one line, rather than fifty times a second
* a turn that fails does not also cost the user the wake word

The real :func:`~deskagent.speech.mic.record` and the real
:class:`~deskagent.speech.vad.UtteranceTracker` run throughout. The frames are
fake; the logic under them is the shipped logic.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncIterator, Callable

import numpy as np
import pytest

from deskagent import __main__ as cli
from deskagent.config import Settings, SpeechConfig, VadConfig, WakeConfig
from deskagent.speech.audio import Audio, frame_bytes
from deskagent.speech.mic import MicrophoneUnavailable
from deskagent.speech.stt.base import SttError, TranscriberUnavailable, Transcript
from deskagent.speech.vad import UtteranceTracker
from deskagent.speech.wake import (
    MAX_LEAD_WORDS,
    WINDOW_SLACK,
    WakeListener,
    WakeMatch,
    find_phrase,
)

RATE = 16_000
FRAME = frame_bytes(RATE)  # 640 bytes = 20ms of 16-bit mono
FRAME_S = 0.02
QUIET = bytes(FRAME)
LOUD = np.full(FRAME // 2, 8192, dtype="<i2").tobytes()

# Short thresholds so one utterance fits in a readable script.
BRISK = VadConfig(start_ms=40, silence_ms=100, min_utterance_ms=50)
SPOKEN = (LOUD,) * 10 + (QUIET,) * 6  # one complete utterance, ended by silence

PHRASE = "hey deskagent"
HEARD = Transcript(PHRASE)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class Clock:
    """A clock that moves when audio does, because that is what a frame is.

    Advanced by :class:`FakeMic` per frame rather than by the test, so "the
    cooldown expired" means the same thing here as it does on a real device: time
    passed while somebody was talking.
    """

    def __init__(self, at: float = 0.0) -> None:
        self.now = at

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Ears:
    """A detector that calls any non-silent frame speech."""

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        return any(frame)


class FakeMic:
    """A microphone that reads one script across many recordings.

    The cursor is the point. :meth:`WakeListener.run` calls
    :func:`~deskagent.speech.mic.record` once per utterance and each call asks for
    ``frames()`` again -- against a real device that continues consuming the same
    stream, so a fake that restarted its script would make every utterance a repeat
    of the first and hide every bug in the loop.
    """

    def __init__(
        self,
        *script: bytes,
        fail_on_open: Exception | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.script = list(script)
        self.fail_on_open = fail_on_open
        self.clock = clock
        self.at = 0
        self.sample_rate = RATE
        self.is_open = False
        self.opens = 0
        self.closes = 0

    def tracker(self) -> UtteranceTracker:
        return UtteranceTracker(Ears(), BRISK, sample_rate=self.sample_rate)

    def open(self) -> None:
        self.opens += 1
        if self.fail_on_open is not None:
            raise self.fail_on_open
        self.is_open = True

    def close(self) -> None:
        self.closes += 1
        self.is_open = False

    async def frames(self) -> AsyncIterator[bytes]:
        while self.at < len(self.script):
            frame = self.script[self.at]
            self.at += 1
            if self.clock is not None:
                self.clock.advance(FRAME_S)
            await asyncio.sleep(0)
            yield frame


class FakeTranscriber:
    name = "fake-ears"

    def __init__(self, *replies: Transcript | Exception) -> None:
        self.replies = list(replies)
        self.heard: list[Audio] = []
        self.closed = 0

    async def transcribe(self, audio: Audio, *, language: str | None = None) -> Transcript:
        self.heard.append(audio)
        reply = self.replies.pop(0) if self.replies else Transcript()
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def aclose(self) -> None:
        self.closed += 1


class Turns:
    """A turn that remembers what woke it, and can do one thing afterwards."""

    def __init__(self, *, then: Callable[[], None] | None = None) -> None:
        self.woken: list[WakeMatch] = []
        self._then = then

    async def __call__(self, match: WakeMatch) -> None:
        self.woken.append(match)
        if self._then is not None:
            self._then()


async def _unreachable(match: WakeMatch) -> None:
    raise AssertionError(f"should not have woken: {match!r}")


def wake(
    *script: bytes,
    transcripts: tuple[Transcript | Exception, ...] = (HEARD,),
    config: WakeConfig | None = None,
    clock: Clock | None = None,
    is_speaking: Callable[[], bool] | None = None,
    **mic: object,
) -> tuple[WakeListener, FakeMic, FakeTranscriber]:
    microphone = FakeMic(*script, clock=clock, **mic)  # type: ignore[arg-type]
    transcriber = FakeTranscriber(*transcripts)
    listener = WakeListener(
        microphone,  # type: ignore[arg-type]
        transcriber,  # type: ignore[arg-type]
        config if config is not None else WakeConfig(phrases=[PHRASE], cooldown_ms=0),
        is_speaking=is_speaking,
        clock=clock if clock is not None else Clock(),
    )
    return listener, microphone, transcriber


# ---------------------------------------------------------------------------
# Hearing the phrase in what was actually transcribed
# ---------------------------------------------------------------------------
class TestThePhraseSaidWell:
    def test_the_phrase_on_its_own_wakes_it(self):
        match = find_phrase("hey deskagent", [PHRASE])

        assert match.woke
        assert match.phrase == PHRASE
        assert match.score == 100
        assert match.question == ""

    def test_capitals_and_punctuation_do_not_matter(self):
        # Whether Whisper writes "Hey, DeskAgent!" or "hey deskagent" is a coin
        # toss, and the same words have to score the same either way.
        assert find_phrase("Hey, DeskAgent!", [PHRASE]).score == 100
        assert find_phrase("HEY DESKAGENT", [PHRASE]).score == 100

    def test_any_of_the_configured_phrases_wakes_it(self):
        phrases = ["hey deskagent", "hai deskagent"]

        assert find_phrase("hai deskagent", phrases).phrase == "hai deskagent"
        assert find_phrase("hey deskagent", phrases).phrase == "hey deskagent"

    def test_a_phrase_in_another_language_works_the_same(self):
        # The reason this pipeline was chosen over a trained wake-word model: the
        # phrase is text, so it can be anything the user can say and Whisper can
        # spell -- in any language, changed from Settings, working next utterance.
        match = find_phrase("hai deskagent apa ini", ["hai deskagent"])

        assert match.woke
        assert match.question == "apa ini"


class TestWhatWasAskedAfterIt:
    def test_the_rest_of_the_breath_is_kept_as_the_question(self):
        # "hey deskagent, what does this do?" is one breath. Asking the user to
        # say the second half again would be a worse app.
        match = find_phrase("hey deskagent, what does this do?", [PHRASE])

        assert match.question == "what does this do?"

    def test_the_question_keeps_its_own_spelling_and_punctuation(self):
        match = find_phrase("Hey DeskAgent -- what does the CUE button do?", [PHRASE])

        assert match.question == "what does the CUE button do?"

    def test_the_phrase_alone_asks_nothing(self):
        assert find_phrase("hey deskagent.", [PHRASE]).question == ""

    def test_a_question_after_a_mishearing_survives_it(self):
        match = find_phrase("hey desk agent, what does this fader do?", [PHRASE])

        assert match.woke
        assert match.question == "what does this fader do?"


class TestWhatWhisperGetsWrong:
    def test_the_name_split_in_two_still_wakes_it(self):
        # The mishearing that actually happens, and the reason for WINDOW_SLACK.
        match = find_phrase("hey desk agent", [PHRASE])

        assert match.woke
        assert 95 <= match.score < 100

    def test_a_mangled_name_still_wakes_it_at_the_shipped_tolerance(self):
        match = find_phrase("hey the skagent", [PHRASE], min_score=WakeConfig().min_score)

        assert match.woke
        assert 82 <= match.score < 90

    def test_a_plural_is_forgiven(self):
        assert find_phrase("hey desk agents", [PHRASE]).woke

    def test_a_word_or_two_before_the_phrase_is_forgiven(self):
        # Whisper prepends "erm" and "so" to about one utterance in five.
        match = find_phrase("so erm hey deskagent what is this", [PHRASE])

        assert match.woke
        assert match.question == "what is this"

    def test_the_wrong_first_word_still_wakes_it_and_that_is_the_deal(self):
        # Measured, and accepted rather than fixed: in a two-word phrase the name
        # is most of the string, so swapping the short word for another short word
        # only costs about 17 points ("a deskagent" scores 83). The same tolerance
        # is what lets "hey the skagent" through, and that one is Whisper's most
        # common mishearing of the name. Tightening min_score until "a deskagent"
        # failed would cost more wakes than it saved.
        assert find_phrase("a deskagent hey", [PHRASE]).woke
        # The phrase is still two words for a reason: the name alone is not enough.
        assert not find_phrase("deskagent", [PHRASE]).woke


class TestWhatMustNotWakeIt:
    def test_a_desk_lamp_is_not_a_wake_word(self):
        # The one the design was measured against. Scoring the whole string with
        # partial_ratio puts this at 82 -- exactly the shipped tolerance -- which
        # is why the phrase is scored on a window of words instead.
        match = find_phrase("hey desk lamp", [PHRASE])

        assert not match.woke
        assert 70 <= match.score < 82

    def test_a_sentence_about_a_desk_lamp_is_not_either(self):
        assert not find_phrase("turn off the desk lamp please", [PHRASE]).woke
        assert not find_phrase("hey desk lamp is off", [PHRASE]).woke

    def test_a_greeting_to_somebody_else_is_not_a_wake_word(self):
        assert not find_phrase("hey there", [PHRASE]).woke
        assert not find_phrase("ok deskagent", [PHRASE]).woke
        assert not find_phrase("they ask agent", [PHRASE]).woke

    def test_the_name_on_its_own_is_not_enough(self):
        # Said in a sentence about the app, "deskagent" alone should not start a
        # turn; the phrase is two words for exactly this reason.
        assert not find_phrase("deskagent", [PHRASE]).woke

    def test_the_phrase_late_in_a_sentence_does_not_wake_it(self):
        # What MAX_LEAD_WORDS is for: somebody talking about deskagent rather
        # than to it.
        match = find_phrase("the other day i said hey deskagent to a friend", [PHRASE])

        assert not match.woke
        assert match.score < 60

    def test_nothing_said_is_not_a_wake(self):
        assert find_phrase("", [PHRASE]) == WakeMatch()
        assert find_phrase("...!?", [PHRASE]) == WakeMatch()

    def test_no_phrases_configured_never_wakes(self):
        assert not find_phrase("hey deskagent", []).woke

    def test_a_phrase_with_no_words_in_it_is_skipped(self):
        # Not reachable through config, which rejects short phrases, but a caller
        # passing punctuation should get a miss rather than a crash.
        assert not find_phrase("hey deskagent", ["!!!"]).woke


class TestTheTolerance:
    def test_the_default_is_the_one_that_ships(self):
        # Two defaults for one number is one too many: this function and the
        # config have to agree, or the tested behaviour is not the shipped one.
        default = inspect.signature(find_phrase).parameters["min_score"].default

        assert default == WakeConfig().min_score

    def test_a_lower_tolerance_accepts_more(self):
        assert not find_phrase("ok deskagent", [PHRASE]).woke
        assert find_phrase("ok deskagent", [PHRASE], min_score=75).woke

    def test_a_higher_tolerance_demands_the_phrase_exactly(self):
        assert find_phrase("hey desk agent", [PHRASE]).woke
        assert not find_phrase("hey desk agent", [PHRASE], min_score=98).woke

    def test_a_near_miss_reports_its_score_without_the_phrase(self):
        # What a user debugging their own phrase needs: "best 76%" says raise the
        # tolerance or pick a phrase Whisper can spell. A score is not a wake, so
        # the phrase is left empty.
        match = find_phrase("hey desk lamp", [PHRASE])

        assert match.score > 0
        assert match.phrase == ""
        assert match.question == ""
        assert not match.woke

    def test_the_best_of_several_phrases_is_the_one_reported(self):
        match = find_phrase("hey deskagent", ["hey desk agent", "hey deskagent"])

        assert match.phrase == "hey deskagent"
        assert match.score == 100

    def test_the_constants_are_the_documented_ones(self):
        # Judgements, not measurements: three words of lead-in, one word of slack
        # either side of the phrase length.
        assert MAX_LEAD_WORDS == 3
        assert WINDOW_SLACK == 1


# ---------------------------------------------------------------------------
# Listening to the room
# ---------------------------------------------------------------------------
class TestWaking:
    async def test_the_phrase_starts_a_turn(self):
        listener, _mic, _t = wake(*SPOKEN)
        turns = Turns()

        await listener.run(turns)

        assert [match.phrase for match in turns.woken] == [PHRASE]
        assert listener.woke == 1

    async def test_the_question_reaches_the_turn(self):
        listener, _mic, _t = wake(
            *SPOKEN, transcripts=(Transcript("hey deskagent, what is this?"),)
        )
        turns = Turns()

        await listener.run(turns)

        assert turns.woken[0].question == "what is this?"

    async def test_the_device_is_handed_over_before_the_turn_begins(self):
        # The whole reason the listener owns its own microphone. Two streams on
        # one device is how you get half a question in each, so the turn only
        # starts once this one has let go.
        listener, mic, _t = wake(*SPOKEN)
        held: list[bool] = []

        async def turn(_match: WakeMatch) -> None:
            held.append(mic.is_open)

        await listener.run(turn)

        assert held == [False]
        assert mic.opens == mic.closes  # never left open across a turn

    async def test_it_keeps_listening_after_something_that_was_not_the_phrase(self):
        listener, _mic, _t = wake(*(SPOKEN * 2), transcripts=(Transcript("what time is it"), HEARD))
        turns = Turns()

        await listener.run(turns)

        assert len(turns.woken) == 1
        assert (listener.transcribed, listener.woke) == (2, 1)

    async def test_it_keeps_listening_after_a_turn(self):
        listener, mic, _t = wake(*(SPOKEN * 2), transcripts=(HEARD, HEARD))
        turns = Turns()

        await listener.run(turns)

        assert len(turns.woken) == 2
        # Opened and closed in pairs, which is what keeps the microphone
        # indicator honest about when deskagent is listening.
        assert mic.opens == mic.closes >= 2
        assert mic.is_open is False

    async def test_a_quiet_room_is_never_transcribed(self):
        # The VAD is the gate. Without it every door closing near the microphone
        # would cost a Whisper run, and the fan would tell the user about it.
        listener, _mic, transcriber = wake(*(QUIET,) * 50)

        await listener.run(_unreachable)

        assert transcriber.heard == []
        assert (listener.transcribed, listener.woke) == (0, 0)

    async def test_noise_too_short_to_be_a_phrase_is_dropped(self):
        listener, _mic, transcriber = wake(*((LOUD,) * 2 + (QUIET,) * 10))

        await listener.run(_unreachable)

        assert transcriber.heard == []


class TestNotWakingOnItsOwnVoice:
    async def test_nothing_is_transcribed_while_deskagent_is_speaking(self):
        # The answer coming out of the speakers is the loudest thing in the room
        # and it says the app's name a lot.
        listener, _mic, transcriber = wake(*SPOKEN, is_speaking=lambda: True)

        await listener.run(_unreachable)

        assert transcriber.heard == []
        assert listener.ignored == 1

    async def test_the_mute_can_be_turned_off(self):
        # Headphones, or a user who would rather be able to interrupt.
        listener, _mic, transcriber = wake(
            *SPOKEN,
            config=WakeConfig(phrases=[PHRASE], cooldown_ms=0, mute_while_speaking=False),
            is_speaking=lambda: True,
        )
        turns = Turns()

        await listener.run(turns)

        assert len(transcriber.heard) == 1
        assert len(turns.woken) == 1

    async def test_a_second_wake_inside_the_cooldown_is_ignored(self):
        # The tail of an answer, or a user repeating themselves because the first
        # turn had not started drawing yet.
        listener, _mic, transcriber = wake(
            *(SPOKEN * 2),
            transcripts=(HEARD, HEARD),
            config=WakeConfig(phrases=[PHRASE], cooldown_ms=5_000),
            clock=Clock(),
        )
        turns = Turns()

        await listener.run(turns)

        assert len(turns.woken) == 1
        assert len(transcriber.heard) == 1  # the second was not even transcribed
        assert listener.ignored == 1

    async def test_the_cooldown_expires(self):
        listener, _mic, _t = wake(
            *(SPOKEN * 2),
            transcripts=(HEARD, HEARD),
            config=WakeConfig(phrases=[PHRASE], cooldown_ms=100),
            clock=Clock(),
        )
        turns = Turns()

        await listener.run(turns)

        # The second utterance is over 300ms of audio, so by the time it ends the
        # 100ms cooldown is long over.
        assert len(turns.woken) == 2

    async def test_the_cooldown_is_timed_from_the_end_of_the_turn(self):
        # Not from the start: a turn that took ten seconds to answer out loud is
        # exactly when the tail of that answer is still in the air.
        clock = Clock()
        listener, _mic, _t = wake(
            *(SPOKEN * 2),
            transcripts=(HEARD, HEARD),
            config=WakeConfig(phrases=[PHRASE], cooldown_ms=1_000),
            clock=clock,
        )
        turns = Turns(then=lambda: clock.advance(10.0))  # ten seconds of talking

        await listener.run(turns)

        assert len(turns.woken) == 1

    async def test_no_cooldown_configured_means_no_wait(self):
        listener, _mic, _t = wake(*(SPOKEN * 2), transcripts=(HEARD, HEARD))
        turns = Turns()

        await listener.run(turns)

        assert len(turns.woken) == 2


class TestStopping:
    async def test_stopping_before_it_starts_never_opens_the_device(self):
        listener, mic, _t = wake(*SPOKEN)
        listener.stop()

        await listener.run(_unreachable)

        assert mic.opens == 0

    async def test_stopping_ends_the_loop_and_closes_the_device(self):
        listener, mic, _t = wake(*(QUIET,) * 500)
        task = asyncio.create_task(listener.run(_unreachable))
        await asyncio.sleep(0)  # let it open the device and start reading

        assert listener.is_running is True
        listener.stop()
        await task

        assert mic.is_open is False
        assert mic.closes == 1

    async def test_the_turn_can_stop_it(self):
        # The orb's "stop listening" toggle, reached from inside a turn.
        listener, mic, _t = wake(*(SPOKEN * 2), transcripts=(HEARD, HEARD))
        turns = Turns(then=lambda: listener.stop())

        await listener.run(turns)

        assert len(turns.woken) == 1
        assert mic.closes == 1

    async def test_closing_lets_go_of_the_device_and_the_model(self):
        listener, mic, transcriber = wake(*SPOKEN)

        await listener.aclose()

        assert mic.closes == 1
        assert transcriber.closed == 1
        assert listener.is_running is False


class TestWhenSomethingFails:
    async def test_a_device_that_will_not_open_stops_it_once(self, caplog):
        # Not retried: a device that will not open will not open fifty times a
        # second either, and the log would be the only thing that grew.
        listener, mic, _t = wake(
            *SPOKEN, fail_on_open=MicrophoneUnavailable("install deskagent[voice]")
        )

        with caplog.at_level(logging.ERROR, logger="deskagent.speech.wake"):
            await listener.run(_unreachable)

        assert mic.opens == 1
        assert mic.closes == 1  # the finally ran even though open() raised
        assert "gave up" in caplog.text
        assert "orb still works" in caplog.text  # push-to-talk is unaffected

    async def test_a_missing_offline_model_stops_it_once(self, caplog):
        # There is no point listening to a room with nothing to transcribe it.
        listener, mic, _t = wake(
            *SPOKEN, transcripts=(TranscriberUnavailable("install deskagent[wakeword]"),)
        )

        with caplog.at_level(logging.ERROR, logger="deskagent.speech.wake"):
            await listener.run(_unreachable)

        assert "gave up" in caplog.text
        assert mic.closes == 1

    async def test_one_failed_transcription_is_survived(self, caplog):
        # A model that fails on one utterance usually manages the next, and the
        # alternative is an app that stopped listening without saying so.
        listener, _mic, _t = wake(*(SPOKEN * 2), transcripts=(SttError("out of memory"), HEARD))
        turns = Turns()

        with caplog.at_level(logging.WARNING, logger="deskagent.speech.wake"):
            await listener.run(turns)

        assert len(turns.woken) == 1
        assert "could not check" in caplog.text

    async def test_a_turn_that_fails_does_not_cost_the_wake_word(self, caplog):
        # The turn has its own way of telling the user something went wrong.
        # Losing the wake word as well would turn one bad answer into an app that
        # stopped listening.
        listener, _mic, _t = wake(*(SPOKEN * 2), transcripts=(HEARD, HEARD))
        tries = 0

        async def failing_turn(_match: WakeMatch) -> None:
            nonlocal tries
            tries += 1
            raise RuntimeError("the provider hung up")

        with caplog.at_level(logging.ERROR, logger="deskagent.speech.wake"):
            await listener.run(failing_turn)

        assert tries == 2
        assert "failed" in caplog.text

    async def test_a_cancelled_turn_stops_the_listener(self):
        # Shutdown, not an error: swallowing the cancellation would keep the
        # microphone open past the last window.
        listener, _mic, _t = wake(*(SPOKEN * 2), transcripts=(HEARD, HEARD))

        async def cancelled_turn(_match: WakeMatch) -> None:
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await listener.run(cancelled_turn)


class TestWhatItSaysAboutItself:
    async def test_the_phrases_are_named_for_the_banner(self):
        listener, _mic, _t = wake(config=WakeConfig(phrases=["hey deskagent", "hai deskagent"]))

        assert listener.phrases == '"hey deskagent" or "hai deskagent"'

    async def test_the_phrases_are_logged_when_it_starts(self, caplog):
        listener, _mic, _t = wake(*(QUIET,) * 4)

        with caplog.at_level(logging.INFO, logger="deskagent.speech.wake"):
            await listener.run(_unreachable)

        assert "hey deskagent" in caplog.text

    async def test_waking_is_logged_with_its_score(self, caplog):
        listener, _mic, _t = wake(*SPOKEN, transcripts=(Transcript("hey desk agent"),))

        with caplog.at_level(logging.INFO, logger="deskagent.speech.wake"):
            await listener.run(Turns())

        assert "woken by 'hey deskagent'" in caplog.text
        assert "96%" in caplog.text

    async def test_what_did_not_wake_it_is_never_logged(self, caplog):
        # Everything said near the microphone passes through that line, and a log
        # file is something people paste into bug reports.
        secret = "my password is hunter2"
        listener, _mic, _t = wake(*SPOKEN, transcripts=(Transcript(secret),))

        with caplog.at_level(logging.DEBUG, logger="deskagent.speech.wake"):
            await listener.run(_unreachable)

        assert "hunter2" not in caplog.text
        assert "password" not in caplog.text
        assert "4 word(s)" in caplog.text  # the count, the score, and no more

    async def test_the_counters_explain_the_two_complaints(self):
        # "it never hears me" and "it keeps waking up on the radio" are both
        # answered by these three numbers.
        listener, _mic, _t = wake(*(SPOKEN * 2), transcripts=(Transcript("what time is it"), HEARD))

        await listener.run(Turns())

        assert (listener.transcribed, listener.ignored, listener.woke) == (2, 0, 1)


class TestBuildingFromSettings:
    def test_the_room_is_transcribed_locally_even_when_the_backend_is_cloud(self):
        # The privacy claim, enforced rather than documented. Everything said near
        # the microphone reaches the wake listener, so a cloud transcriber here
        # would mean paying a provider to hear the user's entire day.
        settings = Settings.model_validate({"speech": {"stt": {"backend": "cloud"}}})

        listener = WakeListener.from_settings(settings)

        assert listener.transcriber == "local"

    def test_a_caller_with_a_model_already_loaded_can_share_it(self):
        # Two copies of the same Whisper model in memory is 150MB spent to say
        # the same words twice.
        shared = FakeTranscriber()

        listener = WakeListener.from_settings(Settings(), transcriber=shared)  # type: ignore[arg-type]

        assert listener.transcriber == "fake-ears"

    def test_the_configured_phrases_are_the_ones_listened_for(self):
        settings = Settings.model_validate({"wake": {"phrases": ["hoi deskagent"]}})

        listener = WakeListener.from_settings(settings)

        assert listener.phrases == '"hoi deskagent"'

    def test_nothing_touches_the_device_until_it_runs(self):
        # `deskagent listen` builds this before the orb is shown. Opening the
        # device here would light the microphone indicator while idle.
        listener = WakeListener.from_settings(Settings())

        assert listener.is_running is False

    def test_the_shipped_phrases_are_ones_whisper_can_spell(self):
        # The defaults in config/default.yaml have to survive a transcriber, or
        # the first run is a bad one.
        wake_config = Settings().wake

        for spoken in ("hey deskagent", "hai deskagent", "hey desk agent"):
            match = find_phrase(spoken, wake_config.phrases, min_score=wake_config.min_score)
            assert match.woke, spoken


def test_the_frame_size_is_what_every_script_here_assumes():
    # If the frame size ever changes, every script in this file feeds the tracker
    # frames of the wrong size and nothing is ever heard -- with no error to show
    # for it, which is the worst kind of test failure.
    assert frame_bytes(SpeechConfig().sample_rate) == FRAME


# ---------------------------------------------------------------------------
# Wired into `deskagent listen`
# ---------------------------------------------------------------------------
class FakeSession:
    """A session that records what the wake phrase asked of it."""

    def __init__(self, *, speaking: bool = False) -> None:
        self.is_speaking = speaking
        self.asked: list[tuple[str, bool]] = []
        self.listens = 0

    async def ask(self, question: str, *, from_voice: bool = False) -> None:
        self.asked.append((question, from_voice))

    async def listen(
        self,
        *,
        until: asyncio.Event | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        self.listens += 1
        if on_level is not None:
            on_level(0.4)


class FakeApp:
    """Only the part of :class:`~deskagent.app.DeskAgentApp` a turn touches."""

    def __init__(self) -> None:
        self.levels: list[float] = []

    def show_level(self, level: float) -> None:
        self.levels.append(level)


class TestWiredIntoTheApp:
    """The two seams in ``deskagent listen`` that decide whether any of this works.

    Small functions, but each one is a whole feature if it is wrong: a listener
    that is never built is a wake phrase that never fires, and a handler that
    ignores the carried-over question is an app that makes you say it twice.
    """

    async def test_the_question_said_in_the_same_breath_is_not_asked_for_again(self):
        session, app = FakeSession(), FakeApp()

        await cli._woken(session, app)(  # type: ignore[arg-type]
            WakeMatch(phrase=PHRASE, score=100, question="what does this do?")
        )

        assert session.asked == [("what does this do?", True)]
        assert session.listens == 0  # the microphone was not opened again

    async def test_the_phrase_on_its_own_opens_the_microphone(self):
        session, app = FakeSession(), FakeApp()

        await cli._woken(session, app)(WakeMatch(phrase=PHRASE, score=100))  # type: ignore[arg-type]

        assert session.listens == 1
        assert session.asked == []

    async def test_the_orb_shows_the_level_when_no_button_is_being_held(self):
        # A turn started by the phrase has nothing being pressed, so the ring is
        # the only sign that deskagent is listening to you right now.
        session, app = FakeSession(), FakeApp()

        await cli._woken(session, app)(WakeMatch(phrase=PHRASE, score=100))  # type: ignore[arg-type]

        assert app.levels == [0.4]

    def test_the_phrase_can_be_turned_off_for_one_run(self):
        parser = cli._build_parser()

        assert parser.parse_args(["listen"]).no_wake is False
        assert parser.parse_args(["listen", "--no-wake"]).no_wake is True

    def test_a_config_that_switched_it_off_builds_no_listener(self):
        settings = Settings.model_validate({"wake": {"enabled": False}})

        assert cli._wake(settings, FakeSession()) is None  # type: ignore[arg-type]

    def test_a_missing_offline_model_is_said_now_rather_than_discovered_later(
        self, monkeypatch, capsys
    ):
        # Without this the listener builds happily and then gives up on the first
        # utterance, which reads as "the wake word does not work" with no reason.
        monkeypatch.setattr(cli.importlib.util, "find_spec", lambda _name: None)

        listener = cli._wake(Settings(), FakeSession())  # type: ignore[arg-type]

        assert listener is None
        printed = capsys.readouterr().err
        assert "deskagent[wakeword]" in printed
        assert "orb" in printed  # and push-to-talk still works

    def test_the_listener_it_builds_hears_locally_and_knows_when_it_speaks(self, monkeypatch):
        monkeypatch.setattr(cli.importlib.util, "find_spec", lambda _name: object())

        listener = cli._wake(Settings(), FakeSession(speaking=True))  # type: ignore[arg-type]

        assert listener is not None
        assert listener.transcriber == "local"
        # The one line that stops deskagent waking on its own answer. Reached into
        # on purpose: dropping the argument breaks nothing that a public API would
        # notice, and the symptom is a conversation with itself.
        assert listener._is_speaking is not None
        assert listener._is_speaking() is True
