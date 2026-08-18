"""One question at a time, and never a state the app cannot leave.

The agent loop is tested in ``test_agent_loop.py``; what is tested here is the
part that decides whether a question is answered at all, and what the user is
told when it is not. Every failure mode below ends with the orb askable again --
that is the property the whole file exists to defend, because an app stuck on
"thinking" cannot be asked anything and looks broken rather than busy.

The voice is a fake throughout. What is being tested is the *sequence* -- listen,
think, speak, and only then let go of the session -- which is where the bugs a
user notices live: an orb that goes idle over the top of its own voice, or an
answer that keeps talking after the next question has started.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable

from deskagent.core import session as session_module
from deskagent.core.agent import Answer
from deskagent.core.events import (
    Answered,
    Asked,
    Event,
    EventBus,
    Failed,
    SessionState,
    StateChanged,
)
from deskagent.core.session import BUSY, NO_MICROPHONE, WENT_WRONG, Session
from deskagent.llm.base import AuthError, ProviderUnavailable, Usage
from deskagent.speech.mic import MicrophoneUnavailable
from deskagent.speech.stt.base import SttError, Transcript
from deskagent.speech.tts.base import TtsError


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeAgent:
    """Answers from a script, or raises from one."""

    def __init__(self, *replies: Answer | Exception, delay: float = 0.0) -> None:
        self.replies = list(replies)
        self.delay = delay
        self.questions: list[str] = []
        self.cleared = 0

    async def ask(self, question: str) -> Answer:
        self.questions.append(question)
        if self.delay:
            await asyncio.sleep(self.delay)
        reply = self.replies.pop(0) if self.replies else Answer(text="ok")
        if isinstance(reply, Exception):
            raise reply
        return reply

    def clear_history(self) -> None:
        self.cleared += 1


class FakeVoice:
    """Hears from a script, and remembers what it was asked to say.

    ``speak_delay`` is what makes barge-in testable: while it is being awaited the
    session is genuinely in the state a real one is in mid-sentence, and ``stop()``
    ends it early exactly as a real speaker does -- by making :meth:`say` return
    ``False``. Set ``deaf_to_stop`` to model the speaker that ignores ``stop``,
    which is the case the timeout exists for.
    """

    def __init__(
        self,
        *heard: Transcript | Exception,
        speak_delay: float = 0.0,
        deaf_to_stop: bool = False,
    ) -> None:
        self.heard = list(heard)
        self.speak_delay = speak_delay
        self.deaf_to_stop = deaf_to_stop
        self.said: list[str] = []
        self.stopped = 0
        self.is_speaking = False
        self.until: asyncio.Event | None = None
        self.say_error: Exception | None = None
        self._quiet: asyncio.Event | None = None

    async def listen(
        self,
        *,
        until: asyncio.Event | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> Transcript:
        self.until = until
        if on_level is not None:
            on_level(0.4)
        item = self.heard.pop(0) if self.heard else Transcript()
        if isinstance(item, Exception):
            raise item
        return item

    async def say(self, text: str) -> bool:
        if self.say_error is not None:
            raise self.say_error
        self._quiet = asyncio.Event()
        self.is_speaking = True
        try:
            if self.speak_delay:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._quiet.wait(), self.speak_delay)
            self.said.append(text)
            return not self._quiet.is_set()
        finally:
            self.is_speaking = False

    def stop(self) -> None:
        self.stopped += 1
        if self._quiet is not None and not self.deaf_to_stop:
            self._quiet.set()


def session(*replies: Answer | Exception, delay: float = 0.0) -> tuple[Session, list[Event]]:
    bus = EventBus()
    seen: list[Event] = []
    bus.subscribe(seen.append)
    return Session(FakeAgent(*replies, delay=delay), bus), seen  # type: ignore[arg-type]


def voiced(
    *replies: Answer | Exception,
    heard: tuple[Transcript | Exception, ...] = (),
    delay: float = 0.0,
    speak_delay: float = 0.0,
    deaf_to_stop: bool = False,
    barge_in: bool = True,
) -> tuple[Session, FakeVoice, list[Event]]:
    bus = EventBus()
    seen: list[Event] = []
    bus.subscribe(seen.append)
    voice = FakeVoice(*heard, speak_delay=speak_delay, deaf_to_stop=deaf_to_stop)
    turn = Session(
        FakeAgent(*replies, delay=delay),  # type: ignore[arg-type]
        bus,
        voice=voice,  # type: ignore[arg-type]
        barge_in=barge_in,
    )
    return turn, voice, seen


def states(seen: list[Event]) -> list[SessionState]:
    return [event.state for event in seen if isinstance(event, StateChanged)]


def failures(seen: list[Event]) -> list[Failed]:
    return [event for event in seen if isinstance(event, Failed)]


# ---------------------------------------------------------------------------
# A turn that works
# ---------------------------------------------------------------------------
class TestAGoodTurn:
    async def test_the_answer_comes_back_and_is_announced(self):
        turn, seen = session(Answer(text="The crossfader blends the decks."))

        answer = await turn.ask("what does the crossfader do?")

        assert answer is not None
        assert answer.text == "The crossfader blends the decks."
        assert Answered(answer) in seen

    async def test_the_question_is_announced_before_the_work_starts(self):
        # The transcript and the orb both need to show the question while the
        # model is still thinking about it, not after.
        turn, seen = session(Answer(text="ok"))

        await turn.ask("what is this?")

        assert isinstance(seen[0], Asked)
        assert seen[0].question == "what is this?"

    async def test_a_typed_question_is_not_marked_as_voice(self):
        turn, seen = session(Answer(text="ok"))

        await turn.ask("hello")

        assert next(e for e in seen if isinstance(e, Asked)).from_voice is False

    async def test_a_spoken_question_says_so(self):
        # The transcript marks these, because a wrong answer to a misheard
        # question is easiest to diagnose from the words the mic produced.
        turn, seen = session(Answer(text="ok"))

        await turn.ask("hello", from_voice=True)

        assert next(e for e in seen if isinstance(e, Asked)).from_voice is True

    async def test_the_question_is_trimmed_before_the_model_sees_it(self):
        turn, _ = session(Answer(text="ok"))

        await turn.ask("  what is this?\n")

        assert turn.agent.questions == ["what is this?"]

    async def test_the_states_run_idle_thinking_speaking_idle(self):
        turn, seen = session(Answer(text="ok"))

        await turn.ask("hello")

        assert states(seen) == [
            SessionState.THINKING,
            SessionState.SPEAKING,
            SessionState.IDLE,
        ]

    async def test_speaking_is_entered_before_the_answer_is_announced(self):
        # A listener that speaks the answer must see the state it is acting on,
        # not the one before it.
        turn, seen = session(Answer(text="ok"))

        await turn.ask("hello")

        speaking = next(
            i
            for i, event in enumerate(seen)
            if isinstance(event, StateChanged) and event.state is SessionState.SPEAKING
        )
        announced = next(i for i, event in enumerate(seen) if isinstance(event, Answered))
        assert speaking < announced

    async def test_a_state_change_carries_the_state_it_left(self):
        turn, seen = session(Answer(text="ok"))

        await turn.ask("hello")

        first = next(e for e in seen if isinstance(e, StateChanged))
        assert first.previous is SessionState.IDLE

    async def test_history_can_be_cleared_through_the_session(self):
        turn, _ = session()

        turn.clear_history()

        assert turn.agent.cleared == 1


# ---------------------------------------------------------------------------
# Questions that are not questions
# ---------------------------------------------------------------------------
class TestNothingWasAsked:
    async def test_an_empty_question_spends_no_request(self):
        # The VAD will hand up "" every time a door closes near the microphone.
        turn, _ = session()

        answer = await turn.ask("")

        assert answer is None
        assert turn.agent.questions == []

    async def test_whitespace_only_is_the_same_as_empty(self):
        turn, _ = session()

        assert await turn.ask("   \n\t ") is None

    async def test_nothing_is_said_about_it_either(self):
        # "I did not hear a question" spoken into a room that never spoke is a
        # worse bug than the false trigger it is reporting.
        turn, seen = session()

        await turn.ask("")

        assert seen == []

    async def test_the_state_does_not_move(self):
        turn, _ = session()

        await turn.ask("")

        assert turn.state is SessionState.IDLE


# ---------------------------------------------------------------------------
# Two questions at once
# ---------------------------------------------------------------------------
class TestOneAtATime:
    async def test_a_second_question_is_refused_while_the_first_runs(self):
        # Two turns against one screen would interleave tool calls and annotate
        # for both. The orb can be clicked twice; a wake word can fire mid-answer.
        turn, _ = session(Answer(text="first"), Answer(text="second"), delay=0.05)

        first = asyncio.create_task(turn.ask("what is this?"))
        await asyncio.sleep(0.01)
        second = await turn.ask("and this?")

        assert second is None
        assert (await first).text == "first"
        assert turn.agent.questions == ["what is this?"]

    async def test_the_refusal_is_said_out_loud(self):
        turn, seen = session(Answer(text="first"), delay=0.05)

        first = asyncio.create_task(turn.ask("what is this?"))
        await asyncio.sleep(0.01)
        await turn.ask("and this?")
        await first

        assert [f.spoken for f in failures(seen)] == [BUSY]

    async def test_the_refusal_names_the_dropped_question_in_the_detail(self):
        turn, seen = session(Answer(text="first"), delay=0.05)

        first = asyncio.create_task(turn.ask("what is this?"))
        await asyncio.sleep(0.01)
        await turn.ask("and this?")
        await first

        assert "and this?" in failures(seen)[0].detail

    async def test_a_refused_question_does_not_disturb_the_running_one(self):
        turn, seen = session(Answer(text="first"), delay=0.05)

        first = asyncio.create_task(turn.ask("what is this?"))
        await asyncio.sleep(0.01)
        await turn.ask("and this?")
        await first

        # THINKING was entered once, and IDLE was reached once, at the end.
        assert states(seen).count(SessionState.THINKING) == 1
        assert states(seen)[-1] is SessionState.IDLE

    async def test_the_next_question_is_accepted_once_the_first_finishes(self):
        turn, _ = session(Answer(text="first"), Answer(text="second"))

        await turn.ask("what is this?")
        second = await turn.ask("and this?")

        assert second is not None
        assert second.text == "second"


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------
class TestWhenItGoesWrong:
    async def test_a_provider_failure_is_said_in_one_sentence(self):
        turn, seen = session(AuthError("HTTP 401 from the provider"))

        answer = await turn.ask("what is this?")

        assert answer is None
        assert failures(seen)[0].spoken == AuthError.advice

    async def test_the_technical_detail_survives_for_the_transcript(self):
        turn, seen = session(ProviderUnavailable("HTTP 503 from api.example.com"))

        await turn.ask("what is this?")

        assert "503" in failures(seen)[0].detail

    async def test_an_unexpected_failure_still_gets_a_voice(self):
        # A bug in a tool, a broken screenshot library: the user is still waiting.
        turn, seen = session(RuntimeError("the screen grabber exploded"))

        answer = await turn.ask("what is this?")

        assert answer is None
        assert failures(seen)[0].spoken == WENT_WRONG
        assert "RuntimeError" in failures(seen)[0].detail

    async def test_a_failed_turn_ends_back_at_idle(self):
        # The one that matters: a stuck THINKING orb cannot be asked again, so
        # the app looks broken rather than merely unlucky.
        turn, seen = session(ProviderUnavailable("down"))

        await turn.ask("what is this?")

        assert turn.state is SessionState.IDLE
        assert states(seen)[-1] is SessionState.IDLE
        assert not turn.busy

    async def test_never_reaches_speaking_when_there_is_nothing_to_say(self):
        turn, seen = session(ProviderUnavailable("down"))

        await turn.ask("what is this?")

        assert SessionState.SPEAKING not in states(seen)

    async def test_a_failure_does_not_wedge_the_session(self):
        turn, _ = session(ProviderUnavailable("down"), Answer(text="second"))

        await turn.ask("first")
        second = await turn.ask("second")

        assert second is not None
        assert second.text == "second"

    async def test_a_cancelled_turn_leaves_the_session_askable(self):
        # Ctrl-C, or a P3 barge-in cancelling the turn to listen again.
        turn, _ = session(Answer(text="first"), delay=1.0)

        task = asyncio.create_task(turn.ask("what is this?"))
        await asyncio.sleep(0.01)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        assert not turn.busy
        assert turn.state is SessionState.IDLE

    async def test_a_broken_listener_does_not_cost_the_answer(self):
        bus = EventBus()

        def broken(_event: Event) -> None:
            raise RuntimeError("the transcript window was closed")

        bus.subscribe(broken)
        turn = Session(FakeAgent(Answer(text="The crossfader.")), bus)  # type: ignore[arg-type]

        answer = await turn.ask("what is this?")

        assert answer is not None
        assert answer.text == "The crossfader."


class TestWhatIsLogged:
    async def test_the_cost_of_the_turn_is_logged(self, caplog):
        # The screenshot count is the number a user is most likely to question.
        turn, _ = session(
            Answer(text="ok", captures_used=1, shapes_drawn=2, usage=Usage(input_tokens=1200))
        )

        with caplog.at_level(logging.INFO, logger="deskagent.core.session"):
            await turn.ask("what is this?")

        assert "1 capture(s)" in caplog.text
        assert "2 shape(s)" in caplog.text


# ---------------------------------------------------------------------------
# Listening
# ---------------------------------------------------------------------------
class TestListening:
    async def test_what_was_heard_becomes_the_question(self):
        turn, _voice, _ = voiced(
            Answer(text="It blends the decks."),
            heard=(Transcript("what does the crossfader do?"),),
        )

        answer = await turn.listen()

        assert answer is not None
        assert answer.text == "It blends the decks."
        assert turn.agent.questions == ["what does the crossfader do?"]

    async def test_a_spoken_question_is_marked_as_spoken(self):
        turn, _voice, seen = voiced(heard=(Transcript("what is this?"),))

        await turn.listen()

        assert next(e for e in seen if isinstance(e, Asked)).from_voice is True

    async def test_the_transcript_is_trimmed(self):
        turn, _voice, _ = voiced(heard=(Transcript("  what is this? \n"),))

        await turn.listen()

        assert turn.agent.questions == ["what is this?"]

    async def test_the_states_run_listening_thinking_speaking_idle(self):
        turn, _voice, seen = voiced(heard=(Transcript("what is this?"),))

        await turn.listen()

        assert states(seen) == [
            SessionState.LISTENING,
            SessionState.THINKING,
            SessionState.SPEAKING,
            SessionState.IDLE,
        ]

    async def test_hearing_nothing_costs_nothing_and_says_nothing(self):
        # A microphone opened by accident -- a wake word false trigger, a nudged
        # orb -- must not spend a request or explain itself to an empty room.
        turn, voice, seen = voiced(heard=(Transcript(""),))

        answer = await turn.listen()

        assert answer is None
        assert turn.agent.questions == []
        assert voice.said == []
        assert failures(seen) == []

    async def test_hearing_nothing_still_ends_at_idle(self):
        turn, _voice, seen = voiced(heard=(Transcript("   "),))

        await turn.listen()

        assert turn.state is SessionState.IDLE
        assert states(seen)[-1] is SessionState.IDLE
        assert not turn.busy

    async def test_the_release_event_reaches_the_microphone(self):
        # Push-to-talk: the orb sets this on key-up, and nothing else can end the
        # recording as promptly as the person who let go of the button.
        turn, voice, _ = voiced(heard=(Transcript("stop"),))
        release = asyncio.Event()

        await turn.listen(until=release)

        assert voice.until is release

    async def test_the_level_reaches_the_caller(self):
        turn, _voice, _ = voiced(heard=(Transcript("hello"),))
        levels: list[float] = []

        await turn.listen(on_level=levels.append)

        assert levels == [0.4]

    async def test_a_session_with_no_voice_says_so_instead_of_crashing(self):
        turn, seen = session()

        answer = await turn.listen()

        assert answer is None
        assert failures(seen)[0].spoken == NO_MICROPHONE

    async def test_a_microphone_failure_is_explained_in_one_sentence(self):
        turn, voice, seen = voiced(heard=(MicrophoneUnavailable("no input device found"),))

        answer = await turn.listen()

        assert answer is None
        assert failures(seen)[0].spoken == NO_MICROPHONE
        assert "no input device found" in failures(seen)[0].detail
        assert voice.said == [NO_MICROPHONE]

    async def test_a_transcription_failure_uses_the_providers_own_words(self):
        turn, _voice, seen = voiced(heard=(SttError("HTTP 500 from the transcriber"),))

        answer = await turn.listen()

        assert answer is None
        assert failures(seen)[0].spoken == SttError.advice
        assert "500" in failures(seen)[0].detail

    async def test_an_unexpected_listening_failure_still_reaches_the_user(self):
        turn, _voice, seen = voiced(heard=(RuntimeError("PortAudio segfaulted politely"),))

        await turn.listen()

        assert failures(seen)[0].spoken == WENT_WRONG
        assert "RuntimeError" in failures(seen)[0].detail

    async def test_a_failed_recording_leaves_the_session_askable(self):
        turn, _voice, _ = voiced(
            Answer(text="second"),
            heard=(MicrophoneUnavailable("gone"), Transcript("and now?")),
        )

        await turn.listen()
        second = await turn.listen()

        assert second is not None
        assert second.text == "second"

    async def test_a_failed_recording_never_reaches_thinking(self):
        turn, _voice, seen = voiced(heard=(MicrophoneUnavailable("gone"),))

        await turn.listen()

        assert SessionState.THINKING not in states(seen)
        assert turn.state is SessionState.IDLE

    async def test_a_second_recording_is_refused_while_one_is_running(self):
        turn, _voice, seen = voiced(
            heard=(Transcript("first"), Transcript("second")),
            delay=0.05,
        )

        first = asyncio.create_task(turn.listen())
        await asyncio.sleep(0.01)
        second = await turn.listen()
        await first

        assert second is None
        assert [f.spoken for f in failures(seen)] == [BUSY]


# ---------------------------------------------------------------------------
# Speaking the answer
# ---------------------------------------------------------------------------
class TestSpeakingTheAnswer:
    async def test_the_answer_is_read_out_loud(self):
        turn, voice, _ = voiced(Answer(text="The crossfader blends the decks."))

        await turn.ask("what does it do?")

        assert voice.said == ["The crossfader blends the decks."]

    async def test_the_turn_is_not_over_until_the_speaking_is(self):
        # The bug this exists to prevent: the orb saying IDLE over the top of its
        # own voice, which invites a second question mid-sentence.
        turn, _voice, seen = voiced(Answer(text="a long explanation"), speak_delay=0.2)

        asking = asyncio.create_task(turn.ask("what is this?"))
        await asyncio.sleep(0.01)

        assert turn.state is SessionState.SPEAKING
        assert turn.busy
        assert states(seen)[-1] is SessionState.SPEAKING
        turn.interrupt()
        await asking
        assert turn.state is SessionState.IDLE

    async def test_a_voice_that_cannot_speak_does_not_lose_the_answer(self):
        # The answer arrived and is on screen. Going quiet without saying why is
        # what makes a voice assistant look broken.
        turn, voice, seen = voiced(Answer(text="It blends the decks."))
        voice.say_error = TtsError("HTTP 502 from the voice endpoint")

        answer = await turn.ask("what is this?")

        assert answer is not None
        assert answer.text == "It blends the decks."
        assert failures(seen)[0].spoken == TtsError.advice
        assert "502" in failures(seen)[0].detail

    async def test_a_voice_that_cannot_speak_still_ends_at_idle(self):
        turn, voice, _ = voiced(Answer(text="ok"))
        voice.say_error = TtsError("dead")

        await turn.ask("what is this?")

        assert turn.state is SessionState.IDLE
        assert not turn.busy

    async def test_an_answer_cut_short_is_still_an_answer(self, caplog):
        turn, _voice, _ = voiced(Answer(text="a long explanation"), speak_delay=0.2)

        asking = asyncio.create_task(turn.ask("what is this?"))
        await asyncio.sleep(0.01)
        turn.interrupt()
        with caplog.at_level(logging.INFO, logger="deskagent.core.session"):
            answer = await asking

        assert answer is not None
        assert "cut short" in caplog.text

    async def test_a_failure_is_apologised_for_out_loud(self):
        turn, voice, _ = voiced(ProviderUnavailable("HTTP 503"))

        await turn.ask("what is this?")

        assert voice.said == [ProviderUnavailable.advice]

    async def test_an_apology_does_not_talk_over_the_voice(self):
        # The barge-in path can leave the old answer still playing. Two voices at
        # once is worse than one missing apology, which is on screen anyway.
        turn, voice, seen = voiced(RuntimeError("boom"))
        voice.is_speaking = True

        await turn.ask("what is this?")

        assert voice.said == []
        assert failures(seen)[0].spoken == WENT_WRONG

    async def test_a_voice_that_fails_while_apologising_is_not_a_crash(self):
        turn, voice, seen = voiced(ProviderUnavailable("HTTP 503"))
        voice.say_error = TtsError("also dead")

        answer = await turn.ask("what is this?")

        assert answer is None
        # The provider failure is what the user needs to hear about; a failure to
        # report a failure is not worth a second sentence.
        assert [f.spoken for f in failures(seen)] == [ProviderUnavailable.advice]

    async def test_a_session_with_no_voice_answers_in_silence(self):
        turn, _ = session(Answer(text="ok"))

        answer = await turn.ask("what is this?")

        assert answer is not None
        assert turn.is_speaking is False

    async def test_interrupting_nothing_is_harmless(self):
        turn, _ = session()

        turn.interrupt()

        assert turn.state is SessionState.IDLE


# ---------------------------------------------------------------------------
# Talking over the answer
# ---------------------------------------------------------------------------
class TestBargeIn:
    async def test_a_question_while_speaking_takes_the_turn(self, monkeypatch):
        # Talking over the answer is not a mistake; it is how people end an
        # explanation they have already understood.
        monkeypatch.setattr(session_module, "BARGE_IN_TIMEOUT_S", 0.5)
        turn, voice, _ = voiced(
            Answer(text="first"),
            Answer(text="second"),
            heard=(Transcript("what is this?"), Transcript("and this?")),
            speak_delay=0.2,
        )

        first = asyncio.create_task(turn.listen())
        await asyncio.sleep(0.01)
        assert turn.is_speaking

        second = await turn.listen()

        assert second is not None
        assert second.text == "second"
        assert (await first) is not None
        assert voice.stopped == 1

    async def test_the_second_question_is_answered_in_order(self, monkeypatch):
        monkeypatch.setattr(session_module, "BARGE_IN_TIMEOUT_S", 0.5)
        turn, voice, _ = voiced(
            Answer(text="first"),
            Answer(text="second"),
            heard=(Transcript("what is this?"), Transcript("and this?")),
            speak_delay=0.2,
        )

        first = asyncio.create_task(turn.listen())
        await asyncio.sleep(0.01)
        await turn.listen()
        await first

        assert turn.agent.questions == ["what is this?", "and this?"]
        assert voice.said == ["first", "second"]

    async def test_a_question_while_thinking_is_refused(self, monkeypatch):
        # There is nothing to interrupt yet, and the request has already been paid
        # for. Cancelling it to ask the same thing again spends twice.
        monkeypatch.setattr(session_module, "BARGE_IN_TIMEOUT_S", 0.5)
        turn, voice, seen = voiced(
            Answer(text="first"),
            heard=(Transcript("what is this?"), Transcript("and this?")),
            delay=0.1,
        )

        first = asyncio.create_task(turn.listen())
        await asyncio.sleep(0.01)
        second = await turn.listen()
        await first

        assert second is None
        assert [f.spoken for f in failures(seen)] == [BUSY]
        assert voice.stopped == 0

    async def test_barge_in_can_be_turned_off(self, monkeypatch):
        monkeypatch.setattr(session_module, "BARGE_IN_TIMEOUT_S", 0.5)
        turn, voice, seen = voiced(
            Answer(text="first"),
            heard=(Transcript("what is this?"), Transcript("and this?")),
            speak_delay=0.1,
            barge_in=False,
        )

        first = asyncio.create_task(turn.listen())
        await asyncio.sleep(0.01)
        second = await turn.listen()
        await first

        assert second is None
        assert [f.spoken for f in failures(seen)] == [BUSY]
        assert voice.stopped == 0

    async def test_a_speaker_that_ignores_stop_cannot_wedge_the_app(self, monkeypatch):
        # The whole point of the timeout: refuse the new question rather than hang
        # on a voice that will not go quiet.
        monkeypatch.setattr(session_module, "BARGE_IN_TIMEOUT_S", 0.01)
        turn, voice, seen = voiced(
            Answer(text="first"),
            heard=(Transcript("what is this?"), Transcript("and this?")),
            speak_delay=5.0,
            deaf_to_stop=True,
        )

        first = asyncio.create_task(turn.listen())
        await asyncio.sleep(0.01)
        second = await turn.listen()

        assert second is None
        assert [f.spoken for f in failures(seen)] == [BUSY]
        assert voice.stopped == 1
        first.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await first

    async def test_a_typed_question_can_interrupt_the_answer_too(self, monkeypatch):
        # Same rule from the transcript window's text box as from the microphone.
        monkeypatch.setattr(session_module, "BARGE_IN_TIMEOUT_S", 0.5)
        turn, voice, _ = voiced(Answer(text="first"), Answer(text="second"), speak_delay=0.2)

        first = asyncio.create_task(turn.ask("what is this?"))
        await asyncio.sleep(0.01)
        second = await turn.ask("and this?")

        assert second is not None
        assert second.text == "second"
        assert voice.stopped == 1
        await first
