"""One conversation, from a question arriving to the answer being finished with.

The agent knows how to answer a question. This knows *when* deskagent is allowed
to be asked one, and it is the only place that turns a provider failure into
something a person hears. Everything it does, it announces on the event bus; it
holds no widgets, so it can be driven from a test with no Qt at all.

Five rules are enforced here rather than trusted to the callers:

*One question at a time.* The orb can be clicked twice, a wake word can fire
while an answer is being spoken. A second turn started on top of the first would
interleave two sets of tool calls against one screen and annotate for both. The
second is refused, out loud, and the first is left alone.

*Except by interrupting.* Talking over the answer is not a mistake, it is how
people end an explanation they have already understood. So a question arriving
while one is being *spoken* silences the answer and takes the turn, while one
arriving while the model is still thinking is refused: there is nothing to
interrupt yet, and a cancelled request has already been paid for. The wait for the
voice to stop is bounded, because a speaker that ignores ``stop`` must not be able
to wedge the app.

*The state always comes back to IDLE.* If the provider is down, the orb must not
sit on "thinking" forever: an app that looks busy cannot be asked again, so it
looks broken. The reset is in a ``finally``.

*A failure is a sentence, not a traceback.* :class:`LLMError` already carries a
spoken form; anything else gets a generic one and the detail goes to the log.

*An empty question costs nothing.* The VAD hands up "" whenever it mistakes a door
for a sentence. Sending that to a model would spend a request and answer a
question nobody asked, so it is dropped in silence.

The answer is *awaited* here rather than left to a bus listener. Events describe
the past and cannot be waited on, and this turn is not over until the speaking is:
release the session first and the orb says IDLE over the top of its own voice,
which is how an app ends up being asked a second question mid-sentence.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

from deskagent.core.agent import Agent, Answer
from deskagent.core.events import (
    Answered,
    Asked,
    EventBus,
    Failed,
    SessionState,
    StateChanged,
)
from deskagent.llm.base import LLMError
from deskagent.speech.mic import MicrophoneError

if TYPE_CHECKING:
    from deskagent.speech.voice import VoiceIO

__all__ = ["BUSY", "NO_MICROPHONE", "WENT_WRONG", "Session"]

log = logging.getLogger(__name__)

# Said when a question arrives while one is already being worked on. Short: it is
# spoken over the top of whatever the user just said.
BUSY = "Still working on the last question."

# The spoken form of a failure with no better one of its own.
WENT_WRONG = "Something went wrong there. Try asking me again?"

# Said when the audio input never produced anything: no device, no permission, or
# a device that vanished mid-sentence. The log says which.
NO_MICROPHONE = "The microphone is not working. Have a look at the log?"

# How long a new question waits for the old answer to go quiet. A cut takes one
# audio chunk (tens of milliseconds); anything approaching a second means the
# speaker is not honouring ``stop``, and the right answer is then to refuse the
# new question rather than to hang on it.
BARGE_IN_TIMEOUT_S: Final = 1.0


class Session:
    """Accepts questions, one at a time, and narrates the turn on the bus."""

    def __init__(
        self,
        agent: Agent,
        bus: EventBus | None = None,
        *,
        voice: VoiceIO | None = None,
        barge_in: bool = True,
    ) -> None:
        self.agent = agent
        self.bus = bus if bus is not None else EventBus()
        self.voice = voice
        self.barge_in = barge_in
        self.state = SessionState.IDLE
        self.busy = False
        # Set whenever no turn holds the session. A flag alone cannot be waited
        # on, and waiting is exactly what interrupting an answer needs.
        self._free = asyncio.Event()
        self._free.set()

    @property
    def is_speaking(self) -> bool:
        return self.voice is not None and self.voice.is_speaking

    async def ask(self, question: str, *, from_voice: bool = False) -> Answer | None:
        """Answer ``question``, or return ``None`` if it could not be answered.

        ``None`` covers three different endings -- nothing was asked, something
        else is being asked, the provider failed -- because the caller treats
        them the same: there is no answer to speak. Which one it was has already
        gone out on the bus, where the transcript and the orb can tell them apart.
        """
        asked = question.strip()
        if not asked:
            # A VAD false trigger, or an empty text box. Saying "I did not hear a
            # question" to a room that never spoke is worse than saying nothing.
            log.debug("an empty question was ignored")
            return None

        if not await self._claim(f"ignored: {asked!r}"):
            return None
        try:
            return await self._answer(asked, from_voice=from_voice)
        finally:
            self._release()

    async def listen(
        self,
        *,
        until: asyncio.Event | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> Answer | None:
        """Record a question, then answer it out loud.

        Ends when the voice detector hears the end of the sentence or when
        ``until`` is set -- which is how push-to-talk works: the key handler sets
        the event on release. Hearing nothing is not a failure and produces no
        event, because a microphone opened by accident should cost nothing.
        """
        if self.voice is None:
            log.error("listen() needs a voice, and this session was built without one")
            self.bus.emit(Failed(NO_MICROPHONE, detail="this session has no voice"))
            return None

        if not await self._claim("ignored a request to listen"):
            return None
        try:
            heard = await self._hear(self.voice, until=until, on_level=on_level)
            if not heard:
                return None
            return await self._answer(heard, from_voice=True)
        finally:
            self._release()

    def interrupt(self) -> None:
        """Stop talking now.

        Synchronous because the callers are a key handler and the voice detector,
        neither of which is in a position to await anything. Harmless when nothing
        is being said.
        """
        if self.voice is not None:
            self.voice.stop()

    def clear_history(self) -> None:
        self.agent.clear_history()

    # -- taking the session --------------------------------------------------
    async def _claim(self, refusal: str) -> bool:
        """Take the session for one turn, interrupting an answer if allowed."""
        if self.busy and self.barge_in and self.is_speaking:
            log.info("interrupting the answer being spoken to take a new question")
            self.interrupt()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._free.wait(), BARGE_IN_TIMEOUT_S)

        if self.busy:
            log.info("refused a second question while one was in flight")
            self.bus.emit(Failed(BUSY, detail=f"already answering; {refusal}"))
            return False

        self.busy = True
        self._free.clear()
        return True

    def _release(self) -> None:
        # Not in _answer: an exception escaping from anywhere -- the agent, a
        # listener, a cancellation -- must still leave the orb askable.
        self.busy = False
        self._free.set()
        self._enter(SessionState.IDLE)

    # -- the pieces ---------------------------------------------------------
    async def _hear(
        self,
        voice: VoiceIO,
        *,
        until: asyncio.Event | None,
        on_level: Callable[[float], None] | None,
    ) -> str:
        """What the microphone heard, or ``""`` and a reason on the bus."""
        self._enter(SessionState.LISTENING)
        try:
            heard = await voice.listen(until=until, on_level=on_level)
        except LLMError as exc:
            # Transcription failed: SttError knows how to explain itself.
            log.warning("the question could not be transcribed: %s", exc)
            self.bus.emit(Failed(exc.spoken(), detail=str(exc)))
            await self._apologise(exc.spoken())
            return ""
        except MicrophoneError as exc:
            log.warning("the microphone failed: %s", exc)
            self.bus.emit(Failed(NO_MICROPHONE, detail=str(exc)))
            await self._apologise(NO_MICROPHONE)
            return ""
        except Exception as exc:
            log.exception("listening failed")
            self.bus.emit(Failed(WENT_WRONG, detail=f"{type(exc).__name__}: {exc}"))
            await self._apologise(WENT_WRONG)
            return ""

        spoken = heard.text.strip()
        log.info("heard %d character(s) of %s", len(spoken), heard.language or "speech")
        return spoken

    async def _answer(self, question: str, *, from_voice: bool) -> Answer | None:
        self.bus.emit(Asked(question, from_voice=from_voice))
        self._enter(SessionState.THINKING)
        try:
            answer = await self.agent.ask(question)
        except LLMError as exc:
            # The provider said no, in a way it knows how to explain.
            log.warning("the provider failed: %s", exc)
            self.bus.emit(Failed(exc.spoken(), detail=str(exc)))
            await self._apologise(exc.spoken())
            return None
        except Exception as exc:
            log.exception("the turn failed")
            self.bus.emit(Failed(WENT_WRONG, detail=f"{type(exc).__name__}: {exc}"))
            await self._apologise(WENT_WRONG)
            return None

        log.info(
            "answered in %d token(s) with %d capture(s) and %d shape(s)",
            answer.usage.total,
            answer.captures_used,
            answer.shapes_drawn,
        )
        # SPEAKING is entered and the answer announced before a word of it is
        # said, so the transcript is already showing the text the voice is
        # reading. The turn ends when the speaking does.
        self._enter(SessionState.SPEAKING)
        self.bus.emit(Answered(answer))
        await self._speak(answer.text)
        return answer

    async def _speak(self, text: str) -> None:
        """Say the answer, reporting a voice that could not say it."""
        if self.voice is None:
            return
        try:
            finished = await self.voice.say(text)
        except LLMError as exc:
            # TtsError's own advice is "the answer is on screen", which is only
            # true if the failure reaches the transcript. So it goes on the bus:
            # the answer arrived, and this says why it was not heard.
            log.warning("the answer could not be spoken: %s", exc)
            self.bus.emit(Failed(exc.spoken(), detail=str(exc)))
            return
        if not finished:
            log.info("the answer was cut short")

    async def _apologise(self, spoken: str) -> None:
        """Say a failure out loud, if there is a working voice free to say it.

        Swallows a voice that fails on the way: whatever went wrong is already on
        the bus, and a failure to report a failure is not worth a traceback.
        """
        if self.voice is None or self.voice.is_speaking:
            return
        with contextlib.suppress(Exception):
            await self.voice.say(spoken)

    def _enter(self, state: SessionState) -> None:
        if state is self.state:
            return
        previous, self.state = self.state, state
        self.bus.emit(StateChanged(state, previous))
