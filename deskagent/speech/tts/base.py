"""What deskagent needs from a voice, and what "stop talking" has to mean.

There are two shapes here rather than one, because the two kinds of voice are
genuinely different animals. A cloud endpoint *returns audio* -- bytes deskagent
then has to split, prefetch and play, which is where sentence pipelining and
barge-in live. The voice the operating system already ships *speaks by itself*:
SAPI, ``say`` and ``espeak`` own the audio device and are asked to stop, not
drained. Forcing the second through the first would mean rendering an OS voice to
a file it may not be able to produce, for no gain.

So :class:`Synthesizer` is text-to-samples, :class:`Speaker` is text-to-sound, and
:mod:`deskagent.speech.tts.pipeline` is the adapter that turns any synthesizer
into a speaker.

Three decisions are worth stating.

*:meth:`Speaker.stop` is not a coroutine.* Barge-in arrives from a key handler or
from the voice detector hearing the user talk over the answer, and both are places
where awaiting anything is time the person spends listening to a machine that
ignored them. Stopping is a flag and a discarded device buffer; the coroutine that
was speaking notices and returns.

*:meth:`Speaker.say` reports whether it finished.* Being interrupted is not a
failure -- it is the most common way a long answer ends, and the session reacts to
it differently from a completed one (back to listening rather than back to idle).
An exception for that would be caught and turned back into a boolean one level up.

*Failures speak the provider vocabulary.* :class:`TtsError` extends
:class:`~deskagent.llm.base.LLMError` for the same reason
:class:`~deskagent.speech.stt.base.SttError` does: a rate limit on the speech
endpoint is the same condition as a rate limit on the chat endpoint, and
everything above this layer catches one exception type and says
:meth:`~deskagent.llm.base.LLMError.spoken` out loud.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from deskagent.llm.base import LLMError
from deskagent.speech.audio import Audio

__all__ = [
    "NullSpeaker",
    "Speaker",
    "SpeakerUnavailable",
    "Synthesizer",
    "TtsError",
]


class TtsError(LLMError):
    """The answer could not be said out loud, in a sentence that can be shown."""

    advice = "deskagent could not say that out loud; the answer is on screen"


class SpeakerUnavailable(TtsError):
    """There is no working voice here, and what to install to get one."""

    advice = "no voice is available; the answer is on screen"


@runtime_checkable
class Synthesizer(Protocol):
    """Text in, samples out, one sentence at a time.

    Called on the path a person is waiting on, so implementations are expected to
    return the shortest thing they were asked for rather than buffering an entire
    answer before the first word is heard.
    """

    name: str

    async def synthesize(self, text: str, *, voice: str | None = None) -> Audio: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class Speaker(Protocol):
    """A voice that can be interrupted mid-word."""

    name: str

    @property
    def is_speaking(self) -> bool: ...

    async def say(self, text: str) -> bool:
        """Say it all, returning ``False`` if :meth:`stop` cut it short."""
        ...

    def stop(self) -> None:
        """Go quiet now. Cheap, synchronous, and safe to call when idle."""
        ...

    async def aclose(self) -> None: ...


class NullSpeaker:
    """The voice for ``speech.tts.backend: none``.

    Silence is a legitimate configuration -- a shared office, a screen recording,
    somebody who reads faster than any voice talks -- and it is not a degraded
    mode: the answer still arrives in the transcript window. Having it be a real
    speaker rather than an ``if speaker is not None`` at every call site means the
    quiet path is the same path as the loud one.
    """

    name = "none"

    def __init__(self) -> None:
        self._said: list[str] = []

    @property
    def is_speaking(self) -> bool:
        return False

    @property
    def said(self) -> tuple[str, ...]:
        """Everything that would have been spoken, in order, for tests and logs."""
        return tuple(self._said)

    async def say(self, text: str) -> bool:
        self._said.append(text)
        return True

    def stop(self) -> None:
        """Nothing is playing, so there is nothing to stop."""

    async def aclose(self) -> None:
        """Nothing was opened, so there is nothing to close."""
