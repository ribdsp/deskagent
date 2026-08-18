"""What deskagent needs from speech-to-text, and what it does with silence.

One method, one return type: audio in, text out, plus whatever the transcriber
knew about it. Both backends behind this door -- a cloud endpoint and a local
Whisper model -- are handed the same :class:`~deskagent.speech.audio.Audio` the
microphone produced, and neither writes a temporary file, because this machine has
no ``ffmpeg`` and a design that needed one would be dead on the developer's own
laptop.

Two decisions are worth stating.

*Nothing said is data, not a failure.* A transcript can legitimately come back
empty: somebody cleared their throat, or the room was louder than the words. That
is a :class:`Transcript` with no text, which the session answers by going quiet
again -- not an exception, which would have to be caught and turned back into the
same silence one level up.

*Failures speak the provider vocabulary.* :class:`SttError` extends
:class:`~deskagent.llm.base.LLMError` deliberately: everything above the speech
layer catches one exception type and says :meth:`~deskagent.llm.base.LLMError.spoken`
out loud, and a transcription that failed has to travel that same road. A parallel
hierarchy would mean two ``except`` clauses for one condition, and one of them
would eventually be forgotten.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from deskagent.llm.base import LLMError
from deskagent.speech.audio import Audio

__all__ = [
    "SttError",
    "Transcriber",
    "TranscriberUnavailable",
    "Transcript",
]


class SttError(LLMError):
    """Transcription did not happen, in a sentence that can be said out loud."""

    advice = "deskagent could not turn that into words; see the log"


class TranscriberUnavailable(SttError):
    """The chosen transcriber cannot run here, and what to install to fix it."""

    advice = "offline transcription is not installed; see the log for the command"


@dataclass(frozen=True, slots=True)
class Transcript:
    """What was said, and what the transcriber knew about saying it.

    ``language`` and ``duration_s`` are best-effort: a local model reports both, a
    cloud endpoint asked for a plain JSON reply reports neither. Empty and zero
    mean "not said", never "unknown but probably English".
    """

    text: str = ""
    language: str = ""
    duration_s: float = 0.0
    model: str = ""

    @property
    def is_empty(self) -> bool:
        """Whether anything worth answering came back."""
        return not self.text


@runtime_checkable
class Transcriber(Protocol):
    """One recording in, one transcript out."""

    name: str

    async def transcribe(self, audio: Audio, *, language: str | None = None) -> Transcript: ...

    async def aclose(self) -> None: ...
