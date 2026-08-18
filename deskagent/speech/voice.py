"""The two ends of a spoken turn, behind one object the session can hold.

Listening is four things -- a device, a voice detector, a recorder and a
transcriber -- and speaking is two more. The session cares about none of that; it
wants to hand over a question and get words back, then hand over words and have
them heard. So the plumbing lives here and :class:`~deskagent.core.session.Session`
holds a :class:`Voice`, which is why nothing in ``core`` imports PortAudio.

*The microphone is only open while it is being listened to.* :meth:`Voice.listen`
opens the device, records one utterance and closes it again, in a ``finally``. An
input stream left open is a red dot in the Windows privacy indicator for as long
as the app runs, and this app is meant to sit in the tray all day. The same
sequencing is what stops deskagent hearing its own answer: nothing is recording
while the speaker is talking, because the turn does one and then the other.

*Silence is not transcribed.* A recording that came back empty is answered with an
empty transcript here rather than uploaded, because a provider given silence
returns whatever it hallucinates over silence, and charges for it.

The level fed to ``on_level`` is loudness scaled for a ring on the orb, not a
measurement. :data:`SPEECH_FULL_SCALE` is where "this is as loud as talking gets"
is decided, and it is decided here rather than in ``mic.py``, which is deliberately
ignorant of what a frame is going to be used for.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, Protocol

from deskagent.config import Settings, SpeechConfig
from deskagent.speech.audio import Audio
from deskagent.speech.mic import Microphone, MicrophoneError, record
from deskagent.speech.stt import transcriber_for
from deskagent.speech.stt.base import Transcriber, Transcript
from deskagent.speech.tts import speaker_for
from deskagent.speech.tts.base import Speaker

if TYPE_CHECKING:
    import httpx

__all__ = ["SPEECH_FULL_SCALE", "Voice", "VoiceIO"]

log = logging.getLogger(__name__)

# The RMS that fills the level ring. Ordinary speech into a laptop microphone sits
# around 0.05 - 0.15 of full scale, so scaling by 1.0 would leave the ring almost
# flat and the user unable to tell a live microphone from a dead one.
SPEECH_FULL_SCALE: Final = 0.15


class VoiceIO(Protocol):
    """What the session needs of a voice: hear a question, say an answer.

    Narrow on purpose. A protocol the session can satisfy with a fake is the
    difference between testing a conversation and testing PortAudio.
    """

    @property
    def is_speaking(self) -> bool: ...

    async def listen(
        self,
        *,
        until: asyncio.Event | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> Transcript: ...

    async def say(self, text: str) -> bool: ...

    def stop(self) -> None: ...


class Voice:
    """A microphone, a transcriber and a speaker, as one turn's worth of audio."""

    def __init__(
        self,
        microphone: Microphone,
        transcriber: Transcriber,
        speaker: Speaker,
        *,
        config: SpeechConfig | None = None,
    ) -> None:
        self._microphone = microphone
        self._transcriber = transcriber
        self._speaker = speaker
        self._config = config if config is not None else SpeechConfig()
        self._listening = False

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> Voice:
        """Build the voice this profile asks for, sharing one HTTP connection.

        ``client`` reaches both the transcriber and the speaker because they are
        usually the same host: one connection, one TLS handshake, and the question
        does not pay for a new one on the way to being answered.
        """
        return cls(
            Microphone(settings.speech),
            transcriber_for(settings, client=client),
            speaker_for(settings, client=client),
            config=settings.speech,
        )

    @property
    def is_speaking(self) -> bool:
        return self._speaker.is_speaking

    @property
    def is_listening(self) -> bool:
        return self._listening

    @property
    def transcriber(self) -> str:
        return self._transcriber.name

    @property
    def speaker(self) -> str:
        return self._speaker.name

    async def listen(
        self,
        *,
        until: asyncio.Event | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> Transcript:
        """Record one utterance and return what was said in it.

        Ends when the voice detector hears the end of the sentence or when
        ``until`` is set, whichever comes first. An empty result means nothing was
        said, not that something failed -- failures raise.
        """
        if self._listening:
            # One device, one recording. Two at once would interleave frames from
            # the same stream into two half-questions.
            raise MicrophoneError("deskagent is already listening")

        tracker = self._microphone.tracker()
        self._listening = True
        try:
            self._microphone.open()
            spoken = await record(
                self._microphone,
                tracker,
                until=until,
                on_frame=_meter(on_level, self._microphone.sample_rate),
            )
        finally:
            self._listening = False
            # Closed even when the device failed mid-sentence: this is what keeps
            # the microphone indicator off between questions.
            self._microphone.close()

        if spoken is None or spoken.audio.is_empty:
            log.info("nothing was said")
            return Transcript()
        log.info(
            "recorded %dms of audio, ending on %s",
            spoken.duration_ms,
            spoken.reason,
        )
        return await self._transcriber.transcribe(spoken.audio)

    async def say(self, text: str) -> bool:
        """Speak the answer, returning ``False`` if it was cut short."""
        return await self._speaker.say(text)

    def stop(self) -> None:
        """Go quiet now. Not a coroutine: the caller is a key handler."""
        self._speaker.stop()

    async def aclose(self) -> None:
        """Let go of the device, the model and the connection, in that order."""
        self._microphone.close()
        await self._transcriber.aclose()
        await self._speaker.aclose()


def _meter(
    on_level: Callable[[float], None] | None,
    sample_rate: int,
) -> Callable[[bytes], None] | None:
    """Turn a frame of PCM into the 0.0 - 1.0 a level ring wants."""
    if on_level is None:
        return None

    def measure(frame: bytes) -> None:
        loudness = Audio(frame, sample_rate=sample_rate).rms()
        on_level(min(1.0, loudness / SPEECH_FULL_SCALE))

    return measure
