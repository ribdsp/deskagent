"""One sentence playing while the next is being made.

A whole answer takes seconds to synthesise and its first sentence takes a fraction
of that, so this class asks for the answer one sentence at a time and keeps exactly
one request in flight ahead of the device. The user hears the first words after one
short round trip instead of after the whole answer exists, and the gap between
sentences is hidden by the sentence being spoken.

*One request ahead, not all of them.* Firing every sentence at once looks faster on
paper and is worse in practice: a long answer becomes a dozen simultaneous
requests, which is what rate limits are for, and most of that audio is thrown away
the moment somebody talks over the second sentence. Paying for audio nobody hears
is exactly what barge-in exists to avoid.

*Stopping does not wait for anything.* :meth:`stop` sets a flag and cuts the
device, both synchronously, because the callers are a key handler and a voice
detector. The sentence being synthesised is abandoned rather than awaited, and
whatever it fails with on the way out is discarded -- an error in audio that will
never be played is not worth reporting. No further sentence is requested once the
flag is set, which is the difference between interrupting and merely muting.

``speech.tts.barge_in`` is deliberately not read here. This class makes stopping
possible; whether the microphone is allowed to trigger it is the session's
decision, and putting that switch in both places is how one of them ends up wrong.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncGenerator, Sequence

from deskagent.config import TtsConfig
from deskagent.speech.audio import Audio
from deskagent.speech.player import Playback, PlayerError, PlayerUnavailable
from deskagent.speech.tts.base import SpeakerUnavailable, Synthesizer, TtsError
from deskagent.speech.tts.sentences import into_sentences, speakable

__all__ = ["PipelineSpeaker"]

log = logging.getLogger(__name__)


class PipelineSpeaker:
    """A synthesizer and an output device, together making up a speaker."""

    def __init__(
        self,
        synthesizer: Synthesizer,
        player: Playback,
        *,
        config: TtsConfig | None = None,
    ) -> None:
        self._synthesizer = synthesizer
        self._player = player
        self._config = config if config is not None else TtsConfig()
        # Named after whatever is doing the talking: what the user configured is
        # what should appear in the log and in the transcript window.
        self.name = synthesizer.name
        self._speaking = False
        self._stopped = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    async def say(self, text: str) -> bool:
        """Speak the answer, returning ``False`` if :meth:`stop` cut it short."""
        pieces = self._pieces(text)
        if not pieces:
            return True

        self._stopped = False
        self._speaking = True
        try:
            # aclosing rather than a bare async for: an early return has to reach
            # the generator's finally now, not whenever it is collected, because
            # that is where the sentence nobody will hear is cancelled.
            async with contextlib.aclosing(self._audio(pieces)) as stream:
                async for audio in stream:
                    if not await self._play(audio):
                        return False
            if self._stopped:
                # Cut while a sentence was being made rather than while it was
                # playing: there is nothing in the device to wait for.
                return False
            # Every sentence has been handed over, and the device may still be
            # playing the last of it.
            await self._player.drain()
            return True
        finally:
            self._speaking = False

    def stop(self) -> None:
        """Go quiet now: cut the device and abandon what was being made."""
        self._stopped = True
        self._player.cut()

    async def aclose(self) -> None:
        """Stop, then release the synthesizer's connection and the device.

        The device is closed here because this object is what opened it. A speaker
        that leaves an output stream behind holds the device after the answer,
        which on Windows is heard as every other app staying quiet.
        """
        self.stop()
        await self._synthesizer.aclose()
        self._player.close()

    def _pieces(self, text: str) -> tuple[str, ...]:
        """The answer as the requests it is about to become."""
        if self._config.sentence_pipeline:
            return into_sentences(text)
        # Pipelining off means one request for the whole answer: slower to start,
        # and the only way to get a provider's prosody across a full stop.
        spoken = speakable(text)
        return (spoken,) if spoken else ()

    async def _audio(self, pieces: Sequence[str]) -> AsyncGenerator[Audio, None]:
        """Each sentence's audio, with the following one already being made.

        A generator rather than a list so ``aclosing`` has something to close: the
        cancellation of an abandoned sentence lives in its ``finally``.
        """
        pending = asyncio.create_task(self._synthesizer.synthesize(pieces[0]))
        try:
            # One extra step with nothing to prefetch, so the last sentence is
            # yielded without asking for a sentence that does not exist.
            for following in (*pieces[1:], None):
                audio = await pending
                if self._stopped:
                    return
                if following is not None:
                    pending = asyncio.create_task(self._synthesizer.synthesize(following))
                yield audio
        finally:
            _discard(pending)

    async def _play(self, audio: Audio) -> bool:
        """Hand one sentence to the device, in this module's vocabulary."""
        try:
            return await self._player.play(audio)
        except PlayerUnavailable as exc:
            raise SpeakerUnavailable(str(exc)) from exc
        except PlayerError as exc:
            raise TtsError(
                f"the answer could not be played: {exc}",
                advice="deskagent could not reach the speakers; the answer is on screen",
            ) from exc


def _discard(task: asyncio.Task[Audio]) -> None:
    """Throw away a sentence nobody will hear, along with its failure.

    A finished task is left alone apart from having its result collected: the
    point is only that nothing is left to warn about at interpreter exit.
    """
    task.cancel()
    task.add_done_callback(_swallow)


def _swallow(task: asyncio.Task[Audio]) -> None:
    """Mark the task's outcome as seen, whatever it was."""
    with contextlib.suppress(BaseException):
        task.exception()
