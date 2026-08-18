"""Somewhere to put the answer, and a way to cut it off mid-word.

The microphone's problem is not dropping frames; the speaker's problem is stopping
fast. When somebody talks over an answer -- or presses Esc because the first
sentence already told them what they needed -- the voice has to stop within a
buffer, not at the end of the sentence. Everything in this module is arranged
around that one requirement.

*Playback is blocking writes on a worker thread, not a callback.* PortAudio's
callback API is the right choice for input, where samples arrive whether or not
anybody is ready for them. Output is the opposite: the audio is already in memory,
and a blocking ``write`` in a thread paces itself against the device for free. It
also makes stopping simple, which the callback version is not.

*Stopping is two things at once.* :meth:`Player.cut` sets a flag *and* aborts the
stream, because the flag alone only stops the next chunk from being handed over --
the device is still holding up to its own buffer of audio, and aborting is what
discards that. One without the other is a voice that keeps talking for a moment
after being told not to, which reads as the app ignoring the user.

*The stream is kept open between sentences and drained at the end.* Reopening it
per sentence would put a gap in the middle of every answer. Draining is what makes
"finished speaking" true rather than "finished handing over samples", which matters
because the session goes back to listening at that point -- and a microphone opened
while the last word is still playing hears the answer as a question.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator
from typing import Any, Final, Protocol

import numpy as np

from deskagent.config import SpeechConfig
from deskagent.speech.audio import Audio, frame_bytes

__all__ = [
    "CHUNK_MS",
    "Playback",
    "Player",
    "PlayerError",
    "PlayerUnavailable",
]

log = logging.getLogger(__name__)

# How much audio is handed to the device at a time. This is the worst-case delay
# between "stop" and silence for the flag alone; the abort covers the rest.
CHUNK_MS: Final = 40
# Rates to try when the device refuses the one the voice came back at. Cloud
# voices return 24 kHz, which some shared-mode outputs will not take.
FALLBACK_RATES: Final = (48_000, 44_100)


class PlayerError(RuntimeError):
    """Playback failed, with the device and what was tried said plainly."""


class PlayerUnavailable(PlayerError):
    """There is no audio output library here, and what to install to get one."""


class OutputStream(Protocol):
    """The part of ``sounddevice.RawOutputStream`` this module uses."""

    def start(self) -> None: ...
    def write(self, data: Any) -> Any: ...
    def stop(self) -> None: ...
    def abort(self) -> None: ...
    def close(self) -> None: ...


# Keyword-only: a positional device/rate mix-up would open the wrong device at
# the right rate and play the answer somewhere nobody is listening.
StreamFactory = Callable[..., OutputStream]


class Playback(Protocol):
    """What :mod:`deskagent.speech.tts.pipeline` needs from an output device.

    A protocol rather than the class itself so a session can hand in a recorder,
    a null device or a test double without any of them inheriting device code.
    """

    async def play(self, audio: Audio) -> bool: ...
    def cut(self) -> None: ...
    async def drain(self) -> None: ...
    def close(self) -> None: ...


class Player:
    """An output device, opened on first use and kept open between sentences."""

    def __init__(
        self,
        config: SpeechConfig | None = None,
        *,
        stream_factory: StreamFactory | None = None,
        chunk_ms: int = CHUNK_MS,
    ) -> None:
        self._config = config if config is not None else SpeechConfig()
        self._factory = stream_factory
        self._chunk_ms = max(1, chunk_ms)
        self._stream: OutputStream | None = None
        self._started = False
        # What the device accepted, which is not always what the voice returned.
        self._rate = 0
        self._channels = 0
        self._playing = False
        self._cut = False

    # -- description ---------------------------------------------------------
    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def is_open(self) -> bool:
        return self._stream is not None

    @property
    def device_format(self) -> tuple[int, int]:
        """The (rate, channels) the open device is running at, or (0, 0)."""
        return (self._rate, self._channels)

    # -- playing -------------------------------------------------------------
    async def play(self, audio: Audio) -> bool:
        """Play it all, returning ``False`` if :meth:`cut` stopped it early."""
        if audio.is_empty:
            return True
        self._cut = False
        stream = self._ready(audio)
        block = _converted(audio, self._rate, self._channels)
        self._playing = True
        try:
            for chunk in _chunks(block, self._chunk_ms):
                if self._cut:
                    return False
                try:
                    await asyncio.to_thread(stream.write, chunk)
                except Exception as exc:
                    # An abort from another thread lands here as well, and that
                    # one is not a failure: it is what being interrupted is.
                    if self._cut:
                        return False
                    raise PlayerError(f"audio output failed while speaking: {exc}") from exc
            return not self._cut
        finally:
            self._playing = False

    def cut(self) -> None:
        """Stop now, discarding whatever the device has already buffered.

        Synchronous and safe to call when nothing is playing, because the callers
        are a key handler and the voice detector, and neither can wait.
        """
        self._cut = True
        stream = self._stream
        if stream is None or not self._started:
            return
        self._started = False
        try:
            stream.abort()
        except Exception as exc:  # pragma: no cover - a device failing to stop
            log.debug("could not abort the audio output: %s", exc)

    async def drain(self) -> None:
        """Wait for the device to finish the audio it was already given."""
        stream = self._stream
        if stream is None or not self._started:
            return
        self._started = False
        try:
            # PortAudio's stop() plays out what is buffered before returning,
            # which is exactly the wait this needs. abort() would not.
            await asyncio.to_thread(stream.stop)
        except Exception as exc:  # pragma: no cover - a device failing to stop
            log.debug("could not stop the audio output: %s", exc)

    def close(self) -> None:
        """Release the device."""
        stream, self._stream = self._stream, None
        self._started = False
        self._rate = self._channels = 0
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception as exc:  # pragma: no cover - a device failing to close
            log.debug("could not close the audio output: %s", exc)

    # -- the device ----------------------------------------------------------
    def _ready(self, audio: Audio) -> OutputStream:
        """The open, started stream for this audio, opening one if needed.

        The device is never reopened for a different voice: whatever rate it
        agreed to, the audio is converted to it. Reopening would put a gap in the
        middle of an answer for a difference nobody can hear.
        """
        stream = self._stream if self._stream is not None else self._open(audio)
        if not self._started:
            try:
                stream.start()
            except Exception as exc:
                raise PlayerError(f"could not start the audio output: {exc}") from exc
            self._started = True
        return stream

    def _open(self, audio: Audio) -> OutputStream:
        """Open the device, trying what it will accept before giving up."""
        factory = self._factory if self._factory is not None else _sounddevice_factory()
        attempted: list[str] = []
        last: Exception | None = None
        for rate, channels in _candidates(audio):
            try:
                stream = factory(
                    samplerate=rate,
                    channels=channels,
                    blocksize=0,
                    device=self._config.output_device,
                )
            except Exception as exc:  # a device saying no, in any library's words
                attempted.append(f"{rate}Hz/{channels}ch")
                last = exc
                continue
            self._stream = stream
            self._rate = rate
            self._channels = channels
            self._started = False
            if (rate, channels) != (audio.sample_rate, audio.channels):
                log.info(
                    "audio output opened at %dHz/%dch; %dHz/%dch audio is converted to it",
                    rate,
                    channels,
                    audio.sample_rate,
                    audio.channels,
                )
            return stream

        raise PlayerError(
            f"could not open audio output {self._config.output_device or '(default)'}: "
            f"tried {', '.join(attempted)} ({last})"
        )


def _candidates(audio: Audio) -> Iterator[tuple[int, int]]:
    """(rate, channels) pairs to try, the audio's own format first."""
    other = 2 if audio.channels == 1 else 1
    seen: set[tuple[int, int]] = set()
    for rate in (audio.sample_rate, *FALLBACK_RATES):
        for channels in (audio.channels, other):
            if (rate, channels) in seen:
                continue
            seen.add((rate, channels))
            yield rate, channels


def _converted(audio: Audio, rate: int, channels: int) -> Audio:
    """The same sound in the format the device agreed to."""
    block = audio.to_mono() if channels == 1 else _to_stereo(audio)
    if block.sample_rate != rate:
        block = block.resampled(rate)
    return block


def _to_stereo(audio: Audio) -> Audio:
    """Duplicate mono into both channels, for a device that refuses mono."""
    if audio.channels == 2:
        return audio
    doubled = np.repeat(audio.samples.reshape(-1, 1), 2, axis=1)
    return Audio(doubled.astype("<i2").tobytes(), sample_rate=audio.sample_rate, channels=2)


def _chunks(audio: Audio, chunk_ms: int) -> Iterator[bytes]:
    """The PCM in device-sized pieces, including a short one at the end.

    The remainder is kept rather than dropped: it is the last consonant of the
    last word, and losing it makes every answer sound clipped.
    """
    size = max(2, frame_bytes(audio.sample_rate, frame_ms=chunk_ms, channels=audio.channels))
    for at in range(0, len(audio.pcm), size):
        yield audio.pcm[at : at + size]


def _sounddevice_factory() -> StreamFactory:  # pragma: no cover - real PortAudio only
    """``sounddevice.RawOutputStream``, named as the thing to install if absent."""
    sounddevice = _sounddevice()

    def factory(
        *,
        samplerate: int,
        channels: int,
        blocksize: int,
        device: str | int | None,
    ) -> OutputStream:
        stream: OutputStream = sounddevice.RawOutputStream(
            samplerate=samplerate,
            channels=channels,
            blocksize=blocksize,
            device=device,
            dtype="int16",
        )
        return stream

    return factory


def _sounddevice() -> Any:  # pragma: no cover - the import is the whole function
    # Deliberately a separate copy of the microphone's import guard: the sentence
    # a user needs to read is different ("cannot hear deskagent" rather than
    # "cannot record"), and sharing it would mean one of the two lying.
    try:
        import sounddevice
    except ImportError as exc:
        raise PlayerUnavailable(
            "no audio output library: install deskagent[voice] to hear deskagent"
        ) from exc
    except OSError as exc:
        raise PlayerUnavailable(
            f"sounddevice cannot reach PortAudio ({exc}); "
            "install libportaudio2 (Debian/Ubuntu: apt install libportaudio2)"
        ) from exc
    return sounddevice
