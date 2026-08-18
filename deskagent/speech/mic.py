"""The microphone, as an async stream of frames the tracker can chew on.

PortAudio calls back on its own high-priority thread, and whatever happens there
has to be over in microseconds: allocate, log or wait in that callback and the
audio device drops samples, which arrives as a question with a hole in it. So the
callback here does exactly two things -- copy the bytes, hand them to the event
loop with ``call_soon_threadsafe`` -- and every decision that could take longer
than that lives on the asyncio side.

Two device realities are handled rather than reported:

*A device that will not open at 16 kHz mono.* Plenty of laptops and every USB
interface insist on 44.1 or 48 kHz, often stereo. Refusing to record would be
absurd when :class:`~deskagent.speech.audio.Audio` can downmix and resample, so
the stream opens at whatever the device does accept and each frame is converted on
the way out. The normal case -- a device that agrees -- copies bytes and nothing
else.

*sounddevice is optional.* It lives behind the ``[voice]`` extra, and on Linux it
can import and then fail because PortAudio itself is missing. Both cases name the
thing to install, because "cannot record" with no reason is the least actionable
error an app can give.

The queue between the two sides is bounded. If the event loop ever falls four
seconds behind the microphone, the honest move is to drop frames and count them,
not to grow a buffer until the machine swaps.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any, Final, Protocol

from deskagent.config import SpeechConfig
from deskagent.speech.audio import FRAME_MS, Audio, frame_bytes
from deskagent.speech.vad import Utterance, UtteranceTracker, build_detector

__all__ = [
    "Microphone",
    "MicrophoneError",
    "MicrophoneUnavailable",
    "record",
]

log = logging.getLogger(__name__)

# How far behind the microphone the event loop may fall before frames are
# dropped. Four seconds is far longer than any pause deskagent takes on the audio
# path; reaching it means something is wrong, and it should be visible.
BUFFER_S: Final = 4.0
# Channel counts to try when the device refuses mono. Two is every consumer
# device that is not mono; anything else gets the error.
FALLBACK_CHANNELS: Final = (1, 2)
# Rates to try when the device refuses the configured one. Asking the device what
# it prefers is better, but that query can fail or be unavailable, and these two
# cover every consumer interface between them.
FALLBACK_RATES: Final = (48_000, 44_100)


class MicrophoneError(RuntimeError):
    """Recording failed, with the device and what was tried said plainly."""


class MicrophoneUnavailable(MicrophoneError):
    """There is no audio input library here, and what to install to get one."""


class InputStream(Protocol):
    """The part of ``sounddevice.RawInputStream`` this module uses."""

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


# Keyword-only on purpose: a positional device/rate mix-up would open the wrong
# device at the right rate and record silence.
StreamFactory = Callable[..., InputStream]


class Microphone:
    """An input device, opened on demand, yielding fixed-size frames.

    ``async for frame in microphone.frames()`` produces 20 ms of 16-bit mono PCM
    at ``speech.sample_rate`` until the microphone is closed -- exactly what
    :class:`~deskagent.speech.vad.UtteranceTracker` and ``webrtcvad`` want, with
    no reframing anywhere between here and them.
    """

    def __init__(
        self,
        config: SpeechConfig | None = None,
        *,
        stream_factory: StreamFactory | None = None,
        frame_ms: int = FRAME_MS,
    ) -> None:
        self._config = config if config is not None else SpeechConfig()
        self._factory = stream_factory
        self._frame_ms = frame_ms
        self._stream: InputStream | None = None
        self._queue: asyncio.Queue[bytes | None] | None = None
        # What the device actually gave us, which is not always what was asked
        # for. Both are reported so a support question can be answered.
        self._device_rate = self._config.sample_rate
        self._device_channels = 1
        self.dropped = 0
        self.overflows = 0

    # -- description ---------------------------------------------------------
    @property
    def sample_rate(self) -> int:
        """The rate frames are delivered at, whatever the device is doing."""
        return self._config.sample_rate

    @property
    def frame_size(self) -> int:
        return frame_bytes(self.sample_rate, frame_ms=self._frame_ms)

    @property
    def is_open(self) -> bool:
        return self._stream is not None

    @property
    def resampling(self) -> bool:
        """Whether every frame is being converted on its way out."""
        return (self._device_rate, self._device_channels) != (self.sample_rate, 1)

    def tracker(self, *, detector: Any = None) -> UtteranceTracker:
        """An utterance tracker that cannot disagree with this microphone.

        Built here because the one way to break voice detection completely is to
        let the mic and the tracker hold different ideas about the sample rate:
        every frame is then the wrong size, and the app simply never answers.
        """
        return UtteranceTracker(
            detector
            if detector is not None
            else build_detector(self._config.vad, sample_rate=self.sample_rate),
            self._config.vad,
            sample_rate=self.sample_rate,
            frame_ms=self._frame_ms,
        )

    # -- opening and closing -------------------------------------------------
    def open(self) -> None:
        """Start the stream, trying the rates the device will accept."""
        if self._stream is not None:
            return
        # The loop is captured per open() and handed to the callback rather than
        # kept here: nothing else needs it, and a stale one would be a bug.
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue(
            maxsize=max(1, int(BUFFER_S * 1000 / self._frame_ms))
        )
        self._queue = queue
        factory = self._factory if self._factory is not None else _sounddevice_factory()
        callback = self._callback(loop, queue)

        attempted: list[str] = []
        last: Exception | None = None
        for rate, channels in self._candidates():
            try:
                stream = factory(
                    samplerate=rate,
                    channels=channels,
                    blocksize=rate * self._frame_ms // 1000,
                    device=self._config.input_device,
                    callback=callback,
                )
                stream.start()
            except Exception as exc:  # a device saying no, in any library's words
                attempted.append(f"{rate}Hz/{channels}ch")
                last = exc
                continue
            self._stream = stream
            self._device_rate = rate
            self._device_channels = channels
            if self.resampling:
                log.info(
                    "microphone opened at %dHz/%dch and converted to %dHz mono",
                    rate,
                    channels,
                    self.sample_rate,
                )
            return

        raise MicrophoneError(
            f"could not open audio input {self._config.input_device or '(default)'}: "
            f"tried {', '.join(attempted)} ({last})"
        )

    def close(self) -> None:
        """Stop the stream and let any pending ``frames()`` loop finish."""
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        if self.dropped or self.overflows:
            log.warning(
                "microphone dropped %d frame(s) and reported %d overflow(s)",
                self.dropped,
                self.overflows,
            )
        # None is the sentinel that ends frames(). It has to arrive even if the
        # queue is full, or a loop that fell behind would never be told to stop.
        queue = self._queue
        if queue is not None:
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(None)

    async def __aenter__(self) -> Microphone:
        self.open()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.close()

    def _candidates(self) -> Iterator[tuple[int, int]]:
        """(rate, channels) pairs to try, best first.

        A generator rather than a list so the device is only asked what it would
        prefer after it has actually refused what deskagent asked for -- which on
        most machines is never. If it will not say, 48 and 44.1 kHz are tried
        anyway: between them they are every consumer interface there is, and
        failing to record because one query failed would be absurd.
        """
        wanted = self.sample_rate
        yield from ((wanted, channels) for channels in FALLBACK_CHANNELS)
        native = _device_rate(self._config.input_device, factory=self._factory)
        seen = {wanted}
        for rate in (native, *FALLBACK_RATES):
            if rate is None or rate in seen:
                continue
            seen.add(rate)
            yield from ((rate, channels) for channels in FALLBACK_CHANNELS)

    # -- the audio thread ----------------------------------------------------
    def _callback(
        self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[bytes | None]
    ) -> Callable[..., None]:
        """PortAudio's callback, bound to the queue this stream opened with.

        Bound rather than reading ``self._queue`` because PortAudio can call back
        once more while ``stop()`` is in flight. If the microphone has been
        reopened by then, that frame belongs to the stream that produced it -- not
        to the new one, whose question would otherwise begin with a fragment of
        the last one.
        """

        def on_audio(indata: Any, _frames: int, _time: Any, status: Any) -> None:
            """Copies, hands over, returns. Nothing else happens on this thread."""
            if status:
                self.overflows += 1
            loop.call_soon_threadsafe(self._offer, queue, bytes(indata))

        return on_audio

    def _offer(self, queue: asyncio.Queue[bytes | None], pcm: bytes) -> None:
        """Take a frame from the audio thread, on the event loop's own thread."""
        try:
            queue.put_nowait(pcm)
        except asyncio.QueueFull:
            # The loop is more than BUFFER_S behind. Dropping the newest frame
            # loses the least context, and the count says it happened.
            self.dropped += 1

    # -- consuming -----------------------------------------------------------
    async def frames(self) -> AsyncIterator[bytes]:
        """Frames of 20 ms mono PCM, until the microphone is closed."""
        if self._queue is None:
            raise MicrophoneError("the microphone is not open")
        queue = self._queue
        while True:
            pcm = await queue.get()
            if pcm is None:
                return
            converted = self._convert(pcm)
            if converted:
                yield converted

    def _convert(self, pcm: bytes) -> bytes:
        """Downmix and resample, or hand the bytes straight back."""
        if not self.resampling:
            return pcm
        block = Audio(pcm, sample_rate=self._device_rate, channels=self._device_channels)
        return block.to_mono().resampled(self.sample_rate).pcm


async def record(
    microphone: Microphone,
    tracker: UtteranceTracker,
    *,
    until: asyncio.Event | None = None,
    on_frame: Callable[[bytes], None] | None = None,
) -> Utterance | None:
    """Listen until the utterance ends, or until ``until`` is set.

    The two ways a question ends are the tracker hearing silence and the user
    letting go of the button, and both have to be able to interrupt the other:
    somebody who releases push-to-talk mid-word still asked a question, and
    somebody who holds the button and stops talking should not have to keep
    holding it.

    ``on_frame`` sees every frame that reaches the tracker, which is how the orb
    knows the microphone is hearing something. It runs fifty times a second on the
    event loop, so it has to be cheap, and it deliberately knows nothing about
    levels or rings: what a frame *means* is the caller's business.
    """
    async for frame in microphone.frames():
        if until is not None and until.is_set():
            return tracker.stop()
        if on_frame is not None:
            on_frame(frame)
        spoken = tracker.feed(frame)
        if spoken is not None:
            return spoken
    # The stream ended -- closed, or the device went away mid-sentence. Whatever
    # was said before that is still worth answering.
    return tracker.stop()


def _sounddevice_factory() -> StreamFactory:  # pragma: no cover - real PortAudio only
    """``sounddevice.RawInputStream``, named as the thing to install if absent."""
    sounddevice = _sounddevice()

    def factory(
        *,
        samplerate: int,
        channels: int,
        blocksize: int,
        device: str | int | None,
        callback: Callable[..., None],
    ) -> InputStream:
        stream: InputStream = sounddevice.RawInputStream(
            samplerate=samplerate,
            channels=channels,
            blocksize=blocksize,
            device=device,
            dtype="int16",
            callback=callback,
        )
        return stream

    return factory


def _device_rate(device: str | int | None, *, factory: StreamFactory | None) -> int | None:
    """The device's own preferred rate, or ``None`` if it cannot be asked.

    Only consulted when the configured rate has already been refused, so a
    missing or unhelpful answer costs nothing.
    """
    if factory is not None:  # an injected stream has no device list to query
        return None
    try:  # pragma: no cover - needs a real device list
        info = _sounddevice().query_devices(device, "input")
        return int(float(info["default_samplerate"]))
    except Exception as exc:  # pragma: no cover - needs a real device list
        log.debug("could not ask %r for its sample rate: %s", device, exc)
        return None


def _sounddevice() -> Any:  # pragma: no cover - the import is the whole function
    try:
        import sounddevice
    except ImportError as exc:
        raise MicrophoneUnavailable(
            "no audio input library: install deskagent[voice] to talk to deskagent"
        ) from exc
    except OSError as exc:
        # sounddevice imports and then fails when PortAudio itself is missing,
        # which is the default state of a fresh Linux container.
        raise MicrophoneUnavailable(
            f"sounddevice cannot reach PortAudio ({exc}); "
            "install libportaudio2 (Debian/Ubuntu: apt install libportaudio2)"
        ) from exc
    return sounddevice
