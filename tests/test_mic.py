"""The microphone, driven by a fake device instead of real hardware.

There is no PortAudio here and no sound card. What is tested is everything that
sits between the audio callback and the tracker, because every failure in that
gap looks identical from the outside -- the orb lights up and no answer ever
arrives -- and none of it would show up in a stack trace:

* frames coming out at the device's rate instead of the tracker's
* a device that refuses 16 kHz mono, which is most USB interfaces
* an event loop that falls behind, and grows a buffer instead of saying so
* a close that never reaches a ``frames()`` loop, so the app cannot be shut down
* push-to-talk release and end-of-speech racing each other

The one thing the fake stream must reproduce faithfully is that PortAudio calls
back from another thread: the callback is invoked directly here, and the frame
only becomes visible after the event loop has had a turn, exactly as
``call_soon_threadsafe`` behaves in production.
"""

from __future__ import annotations

import asyncio
import logging
import sys

import numpy as np
import pytest

from deskagent.config import SpeechConfig, VadConfig
from deskagent.speech.audio import frame_bytes
from deskagent.speech.mic import (
    Microphone,
    MicrophoneError,
    MicrophoneUnavailable,
    record,
)

RATE = 16_000
FRAME = frame_bytes(RATE)  # 640 bytes = 20ms
QUIET = bytes(FRAME)


def level(amplitude: int, *, samples: int = FRAME // 2, channels: int = 1) -> bytes:
    """A constant-amplitude block, so a converted frame is still recognisable."""
    return np.full(samples * channels, amplitude, dtype="<i2").tobytes()


LOUD = level(8192)


# ---------------------------------------------------------------------------
# A fake device
# ---------------------------------------------------------------------------
class Ears:
    """A detector that calls any non-silent frame speech."""

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        return any(frame)


class FakeStream:
    """What ``sounddevice.RawInputStream`` looks like from this module."""

    def __init__(self, callback, *, samplerate: int, channels: int, blocksize: int) -> None:
        self.callback = callback
        self.samplerate = samplerate
        self.channels = channels
        self.blocksize = blocksize
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True

    def emit(self, pcm: bytes, *, status: object = None) -> None:
        """One callback, as PortAudio would make it from its own thread."""
        self.callback(pcm, len(pcm) // (2 * self.channels), None, status)


class Device:
    """An input device that accepts some (rate, channels) pairs and refuses the rest."""

    def __init__(self, *accepts: tuple[int, int]) -> None:
        self.accepts = accepts or ((RATE, 1),)
        self.attempts: list[tuple[int, int]] = []
        self.streams: list[FakeStream] = []
        self.devices: list[str | int | None] = []

    def factory(
        self,
        *,
        samplerate: int,
        channels: int,
        blocksize: int,
        device: str | int | None,
        callback,
    ) -> FakeStream:
        self.attempts.append((samplerate, channels))
        self.devices.append(device)
        if (samplerate, channels) not in self.accepts:
            raise OSError("Invalid number of channels [PaErrorCode -9998]")
        stream = FakeStream(callback, samplerate=samplerate, channels=channels, blocksize=blocksize)
        self.streams.append(stream)
        return stream

    @property
    def stream(self) -> FakeStream:
        return self.streams[-1]


def microphone(*accepts: tuple[int, int], **config: object) -> tuple[Microphone, Device]:
    device = Device(*accepts)
    mic = Microphone(SpeechConfig(**config), stream_factory=device.factory)
    return mic, device


async def settle() -> None:
    """Let the loop run the handovers the audio thread queued, and the reader read."""
    for _ in range(4):
        await asyncio.sleep(0)


async def pump(stream: FakeStream, frame: bytes, count: int) -> None:
    for _ in range(count):
        stream.emit(frame)
    await settle()


# ---------------------------------------------------------------------------
# Opening
# ---------------------------------------------------------------------------
class TestOpening:
    async def test_the_device_is_asked_for_what_the_tracker_needs(self):
        mic, device = microphone()

        mic.open()

        assert device.attempts == [(RATE, 1)]
        assert device.stream.started is True
        assert device.stream.blocksize == 320  # 20ms of samples, not bytes
        assert mic.is_open is True
        assert mic.resampling is False

    async def test_the_configured_device_is_the_one_opened(self):
        # By name is how a user picks a headset in Settings; by index is what
        # sounddevice's own device list gives.
        mic, device = microphone(input_device="Yeti Stereo Microphone")

        mic.open()

        assert device.devices == ["Yeti Stereo Microphone"]

    async def test_opening_twice_does_not_open_twice(self):
        mic, device = microphone()

        mic.open()
        mic.open()

        assert len(device.streams) == 1

    async def test_a_device_that_refuses_mono_is_opened_in_stereo(self):
        mic, device = microphone((RATE, 2))

        mic.open()

        assert device.attempts == [(RATE, 1), (RATE, 2)]
        assert mic.resampling is True

    async def test_a_device_that_refuses_the_rate_is_opened_at_one_it_has(self):
        # Most USB interfaces. Refusing to record here would be a bug, not a
        # limitation: the frame can be converted on its way out.
        mic, device = microphone((48_000, 1))

        mic.open()

        assert device.attempts == [(RATE, 1), (RATE, 2), (48_000, 1)]
        assert mic.resampling is True

    async def test_forty_four_one_is_tried_as_well(self):
        mic, device = microphone((44_100, 2))

        mic.open()

        assert device.attempts[-1] == (44_100, 2)
        assert mic.is_open is True

    async def test_changing_channels_is_preferred_over_changing_rate(self):
        # Downmixing is exact; resampling is interpolation. Given both, take the
        # one that does not touch the samples.
        mic, device = microphone((RATE, 2), (48_000, 1))

        mic.open()

        assert device.stream.samplerate == RATE
        assert device.stream.channels == 2

    async def test_a_device_that_refuses_everything_says_what_was_tried(self):
        # The message has to carry the device and every rate attempted, because
        # this is the error a user will paste into an issue.
        mic, _ = microphone((8000, 1), input_device="Line In")

        with pytest.raises(MicrophoneError, match=r"Line In.*16000Hz/1ch, 16000Hz/2ch"):
            mic.open()

        assert mic.is_open is False

    async def test_the_default_device_is_named_as_such(self):
        mic, _ = microphone((8000, 1))

        with pytest.raises(MicrophoneError, match=r"\(default\)"):
            mic.open()

    async def test_the_underlying_error_is_kept_in_the_message(self):
        mic, _ = microphone((8000, 1))

        with pytest.raises(MicrophoneError, match="PaErrorCode"):
            mic.open()

    async def test_closing_stops_and_closes_the_stream(self):
        mic, device = microphone()
        mic.open()

        mic.close()

        assert device.stream.stopped is True
        assert device.stream.closed is True
        assert mic.is_open is False

    async def test_closing_a_microphone_that_never_opened_is_harmless(self):
        mic, _ = microphone()

        mic.close()

        assert mic.is_open is False

    async def test_it_works_as_an_async_context_manager(self):
        mic, device = microphone()

        async with mic as opened:
            assert opened is mic
            assert mic.is_open is True

        assert device.stream.closed is True

    async def test_a_missing_library_names_the_extra_to_install(self, monkeypatch):
        # None in sys.modules is what a blocked import looks like, and it is the
        # state of a machine that ran `pip install -e .` without [voice].
        monkeypatch.setitem(sys.modules, "sounddevice", None)

        with pytest.raises(MicrophoneUnavailable, match=r"deskagent\[voice\]"):
            Microphone().open()


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------
class TestFrames:
    async def test_frames_come_out_exactly_as_the_device_gave_them(self):
        mic, device = microphone()
        mic.open()
        frames = mic.frames()
        device.stream.emit(LOUD)

        assert await anext(frames) == LOUD

    async def test_every_frame_is_the_size_the_tracker_expects(self):
        mic, device = microphone()
        mic.open()
        frames = mic.frames()
        await pump(device.stream, LOUD, 3)

        sizes = {len(await anext(frames)) for _ in range(3)}

        assert sizes == {mic.frame_size}

    async def test_a_stereo_device_at_another_rate_still_yields_mono_frames(self):
        # The common laptop/USB case: 48kHz stereo in, 16kHz mono out, converted
        # per frame so nothing downstream has to know it happened.
        mic, device = microphone((48_000, 2))
        mic.open()
        frames = mic.frames()
        block = level(8192, samples=960, channels=2)
        device.stream.emit(block)

        frame = await anext(frames)

        assert len(frame) == FRAME
        assert np.all(np.frombuffer(frame, dtype="<i2") == 8192)

    @pytest.mark.parametrize(("rate", "channels"), [(48_000, 2), (44_100, 2), (44_100, 1)])
    async def test_every_rate_the_mic_falls_back_to_converts_exactly(self, rate, channels):
        # One sample out and every frame is the wrong size, so the tracker raises
        # on all of them and the app never hears a word. 44.1kHz is the case that
        # would go wrong: 20ms is 882 samples, which is not a round ratio to 16k.
        mic, device = microphone((rate, channels))
        mic.open()
        frames = mic.frames()
        device.stream.emit(level(8192, samples=rate * 20 // 1000, channels=channels))

        assert len(await anext(frames)) == FRAME

    async def test_the_reported_rate_is_the_configured_one_not_the_device_one(self):
        # Anything that trusted the device's rate here would build a tracker with
        # the wrong frame size and never trigger.
        mic, _ = microphone((48_000, 2))
        mic.open()

        assert mic.sample_rate == RATE
        assert mic.frame_size == FRAME

    async def test_the_conversion_is_announced_in_the_log(self, caplog):
        mic, _ = microphone((48_000, 2))

        with caplog.at_level(logging.INFO, logger="deskagent.speech.mic"):
            mic.open()

        assert "48000Hz/2ch" in caplog.text

    async def test_an_empty_block_from_the_device_is_skipped(self):
        # A PortAudio hiccup can deliver nothing at all. Passing it on would hand
        # the tracker a zero-byte frame, which it rejects as a wrong frame size --
        # so the whole session would die of one glitch.
        mic, device = microphone()
        mic.open()
        frames = mic.frames()

        device.stream.emit(b"")
        device.stream.emit(LOUD)

        assert await anext(frames) == LOUD

    async def test_reading_before_opening_says_so(self):
        mic, _ = microphone()

        with pytest.raises(MicrophoneError, match="not open"):
            await anext(mic.frames())

    async def test_closing_ends_the_loop(self):
        mic, device = microphone()
        mic.open()
        await pump(device.stream, LOUD, 3)
        mic.close()

        got = [frame async for frame in mic.frames()]

        assert got == [LOUD] * 3


# ---------------------------------------------------------------------------
# Falling behind
# ---------------------------------------------------------------------------
class TestFallingBehind:
    async def test_a_loop_that_stops_reading_drops_frames_instead_of_growing(self):
        # Four seconds is 200 frames. Growing the queue past that would trade a
        # visible drop count for an invisible memory leak.
        mic, device = microphone()
        mic.open()

        await pump(device.stream, LOUD, 205)

        assert mic.dropped == 5

    async def test_a_full_queue_still_lets_close_end_the_loop(self):
        # The bug this pins: the closing sentinel cannot be delivered to a full
        # queue, so a reader that fell behind would wait for it forever.
        mic, device = microphone()
        mic.open()
        await pump(device.stream, LOUD, 200)

        mic.close()
        got = [frame async for frame in mic.frames()]

        # Room for the sentinel costs the oldest frame, which is 4 seconds stale.
        assert len(got) == 199

    async def test_device_overflows_are_counted(self):
        mic, device = microphone()
        mic.open()

        device.stream.emit(LOUD, status="input overflow")
        await settle()

        assert mic.overflows == 1

    async def test_drops_and_overflows_are_reported_once_at_close(self, caplog):
        mic, device = microphone()
        mic.open()
        await pump(device.stream, LOUD, 201)

        with caplog.at_level(logging.WARNING, logger="deskagent.speech.mic"):
            mic.close()

        assert "dropped 1 frame(s)" in caplog.text

    async def test_a_clean_session_says_nothing(self, caplog):
        mic, device = microphone()
        mic.open()
        await pump(device.stream, LOUD, 3)

        with caplog.at_level(logging.WARNING, logger="deskagent.speech.mic"):
            mic.close()

        assert caplog.text == ""

    async def test_a_late_callback_cannot_leak_into_the_next_question(self):
        # PortAudio can call back once more while stop() is in flight. If that
        # frame went to whichever queue is current, a reopened microphone would
        # begin the next question with a fragment of the last one.
        mic, device = microphone()
        mic.open()
        stale = device.stream
        mic.close()
        mic.open()
        frames = mic.frames()

        stale.emit(LOUD)
        await settle()
        device.stream.emit(QUIET)

        assert await anext(frames) == QUIET


# ---------------------------------------------------------------------------
# The tracker that belongs to this microphone
# ---------------------------------------------------------------------------
class TestItsOwnTracker:
    async def test_the_tracker_accepts_the_frames_this_microphone_produces(self):
        mic, _ = microphone()

        mic.tracker(detector=Ears()).feed(bytes(mic.frame_size))

    async def test_that_holds_at_a_rate_webrtcvad_cannot_take(self):
        # 22050 is a legal speech.sample_rate, so the pairing must survive it.
        mic, _ = microphone(sample_rate=22_050)

        tracker = mic.tracker()
        tracker.feed(bytes(mic.frame_size))

        assert mic.frame_size == frame_bytes(22_050)

    async def test_the_configured_vad_settings_are_the_ones_used(self):
        mic, _ = microphone(vad=VadConfig(start_ms=0))

        tracker = mic.tracker(detector=Ears())
        tracker.feed(LOUD)

        assert tracker.speaking is True


# ---------------------------------------------------------------------------
# One recorded question
# ---------------------------------------------------------------------------
class TestRecording:
    async def test_speech_then_silence_is_one_utterance(self):
        mic, device = microphone()
        mic.open()
        tracker = mic.tracker(detector=Ears())
        await pump(device.stream, LOUD, 30)
        await pump(device.stream, QUIET, 35)

        spoken = await record(mic, tracker)

        assert spoken is not None
        assert spoken.reason == "silence"
        assert spoken.speech_ms == 600

    async def test_releasing_the_button_ends_it_mid_word(self):
        mic, device = microphone()
        mic.open()
        tracker = mic.tracker(detector=Ears())
        until = asyncio.Event()
        listening = asyncio.create_task(record(mic, tracker, until=until))
        await pump(device.stream, LOUD, 30)

        until.set()
        await pump(device.stream, LOUD, 1)
        spoken = await listening

        assert spoken is not None
        assert spoken.reason == "stopped"
        assert spoken.speech_ms == 600

    async def test_a_device_that_disappears_mid_sentence_keeps_what_was_said(self):
        # A USB microphone unplugged, or the app shutting down. The question was
        # still asked, so it is still worth answering.
        mic, device = microphone()
        mic.open()
        tracker = mic.tracker(detector=Ears())
        await pump(device.stream, LOUD, 30)
        mic.close()

        spoken = await record(mic, tracker)

        assert spoken is not None
        assert spoken.reason == "stopped"

    async def test_a_stream_that_ends_with_nothing_said_produces_nothing(self):
        mic, device = microphone()
        mic.open()
        tracker = mic.tracker(detector=Ears())
        await pump(device.stream, QUIET, 10)
        mic.close()

        assert await record(mic, tracker) is None

    async def test_the_recording_is_at_the_configured_rate_after_conversion(self):
        mic, device = microphone((48_000, 2))
        mic.open()
        tracker = mic.tracker(detector=Ears())
        loud = level(8192, samples=960, channels=2)
        quiet = bytes(960 * 2 * 2)
        await pump(device.stream, loud, 30)
        await pump(device.stream, quiet, 35)

        spoken = await record(mic, tracker)

        assert spoken is not None
        assert spoken.audio.sample_rate == RATE
        assert spoken.audio.channels == 1
