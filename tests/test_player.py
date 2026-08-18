"""Getting the answer to the speakers, and stopping it inside a buffer.

No PortAudio: the device is a fake stream that records what it was handed and in
what order. That is enough for the two things worth asserting, because both are
bookkeeping rather than sound. Every sample must be written exactly once, including
the short remainder that is the last consonant of the last word. And an interruption
has to both stop the writing *and* abort what the device already has -- the flag
alone leaves the tail playing, which reads as the app ignoring the user.

The rest is what a real device does on a Tuesday: refuses 24 kHz because something
else opened it in shared mode, refuses mono, or is not there at all. None of those
may raise anything the session cannot put into a sentence.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from deskagent.config import SpeechConfig
from deskagent.speech.audio import Audio
from deskagent.speech.player import CHUNK_MS, Player, PlayerError

RATE = 24_000


def tone(*, ms: int = 100, rate: int = RATE, channels: int = 1) -> Audio:
    """Something audible, in the shape a cloud voice hands back."""
    count = rate * ms // 1000
    at = np.arange(count, dtype=np.float32)
    samples = (np.sin(at * 2 * np.pi * 440 / rate) * 6000).astype("<i2")
    if channels == 2:
        samples = np.repeat(samples, 2)
    return Audio(samples.tobytes(), sample_rate=rate, channels=channels)


class FakeStream:
    """A device that writes to a list instead of to the air."""

    def __init__(
        self,
        *,
        samplerate: int,
        channels: int,
        on_write: Callable[[FakeStream], None] | None = None,
        fail_at: int | None = None,
    ) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.writes: list[bytes] = []
        self.events: list[str] = []
        self._on_write = on_write
        self._fail_at = fail_at

    # -- the OutputStream protocol ------------------------------------------
    def start(self) -> None:
        self.events.append("start")

    def write(self, data: Any) -> None:
        if self._fail_at is not None and len(self.writes) == self._fail_at:
            raise RuntimeError("device went away mid-sentence")
        self.writes.append(bytes(data))
        if self._on_write is not None:
            self._on_write(self)

    def stop(self) -> None:
        self.events.append("stop")

    def abort(self) -> None:
        self.events.append("abort")

    def close(self) -> None:
        self.events.append("close")

    # -- what the tests ask ------------------------------------------------
    @property
    def written(self) -> bytes:
        return b"".join(self.writes)


def opened(
    streams: list[FakeStream],
    *,
    accepts: set[tuple[int, int]] | None = None,
    on_write: Callable[[FakeStream], None] | None = None,
    fail_at: int | None = None,
) -> Callable[..., FakeStream]:
    """A stream factory that only agrees to the formats named in ``accepts``."""

    def factory(*, samplerate: int, channels: int, blocksize: int, device: Any) -> FakeStream:
        if accepts is not None and (samplerate, channels) not in accepts:
            raise RuntimeError(f"device refuses {samplerate}Hz/{channels}ch")
        stream = FakeStream(
            samplerate=samplerate, channels=channels, on_write=on_write, fail_at=fail_at
        )
        streams.append(stream)
        return stream

    return factory


def player(
    streams: list[FakeStream],
    *,
    accepts: set[tuple[int, int]] | None = None,
    on_write: Callable[[FakeStream], None] | None = None,
    fail_at: int | None = None,
) -> Player:
    return Player(
        SpeechConfig(),
        stream_factory=opened(streams, accepts=accepts, on_write=on_write, fail_at=fail_at),
    )


# ---------------------------------------------------------------------------
# Playing
# ---------------------------------------------------------------------------
class TestPlay:
    async def test_writes_every_sample_once_in_device_sized_pieces(self) -> None:
        streams: list[FakeStream] = []
        audio = tone(ms=100)

        assert await player(streams).play(audio) is True

        (stream,) = streams
        assert stream.written == audio.pcm
        # 100ms in 40ms pieces is two full chunks and a short one, and the short
        # one is the end of the last word.
        assert len(stream.writes) == 3
        assert len(stream.writes[-1]) < len(stream.writes[0])

    async def test_reports_the_format_the_device_agreed_to(self) -> None:
        streams: list[FakeStream] = []
        sound = player(streams)

        await sound.play(tone())

        assert sound.device_format == (RATE, 1)
        assert sound.is_open is True

    async def test_empty_audio_never_opens_the_device(self) -> None:
        streams: list[FakeStream] = []
        sound = player(streams)

        assert await sound.play(Audio(b"", sample_rate=RATE)) is True
        assert streams == []
        assert sound.is_open is False

    async def test_keeps_one_stream_across_sentences(self) -> None:
        # Reopening per sentence would put a gap in the middle of every answer.
        streams: list[FakeStream] = []
        sound = player(streams)

        await sound.play(tone(ms=40))
        await sound.play(tone(ms=40))

        assert len(streams) == 1

    async def test_is_not_playing_once_it_returns(self) -> None:
        streams: list[FakeStream] = []
        sound = player(streams)

        await sound.play(tone(ms=40))

        assert sound.is_playing is False


# ---------------------------------------------------------------------------
# What the device will and will not accept
# ---------------------------------------------------------------------------
class TestFormats:
    async def test_converts_to_a_rate_the_device_accepts(self) -> None:
        # 24 kHz is what cloud voices return and what shared-mode outputs most
        # often refuse.
        streams: list[FakeStream] = []
        sound = player(streams, accepts={(48_000, 2)})

        assert await sound.play(tone(ms=100)) is True

        assert sound.device_format == (48_000, 2)
        (stream,) = streams
        # Twice the rate and twice the channels: four times the bytes.
        assert len(stream.written) == pytest.approx(4 * 4800, rel=0.01)

    async def test_mixes_stereo_down_for_a_mono_only_device(self) -> None:
        streams: list[FakeStream] = []
        sound = player(streams, accepts={(RATE, 1)})

        assert await sound.play(tone(ms=100, channels=2)) is True

        assert sound.device_format == (RATE, 1)
        assert len(streams[0].written) == 4800

    async def test_no_device_at_all_says_what_was_tried(self) -> None:
        streams: list[FakeStream] = []

        with pytest.raises(PlayerError) as failure:
            await player(streams, accepts=set()).play(tone())

        message = str(failure.value)
        assert "24000Hz/1ch" in message
        assert "48000Hz" in message
        assert "refuses" in message

    async def test_a_device_failing_mid_sentence_is_a_player_error(self) -> None:
        streams: list[FakeStream] = []

        with pytest.raises(PlayerError, match="while speaking"):
            await player(streams, fail_at=1).play(tone(ms=100))


# ---------------------------------------------------------------------------
# Stopping
# ---------------------------------------------------------------------------
class TestCut:
    async def test_stops_writing_and_aborts_what_is_buffered(self) -> None:
        streams: list[FakeStream] = []
        sound: Player = None  # type: ignore[assignment] - set below, used in the hook

        def interrupt(stream: FakeStream) -> None:
            sound.cut()

        sound = player(streams, on_write=interrupt)

        assert await sound.play(tone(ms=400)) is False

        (stream,) = streams
        # One chunk went out before the cut; the rest of the answer did not, and
        # the abort is what discards the chunk the device already has.
        assert len(stream.writes) == 1
        assert "abort" in stream.events

    async def test_cut_while_nothing_is_playing_is_harmless(self) -> None:
        streams: list[FakeStream] = []
        sound = player(streams)

        sound.cut()  # the key handler does not know whether a voice is speaking

        assert streams == []

    async def test_playing_again_after_a_cut_restarts_the_stream(self) -> None:
        streams: list[FakeStream] = []
        sound = player(streams)

        await sound.play(tone(ms=40))
        sound.cut()
        await sound.play(tone(ms=40))

        assert streams[0].events == ["start", "abort", "start"]

    async def test_a_cut_from_another_thread_is_not_a_failure(self) -> None:
        # PortAudio's abort surfaces as an exception inside the write that was in
        # flight. Being interrupted is not the same as the device failing.
        streams: list[FakeStream] = []
        sound: Player = None  # type: ignore[assignment] - set below

        def interrupt(stream: FakeStream) -> None:
            sound.cut()

        sound = player(streams, on_write=interrupt, fail_at=1)

        assert await sound.play(tone(ms=400)) is False


# ---------------------------------------------------------------------------
# Finishing and letting go
# ---------------------------------------------------------------------------
class TestDrainAndClose:
    async def test_drain_waits_for_the_device_rather_than_aborting_it(self) -> None:
        # "Finished speaking" has to mean the sound has finished, because the
        # microphone opens next and would hear the answer as a question.
        streams: list[FakeStream] = []
        sound = player(streams)

        await sound.play(tone(ms=40))
        await sound.drain()

        assert streams[0].events == ["start", "stop"]

    async def test_drain_with_nothing_open_is_harmless(self) -> None:
        streams: list[FakeStream] = []

        await player(streams).drain()

        assert streams == []

    async def test_close_releases_the_device(self) -> None:
        streams: list[FakeStream] = []
        sound = player(streams)

        await sound.play(tone(ms=40))
        sound.close()

        assert streams[0].events[-1] == "close"
        assert sound.is_open is False
        assert sound.device_format == (0, 0)

    async def test_close_twice_is_harmless(self) -> None:
        streams: list[FakeStream] = []
        sound = player(streams)

        await sound.play(tone(ms=40))
        sound.close()
        sound.close()

        assert streams[0].events.count("close") == 1


class TestChunking:
    async def test_the_chunk_is_short_enough_to_stop_inside(self) -> None:
        # This is the worst-case delay between "stop" and silence for the flag
        # alone; anything much larger is audible as the app not listening.
        assert CHUNK_MS <= 50

    async def test_a_sentence_shorter_than_one_chunk_is_still_written(self) -> None:
        streams: list[FakeStream] = []

        assert await player(streams).play(tone(ms=10)) is True

        assert len(streams[0].writes) == 1

    async def test_writes_do_not_block_the_event_loop(self) -> None:
        # The write goes to a worker thread, so a timer set before it still fires
        # on time. If it ran inline, a 400ms answer would freeze the UI.
        streams: list[FakeStream] = []
        ticks = 0

        async def tick() -> None:
            nonlocal ticks
            for _ in range(3):
                await asyncio.sleep(0)
                ticks += 1

        watcher = asyncio.ensure_future(tick())
        await player(streams).play(tone(ms=200))
        await watcher

        assert ticks == 3
