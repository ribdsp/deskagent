"""Speaking a whole answer: one sentence ahead, and stopping mid-word.

Two speakers, both driven without a sound card. The pipelined one gets a fake
synthesizer and a fake device that record what happened and in which order, because
the thing worth asserting is exactly that order: the second sentence has to be on
its way while the first is still playing, or the pipeline is only added complexity.
The system one gets a fake process, because what matters there is that the answer
goes in on stdin and that an interruption kills the engine rather than waiting for
it to reach a full stop.

The interruption cases are the point of this file. Somebody talking over the second
sentence must not pay for the third, a sentence abandoned halfway must not leave a
task complaining at exit, and a voice cut off while it was still being synthesised
must report that it was cut off -- not that it finished.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

from deskagent.config import TtsConfig
from deskagent.speech.audio import Audio
from deskagent.speech.player import PlayerError, PlayerUnavailable
from deskagent.speech.tts.base import SpeakerUnavailable, TtsError
from deskagent.speech.tts.os_native import OsSpeaker, voice_commands
from deskagent.speech.tts.pipeline import PipelineSpeaker

RATE = 24_000

# Three sentences, each long enough that the splitter keeps them apart.
ANSWER = (
    "Tekan tombol CUE untuk menandai awal lagu. "
    "Lalu geser crossfader itu ke kanan sedikit. "
    "Terakhir naikkan volume deck kiri perlahan."
)
PIECES = (
    "Tekan tombol CUE untuk menandai awal lagu.",
    "Lalu geser crossfader itu ke kanan sedikit.",
    "Terakhir naikkan volume deck kiri perlahan.",
)


def tone(ms: int = 120) -> Audio:
    count = RATE * ms // 1000
    at = np.arange(count, dtype=np.float32)
    return Audio((np.sin(at / 40) * 6000).astype("<i2").tobytes(), sample_rate=RATE)


# ---------------------------------------------------------------------------
# Fakes for the pipelined speaker
# ---------------------------------------------------------------------------
class FakeSynthesizer:
    """Hands back a tone, and says in the shared log when it did."""

    name = "fake"

    def __init__(
        self,
        events: list[str],
        *,
        gate: asyncio.Event | None = None,
        delay: float = 0,
        fails: tuple[str, ...] = (),
    ) -> None:
        self._events = events
        self._gate = gate
        self._delay = delay
        self._fails = fails
        self.asked: list[str] = []
        self.finished: list[str] = []
        self.closed = False

    async def synthesize(self, text: str, *, voice: str | None = None) -> Audio:
        index = len(self.asked)
        self.asked.append(text)
        self._events.append(f"synth {index}")
        if self._gate is not None:
            await self._gate.wait()
        else:
            await asyncio.sleep(self._delay)
        if text in self._fails:
            raise TtsError("the voice endpoint fell over")
        self.finished.append(text)
        self._events.append(f"made {index}")
        return tone()

    async def aclose(self) -> None:
        self.closed = True


class FakePlayback:
    """A device that records, and can be interrupted from inside a play."""

    def __init__(
        self,
        events: list[str],
        *,
        pause: float = 0.005,
        on_play: Any = None,
        error: Exception | None = None,
    ) -> None:
        self._events = events
        self._pause = pause
        self._on_play = on_play
        self._error = error
        self._cut = False
        self.played: list[Audio] = []
        self.cuts = 0
        self.drains = 0
        self.closed = False

    async def play(self, audio: Audio) -> bool:
        self._events.append(f"play {len(self.played)}")
        self.played.append(audio)
        if self._error is not None:
            raise self._error
        if self._on_play is not None:
            self._on_play()
        if self._pause:
            await asyncio.sleep(self._pause)
        return not self._cut

    def cut(self) -> None:
        self._cut = True
        self.cuts += 1
        self._events.append("cut")

    async def drain(self) -> None:
        self.drains += 1
        self._events.append("drain")

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# The pipelined speaker
# ---------------------------------------------------------------------------
class TestPipelineSpeaker:
    async def test_makes_the_next_sentence_while_this_one_plays(self) -> None:
        # The whole reason this class exists. Sentence 1 is made, played, and
        # sentence 2 is made during that playback -- not after it.
        events: list[str] = []
        synthesizer = FakeSynthesizer(events)
        playback = FakePlayback(events)

        assert await PipelineSpeaker(synthesizer, playback).say(ANSWER) is True

        assert events == [
            "synth 0",
            "made 0",
            "play 0",
            "synth 1",
            "made 1",
            "play 1",
            "synth 2",
            "made 2",
            "play 2",
            "drain",
        ]
        assert synthesizer.asked == list(PIECES)

    async def test_waits_for_the_device_before_saying_it_finished(self) -> None:
        events: list[str] = []
        playback = FakePlayback(events)

        await PipelineSpeaker(FakeSynthesizer(events), playback).say(ANSWER)

        assert playback.drains == 1
        assert events[-1] == "drain"

    async def test_pipelining_off_asks_for_the_whole_answer_at_once(self) -> None:
        events: list[str] = []
        synthesizer = FakeSynthesizer(events)
        speaker = PipelineSpeaker(
            synthesizer, FakePlayback(events), config=TtsConfig(sentence_pipeline=False)
        )

        assert await speaker.say("**Tekan** tombol cue. Lalu geser crossfader.") is True

        assert synthesizer.asked == ["Tekan tombol cue. Lalu geser crossfader."]

    async def test_nothing_speakable_costs_nothing(self) -> None:
        events: list[str] = []
        synthesizer = FakeSynthesizer(events)
        playback = FakePlayback(events)

        assert await PipelineSpeaker(synthesizer, playback).say("---\n**  **") is True

        assert synthesizer.asked == []
        assert playback.played == []
        assert playback.drains == 0

    async def test_is_speaking_only_while_it_is(self) -> None:
        events: list[str] = []
        speaker = PipelineSpeaker(FakeSynthesizer(events), FakePlayback(events))
        assert speaker.is_speaking is False

        said = asyncio.ensure_future(speaker.say(ANSWER))
        await asyncio.sleep(0)
        assert speaker.is_speaking is True

        await said
        assert speaker.is_speaking is False

    async def test_named_after_whatever_is_doing_the_talking(self) -> None:
        events: list[str] = []
        assert PipelineSpeaker(FakeSynthesizer(events), FakePlayback(events)).name == "fake"


class TestBargeIn:
    async def test_stopping_mid_sentence_never_asks_for_the_rest(self) -> None:
        # Talking over the second sentence must not pay for the third: that is
        # what the one-request-ahead rule buys.
        events: list[str] = []
        synthesizer = FakeSynthesizer(events)
        playback = FakePlayback(events)
        speaker = PipelineSpeaker(synthesizer, playback)
        playback._on_play = speaker.stop

        assert await speaker.say(ANSWER) is False

        assert len(playback.played) == 1
        assert playback.cuts == 1
        assert playback.drains == 0
        # Sentence 2 was already on its way when the cut landed; sentence 3 was
        # never asked for at all.
        assert synthesizer.asked == list(PIECES[:2])

    async def test_the_abandoned_sentence_is_cancelled_not_awaited(self) -> None:
        # Synthesis outlasts playback here, so the cut lands with sentence 2 in
        # flight -- the case where waiting for it would mean paying for audio
        # nobody is going to hear.
        events: list[str] = []
        synthesizer = FakeSynthesizer(events, delay=0.02)
        playback = FakePlayback(events, pause=0.002)
        speaker = PipelineSpeaker(synthesizer, playback)
        playback._on_play = speaker.stop

        assert await speaker.say(ANSWER) is False
        assert synthesizer.asked == list(PIECES[:2])  # it had started
        await asyncio.sleep(0.05)  # long enough that it would have finished

        assert synthesizer.finished == [PIECES[0]]
        assert "made 1" not in events

    async def test_stopping_during_synthesis_reports_being_cut_off(self) -> None:
        # Nothing has played yet, so there is no device to abort -- and the answer
        # still has to come back False, or the session thinks it was spoken.
        events: list[str] = []
        gate = asyncio.Event()
        synthesizer = FakeSynthesizer(events, gate=gate)
        playback = FakePlayback(events)
        speaker = PipelineSpeaker(synthesizer, playback)

        said = asyncio.ensure_future(speaker.say(ANSWER))
        await asyncio.sleep(0.001)
        assert synthesizer.asked == [PIECES[0]]

        speaker.stop()
        gate.set()

        assert await said is False
        assert playback.played == []
        assert playback.cuts == 1
        assert playback.drains == 0

    async def test_stop_with_nothing_playing_is_harmless(self) -> None:
        events: list[str] = []
        playback = FakePlayback(events)

        PipelineSpeaker(FakeSynthesizer(events), playback).stop()

        assert playback.cuts == 1  # the device is told regardless; it knows better


class TestPipelineFailures:
    async def test_a_failing_synthesizer_surfaces_as_a_tts_error(self) -> None:
        events: list[str] = []
        synthesizer = FakeSynthesizer(events, fails=PIECES[:1])

        with pytest.raises(TtsError, match="fell over"):
            await PipelineSpeaker(synthesizer, FakePlayback(events)).say(ANSWER)

    async def test_a_device_failure_is_reported_in_this_layers_words(self) -> None:
        events: list[str] = []
        playback = FakePlayback(events, error=PlayerError("output stream died"))

        with pytest.raises(TtsError, match="could not be played") as failure:
            await PipelineSpeaker(FakeSynthesizer(events), playback).say(ANSWER)

        assert "output stream died" in str(failure.value)
        assert "on screen" in failure.value.advice

    async def test_a_missing_output_library_stays_a_missing_library(self) -> None:
        # SpeakerUnavailable already says what to install; wrapping it as "could
        # not be played" would bury the one actionable sentence.
        events: list[str] = []
        playback = FakePlayback(events, error=PlayerUnavailable("install deskagent[voice]"))

        with pytest.raises(SpeakerUnavailable, match=r"deskagent\[voice\]"):
            await PipelineSpeaker(FakeSynthesizer(events), playback).say(ANSWER)

    async def test_aclose_stops_and_releases_both_sides(self) -> None:
        events: list[str] = []
        synthesizer = FakeSynthesizer(events)
        playback = FakePlayback(events)

        await PipelineSpeaker(synthesizer, playback).aclose()

        assert synthesizer.closed is True
        assert playback.closed is True
        assert playback.cuts == 1


# ---------------------------------------------------------------------------
# Fakes for the system voice
# ---------------------------------------------------------------------------
class FakePipe:
    def __init__(self) -> None:
        self.data = bytearray()
        self.closed = False

    def write(self, chunk: bytes) -> None:
        self.data.extend(chunk)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    @property
    def text(self) -> str:
        return self.data.decode("utf-8")


class FakeProcess:
    """An engine that speaks instantly, or blocks until it is killed."""

    def __init__(self, *, code: int = 0, blocks: bool = False) -> None:
        self.stdin = FakePipe()
        self.returncode: int | None = None
        self.killed = False
        self._code = code
        self._blocks = blocks
        self._gate = asyncio.Event()

    async def wait(self) -> int:
        if self._blocks:
            await self._gate.wait()
        self.returncode = -9 if self.killed else self._code
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self._gate.set()


def spawner(
    started: list[tuple[str, ...]],
    *,
    missing: tuple[str, ...] = (),
    process: FakeProcess | None = None,
) -> Any:
    """A spawn that fails for the engines named in ``missing``."""

    async def spawn(*argv: str, **options: Any) -> FakeProcess:
        started.append(tuple(argv))
        if argv[0] in missing:
            raise FileNotFoundError(2, "The system cannot find the file specified", argv[0])
        return process if process is not None else FakeProcess()

    return spawn


# ---------------------------------------------------------------------------
# The system voice
# ---------------------------------------------------------------------------
class TestVoiceCommands:
    def test_windows_puts_nothing_quotable_on_the_command_line(self) -> None:
        # The answer goes in on stdin precisely so that no part of it is ever
        # quoted; a double quote in the script itself would undo that.
        first, second = voice_commands(TtsConfig(), platform="win32")

        assert first[0] == "powershell"
        assert second[0] == "pwsh"  # only there if somebody installed it
        assert "-NoProfile" in first
        script = first[-1]
        assert "System.Speech" in script
        assert "UTF8.GetString" in script  # not the console code page
        assert all('"' not in part for part in first)

    def test_the_windows_rate_is_sapis_own_scale(self) -> None:
        assert "$voice.Rate = 0;" in voice_commands(TtsConfig(speed=1.0), platform="win32")[0][-1]
        assert "$voice.Rate = 2;" in voice_commands(TtsConfig(speed=1.4), platform="win32")[0][-1]
        assert "$voice.Rate = -2;" in voice_commands(TtsConfig(speed=0.6), platform="win32")[0][-1]
        # SAPI takes -10 to 10 and the config allows up to 4.0.
        assert "$voice.Rate = 10;" in voice_commands(TtsConfig(speed=4.0), platform="win32")[0][-1]

    def test_macos_reads_stdin_and_takes_words_per_minute(self) -> None:
        (command,) = voice_commands(TtsConfig(), platform="darwin")

        assert command == ("say", "-r", "180")
        # No text operand: say reads standard input when given none.
        assert len(command) == 3
        assert voice_commands(TtsConfig(speed=2.0), platform="darwin")[0][2] == "360"
        # Clamped well below what an engine will do with 4x.
        assert voice_commands(TtsConfig(speed=4.0), platform="darwin")[0][2] == "450"

    def test_linux_tries_whatever_the_distribution_packaged(self) -> None:
        commands = voice_commands(TtsConfig(speed=1.2), platform="linux")

        assert [command[0] for command in commands] == ["espeak-ng", "espeak", "spd-say"]
        assert "--stdin" in commands[0]
        assert commands[0][-1] == "216"
        # speech-dispatcher takes -100 to 100 instead, and must wait for the end.
        assert commands[2][:3] == ("spd-say", "-w", "-e")
        assert commands[2][-1] == "10"

    def test_no_shell_metacharacter_survives_into_an_argument(self) -> None:
        # Nothing here goes through a shell, but a stray quote in the script would
        # break Windows argument joining, which is a bug that only shows up for
        # somebody whose answer contains a quotation mark.
        for platform in ("win32", "darwin", "linux"):
            for command in voice_commands(TtsConfig(), platform=platform):
                assert all("'" not in part and '"' not in part for part in command)


class TestOsSpeaker:
    async def test_the_answer_goes_in_on_stdin_with_its_markup_removed(self) -> None:
        started: list[tuple[str, ...]] = []
        process = FakeProcess()
        speaker = OsSpeaker(spawn=spawner(started, process=process), platform="linux")

        assert await speaker.say("Tekan **CUE**, lalu lihat [docs](https://x.io).") is True

        assert process.stdin.text == "Tekan CUE, lalu lihat docs."
        assert process.stdin.closed is True
        assert speaker.engine == "espeak-ng"
        assert speaker.is_speaking is False

    async def test_one_process_for_the_whole_answer(self) -> None:
        # There is no synthesis latency to hide here, so spawning per sentence
        # would only add process startup to every full stop.
        started: list[tuple[str, ...]] = []
        speaker = OsSpeaker(spawn=spawner(started), platform="linux")

        await speaker.say(ANSWER)

        assert len(started) == 1

    async def test_nothing_speakable_never_spawns_anything(self) -> None:
        started: list[tuple[str, ...]] = []

        assert await OsSpeaker(spawn=spawner(started), platform="linux").say("---") is True

        assert started == []

    async def test_a_missing_engine_falls_through_to_the_next(self) -> None:
        started: list[tuple[str, ...]] = []
        speaker = OsSpeaker(
            spawn=spawner(started, missing=("espeak-ng",)),
            platform="linux",
        )

        assert await speaker.say("satu dua tiga") is True

        assert [command[0] for command in started] == ["espeak-ng", "espeak"]
        assert speaker.engine == "espeak"

    async def test_the_engine_that_worked_is_remembered(self) -> None:
        # Otherwise a missing espeak-ng is rediscovered once per answer.
        started: list[tuple[str, ...]] = []
        speaker = OsSpeaker(spawn=spawner(started, missing=("espeak-ng",)), platform="linux")

        await speaker.say("satu dua tiga")
        await speaker.say("empat lima enam")

        assert [command[0] for command in started] == ["espeak-ng", "espeak", "espeak"]

    async def test_no_engine_at_all_says_what_to_install(self) -> None:
        started: list[tuple[str, ...]] = []
        speaker = OsSpeaker(
            spawn=spawner(started, missing=("espeak-ng", "espeak", "spd-say")),
            platform="linux",
        )

        with pytest.raises(SpeakerUnavailable) as failure:
            await speaker.say("satu dua tiga")

        message = str(failure.value)
        assert "espeak-ng" in message
        assert "apt install" in message

    async def test_the_windows_advice_names_powershell(self) -> None:
        started: list[tuple[str, ...]] = []
        speaker = OsSpeaker(
            spawn=spawner(started, missing=("powershell", "pwsh")),
            platform="win32",
        )

        with pytest.raises(SpeakerUnavailable, match="PowerShell"):
            await speaker.say("satu dua tiga")

    async def test_an_engine_that_fails_is_reported_with_its_exit_code(self) -> None:
        started: list[tuple[str, ...]] = []
        speaker = OsSpeaker(
            spawn=spawner(started, process=FakeProcess(code=3)),
            platform="linux",
        )

        with pytest.raises(TtsError, match="exit code 3") as failure:
            await speaker.say("satu dua tiga")

        assert "on screen" in failure.value.advice

    async def test_stopping_kills_the_engine_rather_than_waiting_for_it(self) -> None:
        # The engine owns the audio device, so this is the only way to stop it
        # mid-word -- and it stops completely, with no buffer left to play out.
        started: list[tuple[str, ...]] = []
        process = FakeProcess(blocks=True)
        speaker = OsSpeaker(spawn=spawner(started, process=process), platform="linux")

        said = asyncio.ensure_future(speaker.say(ANSWER))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert speaker.is_speaking is True

        speaker.stop()

        assert await said is False
        assert process.killed is True
        assert speaker.is_speaking is False

    async def test_being_killed_is_not_reported_as_a_failure(self) -> None:
        # A killed process exits non-zero, and that is what an interruption looks
        # like from here. Raising for it would put "the voice failed" on screen
        # every time somebody pressed Esc.
        started: list[tuple[str, ...]] = []
        process = FakeProcess(blocks=True)
        speaker = OsSpeaker(spawn=spawner(started, process=process), platform="linux")

        said = asyncio.ensure_future(speaker.say(ANSWER))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        await speaker.aclose()

        assert await said is False
        assert process.returncode == -9

    async def test_stop_and_aclose_with_nothing_talking_are_harmless(self) -> None:
        started: list[tuple[str, ...]] = []
        speaker = OsSpeaker(spawn=spawner(started), platform="linux")

        speaker.stop()
        await speaker.aclose()

        assert started == []
        assert speaker.engine == ""

    async def test_a_pipe_closed_early_leaves_the_exit_code_to_speak(self) -> None:
        # An engine that exits before reading stdin gives a BrokenPipeError, which
        # says far less about what happened than its own exit code does.
        started: list[tuple[str, ...]] = []
        process = FakeProcess(code=1)

        def refuse(chunk: bytes) -> None:
            raise BrokenPipeError(32, "The pipe is being closed")

        process.stdin.write = refuse  # type: ignore[method-assign]
        speaker = OsSpeaker(spawn=spawner(started, process=process), platform="linux")

        with pytest.raises(TtsError, match="exit code 1"):
            await speaker.say("satu dua tiga")
