"""The two ends of a spoken turn, with a scripted device instead of a sound card.

The microphone itself is tested in ``test_mic.py`` and the tracker in
``test_vad.py``; what is tested here is the *sequencing* :class:`Voice` adds, and
it is the sequencing that has the consequences a user would notice:

* the device is closed even when the recording failed -- an input stream left open
  is a red privacy indicator for as long as deskagent sits in the tray, and it is
  also what would let deskagent hear its own answer
* silence is never uploaded, so a false trigger costs nothing and invents nothing
* a release mid-sentence still produces the question that was asked
* the level handed to the orb is scaled for a ring, not a measurement

The real :class:`~deskagent.speech.vad.UtteranceTracker` and the real
:func:`~deskagent.speech.mic.record` run throughout: the frames are fake, the
logic under them is not.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

import numpy as np
import pytest

from deskagent.config import Settings, SpeechConfig, VadConfig
from deskagent.speech.audio import Audio, frame_bytes
from deskagent.speech.mic import MicrophoneError, MicrophoneUnavailable
from deskagent.speech.stt.base import SttError, Transcript
from deskagent.speech.tts.base import TtsError
from deskagent.speech.vad import UtteranceTracker
from deskagent.speech.voice import SPEECH_FULL_SCALE, Voice

RATE = 16_000
FRAME = frame_bytes(RATE)  # 640 bytes = 20ms of 16-bit mono
QUIET = bytes(FRAME)

# Short thresholds so a whole utterance fits in a readable script: two loud
# frames start it, five quiet ones end it.
BRISK = VadConfig(start_ms=40, silence_ms=100, min_utterance_ms=50)


def loud(amplitude: int = 8192) -> bytes:
    return np.full(FRAME // 2, amplitude, dtype="<i2").tobytes()


LOUD = loud()
SPOKEN = (LOUD,) * 10 + (QUIET,) * 6  # one complete utterance, ended by silence


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class Ears:
    """A detector that calls any non-silent frame speech."""

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        return any(frame)


class FakeMic:
    """A microphone that reads from a script, and remembers being opened.

    Everything :class:`Voice` and :func:`record` ask of a real
    :class:`~deskagent.speech.mic.Microphone`, and nothing else. ``release`` is
    how push-to-talk is reproduced: the event is set part-way through the script,
    exactly as a key-up would arrive mid-sentence.
    """

    def __init__(
        self,
        *script: bytes,
        fail_on_open: Exception | None = None,
        fail_on_frame: Exception | None = None,
        release: asyncio.Event | None = None,
        release_after: int = 0,
    ) -> None:
        self.script = list(script)
        self.fail_on_open = fail_on_open
        self.fail_on_frame = fail_on_frame
        self.release = release
        self.release_after = release_after
        self.sample_rate = RATE
        self.opens = 0
        self.closes = 0
        self.trackers = 0

    def tracker(self) -> UtteranceTracker:
        self.trackers += 1
        return UtteranceTracker(Ears(), BRISK, sample_rate=self.sample_rate)

    def open(self) -> None:
        self.opens += 1
        if self.fail_on_open is not None:
            raise self.fail_on_open

    def close(self) -> None:
        self.closes += 1

    async def frames(self) -> AsyncIterator[bytes]:
        for index, frame in enumerate(self.script):
            if self.release is not None and index == self.release_after:
                self.release.set()
            if self.fail_on_frame is not None and index == 1:
                raise self.fail_on_frame
            await asyncio.sleep(0)
            yield frame


class FakeTranscriber:
    name = "fake-ears"

    def __init__(self, *replies: Transcript | Exception) -> None:
        self.replies = list(replies)
        self.heard: list[Audio] = []
        self.languages: list[str | None] = []
        self.closed = 0

    async def transcribe(self, audio: Audio, *, language: str | None = None) -> Transcript:
        self.heard.append(audio)
        self.languages.append(language)
        reply = self.replies.pop(0) if self.replies else Transcript("what is this?")
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def aclose(self) -> None:
        self.closed += 1


class FakeSpeaker:
    name = "fake-voice"

    def __init__(self, *, error: Exception | None = None, cut_short: bool = False) -> None:
        self.error = error
        self.cut_short = cut_short
        self.said: list[str] = []
        self.stopped = 0
        self.closed = 0
        self.is_speaking = False

    async def say(self, text: str) -> bool:
        if self.error is not None:
            raise self.error
        self.said.append(text)
        return not self.cut_short

    def stop(self) -> None:
        self.stopped += 1

    async def aclose(self) -> None:
        self.closed += 1


def voice(
    *script: bytes,
    transcripts: tuple[Transcript | Exception, ...] = (),
    speaker: FakeSpeaker | None = None,
    **mic: object,
) -> tuple[Voice, FakeMic, FakeTranscriber, FakeSpeaker]:
    microphone = FakeMic(*script, **mic)  # type: ignore[arg-type]
    transcriber = FakeTranscriber(*transcripts)
    voiced = speaker if speaker is not None else FakeSpeaker()
    return (
        Voice(
            microphone,  # type: ignore[arg-type]
            transcriber,  # type: ignore[arg-type]
            voiced,  # type: ignore[arg-type]
            config=SpeechConfig(vad=BRISK),
        ),
        microphone,
        transcriber,
        voiced,
    )


# ---------------------------------------------------------------------------
# Hearing a question
# ---------------------------------------------------------------------------
class TestListening:
    async def test_what_was_said_comes_back_as_words(self):
        ears, _mic, transcriber, _speaker = voice(
            *SPOKEN, transcripts=(Transcript("what does this do?", language="en"),)
        )

        heard = await ears.listen()

        assert heard.text == "what does this do?"
        assert heard.language == "en"
        assert len(transcriber.heard) == 1

    async def test_the_recording_reaches_the_transcriber_intact(self):
        # 10 loud frames plus the 5 that end it, at 20ms each. The pre-roll adds
        # the room before the first word, which is what stops a clipped question.
        ears, _mic, transcriber, _ = voice(*SPOKEN)

        await ears.listen()

        recorded = transcriber.heard[0]
        assert recorded.sample_rate == RATE
        assert recorded.channels == 1
        assert recorded.duration_ms >= 200

    async def test_the_language_is_left_to_the_transcriber(self):
        # Both backends fall back to speech.stt.language themselves. Passing it
        # again here would mean two places to change it and one of them wrong.
        ears, _mic, transcriber, _ = voice(*SPOKEN)

        await ears.listen()

        assert transcriber.languages == [None]

    async def test_the_device_is_opened_and_closed_around_one_question(self):
        ears, mic, _t, _s = voice(*SPOKEN)

        await ears.listen()

        assert (mic.opens, mic.closes) == (1, 1)
        assert ears.is_listening is False

    async def test_the_tracker_is_the_microphones_own(self):
        # A tracker built anywhere else can disagree with the device about the
        # sample rate, and then every frame is the wrong size and nothing is ever
        # heard -- with no error to show for it.
        ears, mic, _t, _s = voice(*SPOKEN)

        await ears.listen()

        assert mic.trackers == 1

    async def test_silence_is_never_uploaded(self):
        # The VAD hands up nothing whenever a door closes near the microphone.
        # Sending that to a provider buys a hallucination and pays for it.
        ears, _mic, transcriber, _s = voice(*(QUIET,) * 20)

        heard = await ears.listen()

        assert heard.is_empty
        assert transcriber.heard == []

    async def test_noise_too_short_to_be_a_question_is_dropped(self):
        # One loud frame is enough to start the tracker but not enough speech to
        # clear min_utterance_ms, so it comes back as nothing said.
        ears, _mic, transcriber, _s = voice(*((LOUD,) * 2 + (QUIET,) * 8))

        heard = await ears.listen()

        assert heard.is_empty
        assert transcriber.heard == []

    async def test_a_stream_that_ends_mid_sentence_is_still_answered(self):
        # The device went away, or the app is shutting down. Whatever was said
        # before that was still a question.
        ears, _mic, transcriber, _s = voice(*(LOUD,) * 10)

        heard = await ears.listen()

        assert heard.text == "what is this?"
        assert len(transcriber.heard) == 1

    async def test_letting_go_of_the_button_ends_the_recording(self):
        release = asyncio.Event()
        ears, _mic, transcriber, _s = voice(
            *(LOUD,) * 40,
            release=release,
            release_after=10,
        )

        heard = await ears.listen(until=release)

        assert heard.text == "what is this?"
        # 10 frames of speech, not 40: the release is what ended it.
        assert transcriber.heard[0].duration_ms == 200

    async def test_a_release_before_a_word_costs_nothing(self):
        release = asyncio.Event()
        release.set()
        ears, _mic, transcriber, _s = voice(*SPOKEN)

        heard = await ears.listen(until=release)

        assert heard.is_empty
        assert transcriber.heard == []

    async def test_what_was_recorded_is_logged(self, caplog):
        ears, _mic, _t, _s = voice(*SPOKEN)

        with caplog.at_level(logging.INFO, logger="deskagent.speech.voice"):
            await ears.listen()

        assert "ending on silence" in caplog.text


class TestTheLevelRing:
    async def test_every_frame_reaches_the_ring(self):
        # Including the frame that ends the utterance, and none after it: the
        # ring goes still because the recording stopped, not because it was told.
        ears, _mic, _t, _s = voice(*SPOKEN)
        levels: list[float] = []

        await ears.listen(on_level=levels.append)

        assert len(levels) == 15  # 10 loud, then the 5 quiet ones that end it

    async def test_silence_reads_as_nothing(self):
        ears, _mic, _t, _s = voice(*(QUIET,) * 10)
        levels: list[float] = []

        await ears.listen(on_level=levels.append)

        assert set(levels) == {0.0}

    async def test_ordinary_speech_fills_a_useful_part_of_the_ring(self):
        # The reason SPEECH_FULL_SCALE exists: at 1.0 full scale this frame -- a
        # normal voice into a laptop microphone -- would move the ring by a tenth,
        # and a dead microphone would look much the same as a live one.
        ears, _mic, _t, _s = voice(*(loud(3277),) * 10)  # 0.1 of full scale
        levels: list[float] = []

        await ears.listen(on_level=levels.append)

        assert 0.5 < levels[0] < 1.0

    async def test_a_shout_is_clamped_rather_than_overflowing(self):
        ears, _mic, _t, _s = voice(*(loud(32000),) * 10)
        levels: list[float] = []

        await ears.listen(on_level=levels.append)

        assert max(levels) == 1.0

    def test_the_scale_is_the_loudness_of_speech_not_of_a_sine_wave(self):
        # Documented as a constant because it is a judgement about microphones,
        # not a measurement: ordinary speech sits well below full scale.
        assert 0.05 <= SPEECH_FULL_SCALE <= 0.3


class TestWhenTheMicrophoneFails:
    async def test_a_device_that_will_not_open_says_what_to_install(self):
        ears, mic, _t, _s = voice(
            *SPOKEN, fail_on_open=MicrophoneUnavailable("install deskagent[voice]")
        )

        with pytest.raises(MicrophoneUnavailable, match="deskagent"):
            await ears.listen()

        assert mic.closes == 1  # the finally ran even though open() raised

    async def test_a_device_that_dies_mid_sentence_still_closes(self):
        # This is the one that matters: without the finally, the stream stays open
        # and the microphone indicator stays on until the app is killed.
        ears, mic, _t, _s = voice(*SPOKEN, fail_on_frame=MicrophoneError("device removed"))

        with pytest.raises(MicrophoneError, match="removed"):
            await ears.listen()

        assert mic.closes == 1
        assert ears.is_listening is False

    async def test_a_failed_transcription_is_raised_for_the_session_to_say(self):
        ears, mic, _t, _s = voice(*SPOKEN, transcripts=(SttError("HTTP 500"),))

        with pytest.raises(SttError):
            await ears.listen()

        assert mic.closes == 1

    async def test_two_recordings_at_once_are_refused(self):
        # One device, one recording. Two would interleave frames from the same
        # stream into two half-questions.
        ears, _mic, _t, _s = voice(*(LOUD,) * 40)

        first = asyncio.create_task(ears.listen())
        await asyncio.sleep(0)
        with pytest.raises(MicrophoneError, match="already listening"):
            await ears.listen()
        await first

    async def test_the_next_question_is_heard_after_a_failure(self):
        ears, mic, transcriber, _s = voice(*SPOKEN, transcripts=(SttError("HTTP 500"),))

        with pytest.raises(SttError):
            await ears.listen()
        mic.script = list(SPOKEN)
        heard = await ears.listen()

        assert heard.text == "what is this?"
        assert len(transcriber.heard) == 2


# ---------------------------------------------------------------------------
# Saying an answer
# ---------------------------------------------------------------------------
class TestSpeaking:
    async def test_the_answer_is_handed_to_the_speaker(self):
        ears, _mic, _t, speaker = voice()

        finished = await ears.say("The crossfader blends the decks.")

        assert finished is True
        assert speaker.said == ["The crossfader blends the decks."]

    async def test_an_interrupted_answer_reports_that_it_was_cut(self):
        ears, _mic, _t, _s = voice(speaker=FakeSpeaker(cut_short=True))

        assert await ears.say("a long explanation") is False

    async def test_a_voice_that_cannot_speak_raises_for_the_session(self):
        ears, _mic, _t, _s = voice(speaker=FakeSpeaker(error=TtsError("HTTP 502")))

        with pytest.raises(TtsError):
            await ears.say("anything")

    async def test_stopping_reaches_the_speaker(self):
        # Synchronous on purpose: the caller is a key handler, which cannot await.
        ears, _mic, _t, speaker = voice()

        ears.stop()

        assert speaker.stopped == 1

    async def test_whether_it_is_speaking_comes_from_the_speaker(self):
        ears, _mic, _t, speaker = voice()

        assert ears.is_speaking is False
        speaker.is_speaking = True
        assert ears.is_speaking is True


class TestClosing:
    async def test_everything_it_opened_is_let_go_of(self):
        ears, mic, transcriber, speaker = voice()

        await ears.aclose()

        assert mic.closes == 1
        assert transcriber.closed == 1
        assert speaker.closed == 1

    async def test_the_names_are_reported_for_the_log_and_the_banner(self):
        ears, _mic, _t, _s = voice()

        assert ears.transcriber == "fake-ears"
        assert ears.speaker == "fake-voice"


class TestBuildingFromSettings:
    def test_the_configured_backends_are_the_ones_built(self):
        settings = Settings.model_validate(
            {"speech": {"stt": {"backend": "cloud"}, "tts": {"backend": "none"}}}
        )

        built = Voice.from_settings(settings)

        assert built.transcriber == "cloud"
        assert built.speaker == "none"

    def test_nothing_touches_the_audio_device_until_it_is_used(self):
        # `deskagent listen` builds this before the orb is shown. Opening the
        # device here would light the microphone indicator while idle.
        built = Voice.from_settings(
            Settings.model_validate({"speech": {"tts": {"backend": "none"}}})
        )

        assert built.is_listening is False
        assert built.is_speaking is False
