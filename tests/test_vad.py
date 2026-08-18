"""When deskagent decides you started talking, and when you finished.

The detectors get a thin test each -- they are somebody else's algorithm, and what
matters is that a missing extra degrades instead of crashing, and that a
misconfigured frame size says so out loud rather than never triggering.

The tracker gets the real attention, because every one of its failures is a bug a
user would describe as "it doesn't work" with nothing in the log:

* trigger too eagerly and a closing door asks the AI a question
* trigger too late and the recording starts at "eskagent, what is this"
* end too eagerly and the question is cut off mid-sentence
* never end and the app holds the microphone open forever

All of it is frame counting, so all of it is driven by synthetic frames here: no
microphone, no timing, no flakiness.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from deskagent.config import VadConfig
from deskagent.speech.audio import Audio, AudioError, frame_bytes
from deskagent.speech.vad import (
    MIN_SPEECH_RMS,
    DetectorUnavailable,
    EnergyDetector,
    SpeechDetector,
    UtteranceTracker,
    WebRtcDetector,
    build_detector,
)

RATE = 16_000
FRAME = frame_bytes(RATE)  # 640 bytes = 20ms
QUIET = bytes(FRAME)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
def level(amplitude: int) -> bytes:
    """One frame at a constant amplitude, so its rms is amplitude/32768."""
    return np.full(FRAME // 2, amplitude, dtype="<i2").tobytes()


LOUD = level(8192)  # rms 0.25: unmistakably somebody talking


class Ears:
    """A detector that calls any non-silent frame speech.

    Lets a test read as the thing it is testing -- ``feed(LOUD)`` versus
    ``feed(QUIET)`` -- instead of as a list of booleans to keep in step.
    """

    def __init__(self) -> None:
        self.frames = 0

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        self.frames += 1
        return any(frame)


def tracker(**overrides: int) -> UtteranceTracker:
    return UtteranceTracker(Ears(), VadConfig(**overrides), sample_rate=RATE)


def feed(listening: UtteranceTracker, frame: bytes, count: int) -> object | None:
    """Feed the same frame ``count`` times, returning the first utterance produced."""
    for _ in range(count):
        done = listening.feed(frame)
        if done is not None:
            return done
    return None


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
class TestTheEnergyFallback:
    def test_silence_is_not_speech(self):
        assert EnergyDetector().is_speech(QUIET, RATE) is False

    def test_a_voice_is(self):
        assert EnergyDetector().is_speech(LOUD, RATE) is True

    def test_a_whisper_below_the_absolute_floor_never_counts(self):
        # Otherwise the floor adapts down to the noise of a silent room and the
        # detector starts hearing the room.
        barely = level(int(MIN_SPEECH_RMS * 32768 * 0.5))

        assert EnergyDetector().is_speech(barely, RATE) is False

    def test_a_steady_room_is_learned_and_then_ignored(self):
        # A laptop fan is loud enough to clear the absolute floor. What keeps it
        # from being treated as a question is that it never changes.
        detector = EnergyDetector()
        room = level(655)  # rms 0.02, comfortably above the absolute floor

        verdicts = [detector.is_speech(room, RATE) for _ in range(50)]

        assert not any(verdicts)
        assert detector.noise_floor > MIN_SPEECH_RMS

    def test_a_voice_still_lands_over_a_learned_room(self):
        detector = EnergyDetector()
        for _ in range(50):
            detector.is_speech(level(655), RATE)

        assert detector.is_speech(LOUD, RATE) is True

    def test_speech_does_not_teach_the_floor(self):
        # If it did, a long sentence would slowly redefine its own level as
        # silence and cut itself off mid-answer.
        detector = EnergyDetector()

        for _ in range(100):
            detector.is_speech(LOUD, RATE)

        assert detector.noise_floor == pytest.approx(MIN_SPEECH_RMS)

    def test_it_is_a_speech_detector(self):
        assert isinstance(EnergyDetector(), SpeechDetector)


class TestWebrtc:
    def test_silence_is_not_speech(self):
        pytest.importorskip("webrtcvad")

        assert WebRtcDetector(2).is_speech(QUIET, RATE) is False

    def test_a_frame_of_the_wrong_size_says_what_is_wrong(self):
        # webrtcvad's own message is "Error while processing frame", which sends
        # nobody anywhere. This is the mic and the detector disagreeing about the
        # frame length, and it has to be readable.
        pytest.importorskip("webrtcvad")

        with pytest.raises(AudioError, match="10, 20 or 30ms"):
            WebRtcDetector(2).is_speech(bytes(100), RATE)

    def test_an_unsupported_rate_says_so_too(self):
        pytest.importorskip("webrtcvad")

        with pytest.raises(AudioError, match="8/16/32/48kHz"):
            WebRtcDetector(2).is_speech(bytes(frame_bytes(22_050)), 22_050)

    def test_it_is_a_speech_detector(self):
        pytest.importorskip("webrtcvad")

        assert isinstance(WebRtcDetector(2), SpeechDetector)


class TestChoosingADetector:
    def test_webrtc_is_used_when_it_is_installed(self):
        pytest.importorskip("webrtcvad")

        assert isinstance(build_detector(VadConfig(), sample_rate=RATE), WebRtcDetector)

    def test_a_rate_webrtc_cannot_take_falls_back(self):
        # speech.sample_rate allows 8000-48000, so 22050 is a legal config that
        # webrtcvad simply refuses.
        assert isinstance(build_detector(VadConfig(), sample_rate=22_050), EnergyDetector)

    def test_the_fallback_is_explained_in_the_log(self, caplog):
        with caplog.at_level(logging.INFO, logger="deskagent.speech.vad"):
            build_detector(VadConfig(), sample_rate=22_050)

        assert "22050Hz" in caplog.text

    def test_a_missing_extra_degrades_instead_of_crashing(self, caplog, monkeypatch):
        # The state of a fresh `pip install -e .` without [wakeword]: voice must
        # still work, worse.
        def missing(_aggressiveness: int) -> WebRtcDetector:
            raise DetectorUnavailable("webrtcvad is not installed; install deskagent[wakeword]")

        monkeypatch.setattr("deskagent.speech.vad.WebRtcDetector", missing)

        with caplog.at_level(logging.INFO, logger="deskagent.speech.vad"):
            detector = build_detector(VadConfig(), sample_rate=RATE)

        assert isinstance(detector, EnergyDetector)
        assert "deskagent[wakeword]" in caplog.text


# ---------------------------------------------------------------------------
# Starting
# ---------------------------------------------------------------------------
class TestStarting:
    def test_nothing_is_recorded_while_the_room_is_quiet(self):
        listening = tracker()

        assert feed(listening, QUIET, 200) is None
        assert listening.speaking is False

    def test_speech_has_to_persist_before_it_is_believed(self):
        # start_ms 200 = 10 frames. A single loud frame is a keyboard, not a
        # question.
        listening = tracker()

        feed(listening, LOUD, 9)

        assert listening.speaking is False

    def test_and_then_it_is(self):
        listening = tracker()

        feed(listening, LOUD, 10)

        assert listening.speaking is True

    def test_a_broken_run_starts_the_count_again(self):
        listening = tracker()

        feed(listening, LOUD, 9)
        listening.feed(QUIET)
        feed(listening, LOUD, 9)

        assert listening.speaking is False

    def test_the_room_before_the_first_word_is_kept(self):
        # The whole point of the pre-roll: by the time 200ms of speech has proved
        # itself, that speech is already in the past. Without this the transcriber
        # is handed "ey deskagent" and has to guess.
        listening = tracker()
        feed(listening, QUIET, 20)
        feed(listening, LOUD, 30)
        spoken = feed(listening, QUIET, 35)

        assert spoken is not None
        frames = spoken.audio.frames()
        lead = next(index for index, frame in enumerate(frames) if any(frame))
        # 200ms of start_ms plus 300ms of pre-roll is 25 frames, ten of which were
        # the speech that triggered it: 15 frames of room in front of the word.
        assert lead == 15

    def test_a_zero_start_means_the_very_next_frame(self):
        listening = tracker(start_ms=0)

        listening.feed(LOUD)

        assert listening.speaking is True


# ---------------------------------------------------------------------------
# Ending
# ---------------------------------------------------------------------------
class TestEnding:
    def test_silence_ends_the_question(self):
        listening = tracker()
        feed(listening, LOUD, 30)

        spoken = feed(listening, QUIET, 35)

        assert spoken is not None
        assert spoken.reason == "silence"
        assert listening.speaking is False

    def test_a_pause_between_words_does_not(self):
        # silence_ms is 700; people stop for a few hundred milliseconds mid
        # sentence, and cutting there loses the rest of the question.
        listening = tracker()
        feed(listening, LOUD, 30)

        assert feed(listening, QUIET, 34) is None
        assert listening.speaking is True

    def test_a_pause_and_then_more_speech_is_one_question(self):
        listening = tracker()
        feed(listening, LOUD, 20)
        feed(listening, QUIET, 10)
        feed(listening, LOUD, 20)

        spoken = feed(listening, QUIET, 35)

        assert spoken is not None
        assert spoken.speech_ms == 800  # 40 frames of speech, the pause excluded

    def test_the_recording_covers_the_speech_and_the_silence_that_ended_it(self):
        listening = tracker()
        feed(listening, QUIET, 20)
        feed(listening, LOUD, 30)

        spoken = feed(listening, QUIET, 35)

        assert spoken is not None
        # 25 frames of pre-roll (15 room + 10 trigger), 20 more of speech, 35 of
        # silence. The trailing silence is kept so a soft final consonant is not
        # clipped off the end of the question.
        assert spoken.duration_ms == (25 + 20 + 35) * 20
        assert spoken.speech_ms == 600

    def test_somebody_who_never_stops_is_cut_off_at_the_limit(self):
        # Otherwise a stuck detector holds the microphone open and the app never
        # answers anything again.
        listening = tracker(max_utterance_ms=1000)

        spoken = feed(listening, LOUD, 200)

        assert spoken is not None
        assert spoken.reason == "limit"
        assert spoken.duration_ms == 1000

    def test_the_tracker_is_ready_for_the_next_question_immediately(self):
        listening = tracker()
        feed(listening, LOUD, 30)
        feed(listening, QUIET, 35)

        feed(listening, LOUD, 30)
        second = feed(listening, QUIET, 35)

        assert second is not None
        assert second.speech_ms == 600


# ---------------------------------------------------------------------------
# Noise that is not a question
# ---------------------------------------------------------------------------
class TestFalseTriggers:
    def test_a_cough_is_dropped_rather_than_transcribed(self):
        # 240ms of noise clears start_ms but not min_utterance_ms. Handing it up
        # would spend a request and answer a question nobody asked.
        listening = tracker()
        feed(listening, LOUD, 12)

        assert feed(listening, QUIET, 35) is None

    def test_and_it_is_counted_so_a_quiet_session_can_be_explained(self):
        listening = tracker()
        feed(listening, LOUD, 12)
        feed(listening, QUIET, 35)

        assert listening.discarded == 1

    def test_the_tracker_keeps_listening_afterwards(self):
        # The failure this guards against: one door slam and the microphone is
        # deaf for the rest of the session.
        listening = tracker()
        feed(listening, LOUD, 12)
        feed(listening, QUIET, 35)

        feed(listening, LOUD, 30)
        spoken = feed(listening, QUIET, 35)

        assert spoken is not None

    def test_it_is_said_in_the_log_at_debug(self, caplog):
        listening = tracker()

        with caplog.at_level(logging.DEBUG, logger="deskagent.speech.vad"):
            feed(listening, LOUD, 12)
            feed(listening, QUIET, 35)

        assert "240ms" in caplog.text


# ---------------------------------------------------------------------------
# Push to talk
# ---------------------------------------------------------------------------
class TestReleasingTheButton:
    def test_stopping_hands_over_what_was_said(self):
        listening = tracker()
        feed(listening, LOUD, 30)

        spoken = listening.stop()

        assert spoken is not None
        assert spoken.reason == "stopped"
        assert spoken.speech_ms == 600

    def test_stopping_without_waiting_for_the_silence(self):
        # The button is the user saying "that's the question"; there is no reason
        # to sit through silence_ms after it.
        listening = tracker()
        feed(listening, LOUD, 30)

        spoken = listening.stop()

        assert spoken is not None
        assert spoken.duration_ms == 600

    def test_a_stray_click_produces_nothing(self):
        listening = tracker()

        assert listening.stop() is None
        assert listening.discarded == 0

    def test_a_click_and_a_grunt_produces_nothing_either(self):
        listening = tracker()
        feed(listening, LOUD, 12)

        assert listening.stop() is None
        assert listening.discarded == 1

    def test_stopping_leaves_the_tracker_usable(self):
        listening = tracker()
        feed(listening, LOUD, 30)
        listening.stop()

        assert listening.speaking is False
        assert listening.collected_ms == 0
        feed(listening, LOUD, 30)
        assert listening.stop() is not None

    def test_resetting_forgets_the_recording_but_not_the_count(self):
        listening = tracker()
        feed(listening, LOUD, 12)
        feed(listening, QUIET, 35)
        feed(listening, LOUD, 20)

        listening.reset()

        assert listening.speaking is False
        assert listening.discarded == 1


# ---------------------------------------------------------------------------
# Frames the tracker cannot use
# ---------------------------------------------------------------------------
class TestFramesThatDoNotFit:
    def test_a_short_frame_names_both_sizes(self):
        # The mic and the tracker disagreeing about frame length would otherwise
        # be a detector that never fires, with nothing in the log.
        listening = tracker()

        with pytest.raises(AudioError, match="expected 640-byte frames"):
            listening.feed(bytes(320))

    def test_a_rate_too_low_for_a_frame_is_refused_at_construction(self):
        with pytest.raises(AudioError, match="holds no samples"):
            UtteranceTracker(Ears(), sample_rate=8000, frame_ms=0)

    def test_the_recording_is_audio_at_the_rate_it_was_fed(self):
        listening = tracker()
        feed(listening, LOUD, 30)

        spoken = listening.stop()

        assert spoken is not None
        assert isinstance(spoken.audio, Audio)
        assert spoken.audio.sample_rate == RATE
        assert spoken.audio.channels == 1

    def test_the_default_config_is_used_when_none_is_given(self):
        listening = UtteranceTracker(Ears(), sample_rate=RATE)

        feed(listening, LOUD, 10)

        assert listening.speaking is True

    def test_the_progress_of_a_recording_can_be_read(self):
        # The orb shows a level ring while this climbs.
        listening = tracker()
        feed(listening, LOUD, 15)

        assert listening.collected_ms == 300  # 10 of pre-roll plus 5 more
