"""Deciding when somebody started talking, and when they stopped.

Two jobs live here, and the split matters. A *detector* answers one question about
one 20 ms frame -- "is this speech?" -- and is the only part that needs a library.
The *tracker* turns that stream of yes/no into an utterance, and is pure arithmetic
over frame counts, which is why it can be tested exhaustively without a microphone.

``webrtcvad`` is the detector worth having: it is Google's, it is what every voice
assistant uses, and it costs microseconds. But it ships as a compiled wheel behind
the ``[wakeword]`` extra, and a first-time contributor who runs ``pip install -e
.`` should still be able to talk to deskagent. So there is an energy fallback that
thresholds on loudness against a noise floor it learns as it goes. It is worse --
it will call a slammed door speech -- and that is the honest trade for working out
of the box, with the tracker's ``min_utterance_ms`` catching most of the damage.

The tracker's two least obvious decisions:

*It keeps a pre-roll.* Speech has to persist for ``start_ms`` before the tracker
believes it, and those frames have already gone past by then. Without keeping them
the recording begins mid-word, and a transcriber handed "ey deskagent" is being
asked to guess.

*A short burst is dropped, not reported.* A cough passes any detector. If the
tracker handed it up as an empty-ish utterance, something above would transcribe
silence and the app would answer a question nobody asked -- so the tracker keeps
listening instead, and only counts what it threw away.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Final, Literal, Protocol, runtime_checkable

from deskagent.config import VadConfig
from deskagent.speech.audio import FRAME_MS, Audio, AudioError, frame_bytes

__all__ = [
    "DetectorUnavailable",
    "EnergyDetector",
    "SpeechDetector",
    "Utterance",
    "UtteranceTracker",
    "WebRtcDetector",
    "build_detector",
]

log = logging.getLogger(__name__)

# The only rates webrtcvad accepts. Anything else has to be resampled first or
# fall back to the energy detector.
WEBRTC_RATES: Final = (8000, 16000, 32000, 48000)
# Kept in front of every utterance so the first syllable survives the start_ms
# wait. Generous on purpose: 300 ms of extra room costs a transcriber nothing.
PREROLL_MS: Final = 300

# -- energy fallback tuning. Numbers chosen against a quiet room with a laptop
# fan, which is the condition the fallback exists for.
# Below this, nothing counts as speech however quiet the room is -- otherwise the
# detector adapts down to the noise floor of silence and then hears silence.
MIN_SPEECH_RMS: Final = 0.012
# How far above the learned floor a frame has to be.
SPEECH_OVER_FLOOR: Final = 2.5
# How fast the floor follows the room. Slow, so a long sentence cannot drag the
# floor up to its own level and cut itself off.
FLOOR_ALPHA: Final = 0.05


class DetectorUnavailable(RuntimeError):
    """The requested detector cannot run here, with what to install to fix it."""


@runtime_checkable
class SpeechDetector(Protocol):
    """One frame in, one verdict out."""

    def is_speech(self, frame: bytes, sample_rate: int) -> bool: ...


class WebRtcDetector:
    """``webrtcvad``, imported at construction so a missing extra is catchable."""

    name = "webrtcvad"

    def __init__(self, aggressiveness: int = 2) -> None:
        try:
            import webrtcvad
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise DetectorUnavailable(
                "webrtcvad is not installed; install deskagent[wakeword] for better voice detection"
            ) from exc
        self._vad = webrtcvad.Vad(aggressiveness)

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        try:
            return bool(self._vad.is_speech(frame, sample_rate))
        except Exception as exc:
            # ``webrtcvad.Error`` is not exported from the module, so it cannot be
            # named in an except clause -- and on its own it says only "Error while
            # processing frame", for both a wrong frame size and an unsupported
            # rate. Either is a configuration bug that would otherwise look like a
            # microphone that never triggers, so both are named here instead.
            raise AudioError(
                f"webrtcvad refused a {len(frame)}-byte frame at {sample_rate}Hz "
                f"({exc}); frames must be 10, 20 or 30ms at 8/16/32/48kHz"
            ) from exc


class EnergyDetector:
    """Loudness against a noise floor it learns, for installs without the extra."""

    name = "energy"

    def __init__(
        self,
        *,
        minimum_rms: float = MIN_SPEECH_RMS,
        over_floor: float = SPEECH_OVER_FLOOR,
    ) -> None:
        self._minimum = minimum_rms
        self._over_floor = over_floor
        self._floor = minimum_rms

    @property
    def noise_floor(self) -> float:
        """The room's current loudness, as this detector understands it."""
        return self._floor

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        level = Audio(frame, sample_rate=sample_rate).rms()
        speech = level >= self._minimum and level >= self._floor * self._over_floor
        if not speech:
            # Only quiet frames teach the floor; learning from speech would mean
            # a loud talker slowly becomes their own definition of silence.
            self._floor += FLOOR_ALPHA * (level - self._floor)
            self._floor = max(self._floor, self._minimum)
        return speech


def build_detector(config: VadConfig, *, sample_rate: int) -> SpeechDetector:
    """The best detector available, saying in the log when it is not the good one."""
    if sample_rate not in WEBRTC_RATES:
        log.info(
            "webrtcvad does not support %dHz, so voice detection falls back to energy",
            sample_rate,
        )
        return EnergyDetector()
    try:
        return WebRtcDetector(config.aggressiveness)
    except DetectorUnavailable as exc:
        log.info("%s; falling back to energy detection", exc)
        return EnergyDetector()


@dataclass(frozen=True, slots=True)
class Utterance:
    """Something worth transcribing, and how it came to an end."""

    audio: Audio
    reason: Literal["silence", "limit", "stopped"]
    speech_ms: int

    @property
    def duration_ms(self) -> int:
        return self.audio.duration_ms


class UtteranceTracker:
    """Turns per-frame verdicts into one recording, per the ``speech.vad`` config.

    Fed one frame at a time; returns ``None`` while it is still listening and an
    :class:`Utterance` on the frame that completes one. Every threshold is
    converted to a frame count once, up front, so the loop itself does no
    millisecond arithmetic and cannot drift.
    """

    def __init__(
        self,
        detector: SpeechDetector,
        config: VadConfig | None = None,
        *,
        sample_rate: int,
        frame_ms: int = FRAME_MS,
    ) -> None:
        self._detector = detector
        self._config = config if config is not None else VadConfig()
        self._sample_rate = sample_rate
        self._frame_ms = frame_ms
        self._frame_size = frame_bytes(sample_rate, frame_ms=frame_ms)
        if self._frame_size <= 0:
            raise AudioError(f"a {frame_ms}ms frame holds no samples at {sample_rate}Hz")

        # At least one frame each: a zero threshold means "the next frame will do",
        # not "this can never happen".
        self._start_frames = max(1, round(self._config.start_ms / frame_ms))
        self._silence_frames = max(1, round(self._config.silence_ms / frame_ms))
        self._max_frames = max(1, round(self._config.max_utterance_ms / frame_ms))
        preroll = max(1, round((self._config.start_ms + PREROLL_MS) / frame_ms))

        self._preroll: deque[bytes] = deque(maxlen=preroll)
        self._frames: list[bytes] = []
        self._speaking = False
        self._run = 0
        self._quiet = 0
        self._speech_frames = 0
        # False triggers are counted rather than raised: the orb can show that
        # the mic is hearing *something*, and a log line explains a session that
        # felt unresponsive.
        self.discarded = 0

    # -- state ---------------------------------------------------------------
    @property
    def speaking(self) -> bool:
        """Whether an utterance is currently being recorded."""
        return self._speaking

    @property
    def collected_ms(self) -> int:
        return len(self._frames) * self._frame_ms

    # -- feeding -------------------------------------------------------------
    def feed(self, frame: bytes) -> Utterance | None:
        if len(frame) != self._frame_size:
            raise AudioError(
                f"expected {self._frame_size}-byte frames "
                f"({self._frame_ms}ms at {self._sample_rate}Hz), got {len(frame)}"
            )

        speech = self._detector.is_speech(frame, self._sample_rate)
        if not self._speaking:
            self._wait(frame, speech=speech)
            return None

        self._frames.append(frame)
        if speech:
            self._speech_frames += 1
            self._quiet = 0
        else:
            self._quiet += 1
            if self._quiet >= self._silence_frames:
                return self._finish("silence")
        if len(self._frames) >= self._max_frames:
            return self._finish("limit")
        return None

    def _wait(self, frame: bytes, *, speech: bool) -> None:
        """Hold the frame in the pre-roll, and start recording if speech persists."""
        self._preroll.append(frame)
        self._run = self._run + 1 if speech else 0
        if self._run < self._start_frames:
            return
        self._speaking = True
        self._frames = list(self._preroll)
        self._preroll.clear()
        # Only the frames that triggered the start are known to be speech; the
        # rest of the pre-roll is the room.
        self._speech_frames = self._run
        self._quiet = 0

    def stop(self) -> Utterance | None:
        """End the recording now, as releasing a push-to-talk button does."""
        if not self._speaking:
            self.reset()
            return None
        return self._finish("stopped")

    def reset(self) -> None:
        """Forget everything heard so far, keeping the counted false triggers."""
        self._preroll.clear()
        self._frames = []
        self._speaking = False
        self._run = 0
        self._quiet = 0
        self._speech_frames = 0

    def _finish(self, reason: Literal["silence", "limit", "stopped"]) -> Utterance | None:
        pcm = b"".join(self._frames)
        speech_ms = self._speech_frames * self._frame_ms
        self.reset()
        # Measured against the speech, not the recording: the recording always
        # ends with silence_ms of nothing, which would pass any length test.
        if speech_ms < self._config.min_utterance_ms:
            self.discarded += 1
            log.debug(
                "dropped %dms of noise (needs %dms of speech to count as a question)",
                speech_ms,
                self._config.min_utterance_ms,
            )
            return None
        return Utterance(
            audio=Audio(pcm, sample_rate=self._sample_rate, channels=1),
            reason=reason,
            speech_ms=speech_ms,
        )
