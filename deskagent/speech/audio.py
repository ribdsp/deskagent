"""Raw microphone audio, and the only two formats anything here speaks.

Everything in ``deskagent.speech`` passes audio around as one immutable
:class:`Audio`: signed 16-bit little-endian PCM plus the rate it was sampled at.
That is what a microphone hands over, what ``webrtcvad`` inspects, and what a WAV
file contains, so choosing it means no conversion happens on the path a person is
waiting on.

The other format is WAV, and it is produced with the standard library's ``wave``
module on purpose. This machine has no ``ffmpeg`` and cannot get one -- Smart App
Control blocks unsigned binaries -- so any design that needed a transcoder would
be dead on the developer's own laptop. Both directions matter: speech-to-text
providers accept an uploaded WAV, and text-to-speech providers can return one.

The sample maths is numpy rather than ``audioop``, which reads as the obvious
choice for exactly one release of Python and then stops existing: ``audioop`` was
removed in 3.13. numpy is already a hard dependency for the vision path, so this
costs nothing and keeps voice working on interpreters newer than the one this was
written on.

Frames are 20 ms because that is what ``webrtcvad`` accepts (10, 20 or 30 ms and
nothing else). Keeping the frame size in one constant here means the mic, the
detector and the utterance tracker cannot disagree about it, which would show up
as a voice detector that silently never fires.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from typing import Final

import numpy as np

__all__ = ["FRAME_MS", "SAMPLE_WIDTH", "Audio", "AudioError", "frame_bytes", "silence"]

# webrtcvad accepts 10, 20 or 30 ms frames; 20 ms is the middle and gives the
# utterance tracker 50 decisions a second, which is finer than a person can hear.
FRAME_MS: Final = 20
# Signed 16-bit is what every device, VAD and WAV file here uses.
SAMPLE_WIDTH: Final = 2
# int16 range, for converting to and from the 0.0 - 1.0 the UI wants.
FULL_SCALE: Final = 32768.0


class AudioError(RuntimeError):
    """Audio arrived in a shape deskagent cannot use, with the reason said plainly."""


def frame_bytes(sample_rate: int, *, frame_ms: int = FRAME_MS, channels: int = 1) -> int:
    """How many bytes one frame of 16-bit audio takes at this rate."""
    return sample_rate * frame_ms // 1000 * SAMPLE_WIDTH * channels


@dataclass(frozen=True, slots=True)
class Audio:
    """A block of PCM samples that knows how to describe itself.

    Frozen because the same recording is handed to the VAD, the transcriber and
    possibly the disk. A method that trimmed it in place would leave the other
    two holding audio they had already measured.
    """

    pcm: bytes
    sample_rate: int
    channels: int = 1

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise AudioError(f"sample rate must be positive, not {self.sample_rate}")
        if self.channels not in (1, 2):
            raise AudioError(f"only mono or stereo is supported, not {self.channels} channels")
        if len(self.pcm) % (SAMPLE_WIDTH * self.channels):
            raise AudioError("audio ends mid-sample: the byte count does not divide evenly")

    # -- measuring ----------------------------------------------------------
    @property
    def samples(self) -> np.ndarray:
        """The PCM as int16, shaped (frames, channels) for stereo."""
        flat = np.frombuffer(self.pcm, dtype="<i2")
        return flat if self.channels == 1 else flat.reshape(-1, self.channels)

    @property
    def sample_count(self) -> int:
        """Samples per channel, which is what duration is counted in."""
        return len(self.pcm) // (SAMPLE_WIDTH * self.channels)

    @property
    def duration_s(self) -> float:
        return self.sample_count / self.sample_rate

    @property
    def duration_ms(self) -> int:
        return round(self.duration_s * 1000)

    @property
    def is_empty(self) -> bool:
        return not self.pcm

    def rms(self) -> float:
        """Loudness as 0.0 - 1.0, for the level ring on the orb.

        Also what the energy detector thresholds on when ``webrtcvad`` is not
        installed, so it lives here rather than in either caller.
        """
        if not self.pcm:
            return 0.0
        # float32 first: squaring int16 overflows, and quietly at that.
        values = self.samples.astype(np.float32)
        return float(np.sqrt(np.mean(values * values)) / FULL_SCALE)

    def peak(self) -> float:
        """The loudest sample as 0.0 - 1.0; 1.0 means the input is clipping."""
        if not self.pcm:
            return 0.0
        return float(np.max(np.abs(self.samples.astype(np.int32))) / FULL_SCALE)

    # -- reshaping ----------------------------------------------------------
    def to_mono(self) -> Audio:
        """Downmix to one channel, because the VAD and Whisper both want mono."""
        if self.channels == 1:
            return self
        mixed = self.samples.astype(np.int32).mean(axis=1)
        return Audio(
            np.round(mixed).astype("<i2").tobytes(), sample_rate=self.sample_rate, channels=1
        )

    def resampled(self, sample_rate: int) -> Audio:
        """Resample, for devices that refuse the rate deskagent asked for.

        Linear interpolation, with no anti-aliasing filter. That is acceptable
        here and nowhere else: this is speech on its way to a transcriber, not
        audio anybody listens to.
        """
        if sample_rate == self.sample_rate:
            return self
        if sample_rate <= 0:
            raise AudioError(f"sample rate must be positive, not {sample_rate}")
        if self.is_empty:
            return Audio(b"", sample_rate=sample_rate, channels=self.channels)

        source = self.samples.astype(np.float32)
        count = max(1, round(self.sample_count * sample_rate / self.sample_rate))
        at = np.linspace(0, self.sample_count - 1, count, dtype=np.float32)
        if self.channels == 1:
            resampled = np.interp(at, np.arange(self.sample_count), source)
        else:
            columns = [
                np.interp(at, np.arange(self.sample_count), source[:, channel])
                for channel in range(self.channels)
            ]
            resampled = np.stack(columns, axis=1)
        clipped = np.clip(np.round(resampled), -FULL_SCALE, FULL_SCALE - 1)
        return Audio(
            clipped.astype("<i2").tobytes(), sample_rate=sample_rate, channels=self.channels
        )

    def frames(self, *, frame_ms: int = FRAME_MS) -> tuple[bytes, ...]:
        """Split into fixed-size frames, dropping any partial frame at the end.

        The remainder is dropped rather than padded because a short frame is what
        ``webrtcvad`` raises on, and 19 ms of trailing audio changes no decision.
        """
        size = frame_bytes(self.sample_rate, frame_ms=frame_ms, channels=self.channels)
        if size <= 0:
            raise AudioError(f"a {frame_ms}ms frame holds no samples at {self.sample_rate}Hz")
        whole = len(self.pcm) // size
        return tuple(self.pcm[i * size : (i + 1) * size] for i in range(whole))

    def head(self, milliseconds: int) -> Audio:
        return self._slice(0, milliseconds)

    def tail(self, milliseconds: int) -> Audio:
        return self._slice(max(0, self.duration_ms - milliseconds), self.duration_ms)

    def _slice(self, start_ms: int, end_ms: int) -> Audio:
        per_ms = self.sample_rate * SAMPLE_WIDTH * self.channels // 1000
        start = max(0, start_ms) * per_ms
        end = min(len(self.pcm), max(0, end_ms) * per_ms)
        return Audio(self.pcm[start:end], sample_rate=self.sample_rate, channels=self.channels)

    def joined(self, other: Audio) -> Audio:
        """Concatenate two blocks recorded from the same device."""
        if (other.sample_rate, other.channels) != (self.sample_rate, self.channels):
            raise AudioError(
                "cannot join audio recorded differently: "
                f"{self.sample_rate}Hz/{self.channels}ch and "
                f"{other.sample_rate}Hz/{other.channels}ch"
            )
        return Audio(self.pcm + other.pcm, sample_rate=self.sample_rate, channels=self.channels)

    # -- WAV ----------------------------------------------------------------
    def to_wav(self) -> bytes:
        """A complete WAV file, for uploading or for playback."""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            handle.setnchannels(self.channels)
            handle.setsampwidth(SAMPLE_WIDTH)
            handle.setframerate(self.sample_rate)
            handle.writeframes(self.pcm)
        return buffer.getvalue()

    @classmethod
    def from_wav(cls, data: bytes) -> Audio:
        """Read a WAV file, as a text-to-speech provider returns one.

        A provider that answers with MP3 despite being asked for WAV is a
        configuration problem the user can act on, so it is named here rather
        than left to fail further down as noise.
        """
        try:
            with wave.open(io.BytesIO(data), "rb") as handle:
                channels = handle.getnchannels()
                width = handle.getsampwidth()
                rate = handle.getframerate()
                pcm = handle.readframes(handle.getnframes())
        except (wave.Error, EOFError) as exc:
            raise AudioError(f"not a WAV file deskagent can read: {exc}") from exc

        return cls(_to_int16(pcm, width), sample_rate=rate, channels=channels)


def silence(milliseconds: int, *, sample_rate: int, channels: int = 1) -> Audio:
    """A block of quiet, used to pad and to test."""
    size = sample_rate * milliseconds // 1000 * SAMPLE_WIDTH * channels
    return Audio(bytes(size), sample_rate=sample_rate, channels=channels)


def _to_int16(pcm: bytes, width: int) -> bytes:
    """Widen or narrow WAV samples to the int16 everything here assumes.

    Providers and OS voices really do return all four of these: 8-bit from old
    SAPI voices, 24-bit from studio-quality cloud voices, 32-bit from a few
    local engines.
    """
    if width == 2:
        return pcm
    if width == 1:  # WAV stores 8-bit unsigned, centred on 128
        values = np.frombuffer(pcm, dtype=np.uint8).astype(np.int16)
        return ((values - 128) << 8).astype("<i2").tobytes()
    if width == 3:  # keep the top two bytes of each little-endian triple
        raw = np.frombuffer(pcm[: len(pcm) // 3 * 3], dtype=np.uint8).reshape(-1, 3)
        return np.ascontiguousarray(raw[:, 1:]).tobytes()
    if width == 4:
        values = np.frombuffer(pcm, dtype="<i4")
        return (values >> 16).astype("<i2").tobytes()
    raise AudioError(f"{width * 8}-bit audio is not something deskagent can read")
