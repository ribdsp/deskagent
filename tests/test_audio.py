"""The two audio formats, and the conversions a voice turn actually performs.

Nothing here tests numpy. What is tested is the arithmetic that goes wrong
quietly: a byte count that no longer divides into samples, a downmix that
overflows int16 and wraps a loud sentence into a quiet one, a frame size that
disagrees with what ``webrtcvad`` will accept. Each of those failures reaches the
user as "the microphone does nothing", with no error to go on -- so they are
pinned here, where a break is a red test instead of a silent one.
"""

from __future__ import annotations

import io
import struct
import wave

import numpy as np
import pytest

from deskagent.speech.audio import (
    FRAME_MS,
    SAMPLE_WIDTH,
    Audio,
    AudioError,
    frame_bytes,
    silence,
)

RATE = 16_000
FRAME = frame_bytes(RATE)  # 640 bytes: 20ms of 16-bit mono at 16kHz


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def tone(amplitude: int, *, samples: int = 320, channels: int = 1, rate: int = RATE) -> Audio:
    """A constant-amplitude block, so rms and peak are exactly amplitude/32768."""
    block = np.full((samples, channels), amplitude, dtype="<i2")
    return Audio(block.tobytes(), sample_rate=rate, channels=channels)


def wav_of(pcm: bytes, *, width: int, rate: int = RATE, channels: int = 1) -> bytes:
    """A WAV file at a sample width deskagent does not use internally."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def raw_wav(
    payload: bytes,
    *,
    bits: int,
    format_tag: int = 1,
    channels: int = 1,
    rate: int = RATE,
) -> bytes:
    """A WAV file built by hand, for headers ``wave`` refuses to write.

    ``wave.setsampwidth`` caps at 4 bytes and only writes PCM, but a provider is
    under no such obligation -- so the odd headers are assembled here.
    """
    block = channels * ((bits + 7) // 8)
    fmt = struct.pack("<HHIIHH", format_tag, channels, rate, rate * block, block, bits)
    body = (
        b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body


# ---------------------------------------------------------------------------
# What Audio refuses to be
# ---------------------------------------------------------------------------
class TestAudioSaysNoEarly:
    def test_an_odd_byte_count_is_not_mono_16_bit(self):
        # A short read from a device, or a truncated download. Caught here rather
        # than as a numpy reshape error three modules later.
        with pytest.raises(AudioError, match="mid-sample"):
            Audio(b"\x00\x01\x02", sample_rate=RATE)

    def test_a_stereo_block_must_divide_by_four(self):
        with pytest.raises(AudioError, match="mid-sample"):
            Audio(b"\x00\x01\x02\x03\x04\x05", sample_rate=RATE, channels=2)

    def test_a_zero_sample_rate_would_divide_by_zero_later(self):
        with pytest.raises(AudioError, match="positive"):
            Audio(b"", sample_rate=0)

    def test_more_than_two_channels_is_not_supported(self):
        with pytest.raises(AudioError, match="mono or stereo"):
            Audio(bytes(24), sample_rate=RATE, channels=4)

    def test_empty_is_allowed_because_a_recording_can_be_empty(self):
        quiet = Audio(b"", sample_rate=RATE)

        assert quiet.is_empty
        assert quiet.duration_ms == 0
        assert quiet.rms() == 0.0
        assert quiet.peak() == 0.0


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------
class TestMeasuring:
    def test_duration_counts_samples_per_channel_not_bytes(self):
        # Getting this wrong makes stereo audio report half its length, which the
        # utterance limits would then act on.
        stereo = tone(1000, samples=RATE, channels=2)

        assert stereo.sample_count == RATE
        assert stereo.duration_s == 1.0
        assert stereo.duration_ms == 1000

    def test_rms_is_the_fraction_of_full_scale(self):
        assert tone(8192).rms() == pytest.approx(0.25, abs=1e-4)

    def test_a_loud_block_does_not_wrap_to_a_quiet_one(self):
        # int16 squared overflows int16. If the maths stayed in int16 this would
        # come back near zero and the level ring would sit still during shouting.
        assert tone(32767).rms() == pytest.approx(1.0, abs=1e-3)

    def test_peak_reports_clipping(self):
        assert tone(32767).peak() == pytest.approx(1.0, abs=1e-3)

    def test_peak_uses_magnitude_so_negative_swings_count(self):
        assert tone(-32768).peak() == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# Reshaping
# ---------------------------------------------------------------------------
class TestReshaping:
    def test_mono_audio_is_handed_back_unchanged(self):
        mono = tone(1000)

        assert mono.to_mono() is mono

    def test_stereo_is_averaged_rather_than_summed(self):
        left = np.full((4, 1), 10_000, dtype="<i2")
        right = np.full((4, 1), 20_000, dtype="<i2")
        stereo = Audio(
            np.hstack([left, right]).tobytes(),
            sample_rate=RATE,
            channels=2,
        )

        mixed = stereo.to_mono()

        # Summing would give 30000 in one channel and clip; averaging is the point.
        assert mixed.channels == 1
        assert np.all(mixed.samples == 15_000)

    def test_resampling_to_the_same_rate_costs_nothing(self):
        original = tone(1000)

        assert original.resampled(RATE) is original

    def test_halving_the_rate_halves_the_samples_and_keeps_the_duration(self):
        # This is the path for a device that will only open at 48kHz when the
        # transcriber wants 16kHz.
        original = tone(1000, samples=RATE)

        smaller = original.resampled(8000)

        assert smaller.sample_rate == 8000
        assert smaller.sample_count == pytest.approx(RATE // 2, abs=1)
        assert smaller.duration_ms == pytest.approx(1000, abs=1)

    def test_resampling_keeps_the_level_roughly_intact(self):
        original = tone(8192, samples=RATE)

        assert original.resampled(48_000).rms() == pytest.approx(0.25, abs=1e-3)

    def test_stereo_survives_resampling_as_stereo(self):
        original = tone(4000, samples=1000, channels=2)

        smaller = original.resampled(8000)

        assert smaller.channels == 2
        assert np.all(smaller.samples[:, 0] == smaller.samples[:, 1])

    def test_an_empty_block_can_still_change_rate(self):
        empty = Audio(b"", sample_rate=RATE).resampled(8000)

        assert empty.is_empty
        assert empty.sample_rate == 8000

    def test_a_nonsense_target_rate_is_refused(self):
        with pytest.raises(AudioError, match="positive"):
            tone(1000).resampled(0)


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------
class TestFraming:
    def test_a_frame_is_what_webrtcvad_expects(self):
        # 10, 20 and 30ms are the only sizes it accepts; if this constant drifts
        # the detector rejects every frame and voice silently never triggers.
        assert FRAME == 640
        assert frame_bytes(RATE, frame_ms=10) == 320
        assert frame_bytes(RATE, frame_ms=30) == 960
        assert frame_bytes(48_000) == 48_000 * FRAME_MS // 1000 * SAMPLE_WIDTH

    def test_a_second_of_audio_is_fifty_frames(self):
        frames = silence(1000, sample_rate=RATE).frames()

        assert len(frames) == 50
        assert {len(frame) for frame in frames} == {FRAME}

    def test_a_partial_frame_at_the_end_is_dropped(self):
        # Padding it would hand webrtcvad a short frame, which it raises on. 19ms
        # of trailing audio changes no decision.
        odd = silence(45, sample_rate=RATE)

        assert len(odd.frames()) == 2

    def test_a_frame_that_holds_no_samples_is_a_configuration_error(self):
        with pytest.raises(AudioError, match="holds no samples"):
            Audio(bytes(64), sample_rate=100).frames(frame_ms=1)


# ---------------------------------------------------------------------------
# Slicing and joining
# ---------------------------------------------------------------------------
class TestSlicingAndJoining:
    def test_head_takes_from_the_start(self):
        assert silence(1000, sample_rate=RATE).head(200).duration_ms == 200

    def test_tail_takes_from_the_end(self):
        assert silence(1000, sample_rate=RATE).tail(300).duration_ms == 300

    def test_asking_for_more_than_there_is_gives_what_there_is(self):
        short = silence(100, sample_rate=RATE)

        assert short.head(5000).duration_ms == 100
        assert short.tail(5000).duration_ms == 100

    def test_joining_adds_the_durations(self):
        first = silence(100, sample_rate=RATE)

        assert first.joined(first).duration_ms == 200

    def test_audio_recorded_differently_cannot_be_joined(self):
        # Two devices, or one device reopened at another rate. Concatenating the
        # bytes would produce audio that plays at the wrong speed halfway through.
        with pytest.raises(AudioError, match="recorded differently"):
            silence(20, sample_rate=RATE).joined(silence(20, sample_rate=48_000))

    def test_a_channel_mismatch_is_refused_too(self):
        with pytest.raises(AudioError, match="recorded differently"):
            silence(20, sample_rate=RATE).joined(silence(20, sample_rate=RATE, channels=2))


# ---------------------------------------------------------------------------
# WAV
# ---------------------------------------------------------------------------
class TestWav:
    def test_a_round_trip_changes_nothing(self):
        original = tone(1234, samples=800)

        restored = Audio.from_wav(original.to_wav())

        assert restored.pcm == original.pcm
        assert restored.sample_rate == original.sample_rate
        assert restored.channels == original.channels

    def test_stereo_survives_a_round_trip(self):
        original = tone(2000, samples=400, channels=2)

        restored = Audio.from_wav(original.to_wav())

        assert restored.channels == 2
        assert restored.duration_ms == original.duration_ms

    def test_the_bytes_really_are_a_wav_file(self):
        data = silence(20, sample_rate=RATE).to_wav()

        assert data[:4] == b"RIFF"
        assert data[8:12] == b"WAVE"

    def test_an_mp3_pretending_to_be_wav_says_so(self):
        # A provider that ignores response_format and answers with MP3 is a
        # configuration problem the user can act on, so it is named.
        with pytest.raises(AudioError, match="not a WAV file"):
            Audio.from_wav(b"ID3\x04\x00\x00\x00\x00\x00\x00nonsense")

    def test_a_truncated_download_says_so_as_well(self):
        with pytest.raises(AudioError, match="not a WAV file"):
            Audio.from_wav(b"RIFF")

    def test_eight_bit_voices_are_centred_and_widened(self):
        # Old SAPI voices return this. WAV stores 8-bit unsigned, so 128 is silence
        # and reading it as signed would make every syllable a loud buzz.
        data = wav_of(bytes([128, 255, 0, 129]), width=1)

        restored = Audio.from_wav(data)

        assert list(restored.samples) == [0, 32_512, -32_768, 256]

    def test_twenty_four_bit_voices_keep_their_top_two_bytes(self):
        # 0x123456 little-endian; the low byte is below the noise floor of speech.
        data = wav_of(bytes([0x56, 0x34, 0x12]) + bytes([0x00, 0x00, 0x80]), width=3)

        restored = Audio.from_wav(data)

        assert list(restored.samples) == [0x1234, -32_768]

    def test_thirty_two_bit_voices_are_narrowed_with_their_sign(self):
        block = np.array([0x12345678, -0x12345678], dtype="<i4")

        restored = Audio.from_wav(wav_of(block.tobytes(), width=4))

        assert list(restored.samples) == [0x1234, -0x1235]

    def test_a_width_nobody_uses_is_refused_by_name(self):
        with pytest.raises(AudioError, match="40-bit"):
            Audio.from_wav(raw_wav(bytes(10), bits=40))

    def test_a_float_wav_is_refused_before_it_becomes_noise(self):
        # Some engines answer with IEEE float rather than PCM. Reading those bytes
        # as int16 produces something that plays, which is the dangerous outcome:
        # loud static instead of an error.
        with pytest.raises(AudioError, match="not a WAV file"):
            Audio.from_wav(raw_wav(bytes(8), bits=32, format_tag=3))


# ---------------------------------------------------------------------------
# silence()
# ---------------------------------------------------------------------------
class TestSilence:
    def test_it_is_the_length_asked_for(self):
        assert silence(700, sample_rate=RATE).duration_ms == 700

    def test_it_is_actually_quiet(self):
        assert silence(100, sample_rate=RATE).rms() == 0.0

    def test_it_frames_evenly(self):
        assert len(silence(100, sample_rate=RATE).frames()) == 5

    def test_stereo_silence_is_twice_the_bytes(self):
        assert len(silence(100, sample_rate=RATE, channels=2).pcm) == 2 * len(
            silence(100, sample_rate=RATE).pcm
        )
