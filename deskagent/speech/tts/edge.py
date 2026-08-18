"""Microsoft Edge's free voices, for people with no speech provider at all.

This is the path that makes voice output work on a fresh install with no API key:
``edge-tts`` talks to the same endpoint Edge's own read-aloud feature uses, and it
costs nothing. It is not the offline path -- it needs the internet exactly as much
as any other cloud voice, which is worth saying out loud because "not OpenAI" reads
as "local" and it is not. The offline voice is
:mod:`deskagent.speech.tts.os_native`.

The one wart is the format: the service only offers MP3, and MP3 is the one thing
this project cannot decode by itself. There is no ``ffmpeg`` here and Smart App
Control will not allow one, so decoding goes through whichever pip-installable
decoder is present -- ``soundfile`` first, ``miniaudio`` second -- and says exactly
what to install when neither is. That failure is loud on purpose: a silent voice
with no reason is the least actionable bug an assistant can have.

The configured voice name is checked rather than trusted. ``speech.tts.voice``
defaults to ``alloy``, which is a name the cloud endpoint knows and this service
does not; asking for it would fail every sentence. Anything that is not shaped like
an Edge voice (``en-US-AriaNeural``) falls back to a voice that exists, and says so
once in the log.
"""

from __future__ import annotations

import io
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, Final

from deskagent.config import Settings, TtsConfig
from deskagent.speech.audio import Audio, silence
from deskagent.speech.tts.base import SpeakerUnavailable, TtsError

__all__ = ["DEFAULT_VOICE", "EdgeSynthesizer"]

log = logging.getLogger(__name__)

# A voice that exists, used when the configured one is not an Edge voice name.
DEFAULT_VOICE: Final = "en-US-AriaNeural"
# What Edge voice names look like: language, region, then a voice.
VOICE_PATTERN: Final = re.compile(r"^[a-z]{2}(-[A-Za-z]+)?-[A-Z]{2}-\w+$")
# The service takes a percentage, and refuses extremes.
MIN_RATE_PERCENT: Final = -90
MAX_RATE_PERCENT: Final = 200
# Only used to give an empty answer a shape; the service returns 24 kHz.
FALLBACK_RATE: Final = 24_000

# Text, voice and rate in; MP3 bytes out. Injectable so the pipeline can be
# tested without a network round trip to Microsoft.
Fetch = Callable[..., Awaitable[bytes]]
Decoder = Callable[[bytes], Audio]


class EdgeSynthesizer:
    """A free cloud voice, decoded by whichever MP3 decoder is installed."""

    name = "edge"

    def __init__(
        self,
        config: TtsConfig | None = None,
        *,
        fetch: Fetch | None = None,
        decoder: Decoder | None = None,
    ) -> None:
        self._config = config if config is not None else TtsConfig()
        self._fetch: Fetch = fetch if fetch is not None else _edge_fetch
        self._decode: Decoder = decoder if decoder is not None else _decode_mp3
        self._voice = _edge_voice(self._config.voice)

    @classmethod
    def from_settings(cls, settings: Settings) -> EdgeSynthesizer:
        return cls(settings.speech.tts)

    @property
    def voice(self) -> str:
        """The Edge voice actually used, which may not be the configured one."""
        return self._voice

    @property
    def rate(self) -> str:
        """``speech.tts.speed`` as the percentage the service expects."""
        return _rate_percent(self._config.speed)

    async def aclose(self) -> None:
        """Nothing is held open: each sentence is its own connection."""

    async def synthesize(self, text: str, *, voice: str | None = None) -> Audio:
        """Fetch one sentence as MP3 and decode it into samples."""
        spoken = text.strip()
        if not spoken:
            return silence(0, sample_rate=FALLBACK_RATE)

        chosen = _edge_voice(voice) if voice else self._voice
        try:
            data = await self._fetch(text=spoken, voice=chosen, rate=self.rate)
        except TtsError:
            raise  # already says what to install or what failed
        except Exception as exc:
            raise TtsError(
                f"the edge voice {chosen!r} could not be reached: {exc}",
                advice="the free voice service could not be reached; check the network",
            ) from exc

        if not data:
            raise TtsError(f"the edge voice {chosen!r} returned no audio")
        return self._decode(data)


def _edge_voice(name: str) -> str:
    """The configured voice if the service could know it, else one that exists."""
    cleaned = name.strip()
    if VOICE_PATTERN.match(cleaned):
        return cleaned
    log.info(
        "%r is not an edge voice name, using %s "
        "(set speech.tts.voice to something like id-ID-GadisNeural)",
        cleaned,
        DEFAULT_VOICE,
    )
    return DEFAULT_VOICE


def _rate_percent(speed: float) -> str:
    """``1.25`` as ``+25%``, which is how this service takes a speed."""
    percent = round((speed - 1.0) * 100)
    clamped = max(MIN_RATE_PERCENT, min(MAX_RATE_PERCENT, percent))
    return f"{clamped:+d}%"


async def _edge_fetch(*, text: str, voice: str, rate: str) -> bytes:  # pragma: no cover - network
    """Stream one sentence out of edge-tts and return the MP3 bytes."""
    edge_tts = _edge_tts()
    communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
    audio = bytearray()
    async for chunk in communicate.stream():
        # The stream also carries word-boundary events, which are useful for
        # captions and not for playing a sentence.
        if chunk.get("type") == "audio" and chunk.get("data"):
            audio.extend(chunk["data"])
    return bytes(audio)


def _edge_tts() -> Any:  # pragma: no cover - the import is the whole function
    try:
        import edge_tts
    except ImportError as exc:
        raise SpeakerUnavailable(
            "the edge voice needs edge-tts: install deskagent[voice], "
            "or set speech.tts.backend to os for the system voice"
        ) from exc
    return edge_tts


def _decode_mp3(data: bytes) -> Audio:
    """MP3 to samples, through whichever decoder is installed.

    Both candidates are pip wheels with no system package behind them, which is
    the requirement: this machine cannot install a binary that is not a wheel.
    """
    problems: list[str] = []
    for name, decode in (("soundfile", _soundfile_decode), ("miniaudio", _miniaudio_decode)):
        try:
            return decode(data)
        except ImportError:
            problems.append(f"{name} is not installed")
        except Exception as exc:
            # Installed but unable: an old libsndfile without MP3 support, or a
            # truncated download. Worth trying the next one before giving up.
            problems.append(f"{name} could not decode it ({exc})")
    raise SpeakerUnavailable(
        "the edge voice returns MP3 and nothing installed here can decode it "
        f"({'; '.join(problems)}); install deskagent[voice], "
        "or set speech.tts.backend to os for the system voice"
    )


def _soundfile_decode(data: bytes) -> Audio:  # pragma: no cover - needs soundfile
    import soundfile

    frames, rate = soundfile.read(io.BytesIO(data), dtype="int16", always_2d=True)
    return Audio(
        frames.astype("<i2").tobytes(),
        sample_rate=int(rate),
        channels=int(frames.shape[1]),
    )


def _miniaudio_decode(data: bytes) -> Audio:  # pragma: no cover - needs miniaudio
    import miniaudio

    decoded = miniaudio.decode(data, output_format=miniaudio.SampleFormat.SIGNED16)
    # array('h') is native-endian, and every platform deskagent runs on is
    # little-endian, which is what Audio reads.
    return Audio(
        bytes(decoded.samples),
        sample_rate=int(decoded.sample_rate),
        channels=int(decoded.nchannels),
    )
