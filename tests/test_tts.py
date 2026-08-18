"""Turning a sentence into sound, through whichever service was configured.

No network and no decoder: the cloud backend drives a fake transport and the free
one a fake fetch, so both run in CI with no key, no ``edge-tts`` and no MP3 decoder
installed.

The cases are the ones that cost an evening rather than the ones the API reference
lists. A provider answered ``200`` with a JSON error body and the audio player
reported "not a WAV file". A gateway ignored ``response_format`` and sent MP3, which
this project cannot decode at all and must therefore say so about. ``voice`` still
said ``alloy`` -- the cloud default -- while the backend was Microsoft's, which
knows no such voice. And ``speed: 1.0`` was sent to a gateway that rejects fields it
does not implement. Each of those is a test here.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

import httpx
import numpy as np
import pytest

from deskagent.config import ProviderConfig, Settings, TtsConfig
from deskagent.llm.base import LLMError
from deskagent.speech.audio import Audio
from deskagent.speech.tts import (
    CloudSynthesizer,
    EdgeSynthesizer,
    NullSpeaker,
    OsSpeaker,
    PipelineSpeaker,
    speaker_for,
)
from deskagent.speech.tts.base import SpeakerUnavailable, TtsError
from deskagent.speech.tts.cloud_openai import speech_url
from deskagent.speech.tts.edge import DEFAULT_VOICE, _decode_mp3

RATE = 24_000


def tone(*, ms: int = 200, rate: int = RATE) -> Audio:
    """A sentence's worth of sound, in the shape a cloud voice returns it."""
    count = rate * ms // 1000
    at = np.arange(count, dtype=np.float32)
    return Audio(
        (np.sin(at * 2 * np.pi * 330 / rate) * 6000).astype("<i2").tobytes(),
        sample_rate=rate,
    )


def spoken(audio: Audio | None = None) -> httpx.Response:
    """A 200 in the shape ``response_format=wav`` is documented to return."""
    return httpx.Response(
        200,
        content=(audio if audio is not None else tone()).to_wav(),
        headers={"content-type": "audio/wav"},
    )


class Voice:
    """Answers from a script, remembers the requests, and never really sleeps."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses) or [spoken()]
        self.requests: list[httpx.Request] = []
        self.slept: list[float] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.responses[min(len(self.requests), len(self.responses)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def sleep(self, delay: float) -> None:
        self.slept.append(delay)

    @property
    def body(self) -> dict[str, Any]:
        """The JSON the provider was sent, read the way a provider reads it."""
        decoded: dict[str, Any] = json.loads(self.requests[-1].content)
        return decoded


@asynccontextmanager
async def cloud(
    voice: Voice,
    *,
    base_url: str = "https://api.example.com",
    api_key: str | None = "sk-test",
    model: str = "tts-1",
    config: TtsConfig | None = None,
    **provider_kwargs: Any,
) -> Any:
    provider = ProviderConfig(base_url=base_url, **provider_kwargs)
    transport = httpx.MockTransport(voice.handle)
    async with httpx.AsyncClient(transport=transport) as client:
        synthesizer = CloudSynthesizer(
            provider,
            model=model,
            config=config,
            api_key=api_key,
            client=client,
            sleep=voice.sleep,
        )
        try:
            yield synthesizer
        finally:
            await synthesizer.aclose()


# ---------------------------------------------------------------------------
# The cloud voice
# ---------------------------------------------------------------------------
class TestCloudSynthesizer:
    async def test_returns_the_audio_the_endpoint_sent(self) -> None:
        voice = Voice(spoken(tone(ms=120)))

        async with cloud(voice) as synthesizer:
            audio = await synthesizer.synthesize("tekan tombol cue")

        assert audio.sample_rate == RATE
        assert audio.duration_ms == pytest.approx(120, abs=1)

    async def test_asks_for_wav_because_nothing_here_decodes_mp3(self) -> None:
        voice = Voice()

        async with cloud(voice, model="deskagent/speak") as synthesizer:
            await synthesizer.synthesize("  tekan tombol cue  ")

        assert voice.body == {
            "model": "deskagent/speak",
            "input": "tekan tombol cue",
            "voice": "alloy",
            "response_format": "wav",
        }
        assert voice.requests[-1].url.path.endswith("/v1/audio/speech")

    async def test_the_default_speed_is_not_sent_at_all(self) -> None:
        # Some gateways reject fields they do not implement, and 1.0 does nothing.
        voice = Voice()

        async with cloud(voice, config=TtsConfig(speed=1.0)) as synthesizer:
            await synthesizer.synthesize("satu")

        assert "speed" not in voice.body

    async def test_a_configured_speed_is_sent(self) -> None:
        voice = Voice()

        async with cloud(voice, config=TtsConfig(speed=1.25)) as synthesizer:
            await synthesizer.synthesize("satu")

        assert voice.body["speed"] == 1.25

    async def test_a_call_can_name_a_different_voice(self) -> None:
        voice = Voice()

        async with cloud(voice, config=TtsConfig(voice="nova")) as synthesizer:
            assert synthesizer.voice == "nova"
            await synthesizer.synthesize("satu", voice="shimmer")

        assert voice.body["voice"] == "shimmer"

    async def test_json_in_a_200_is_read_as_the_error_it_is(self) -> None:
        # How several gateways report an unknown voice name: right status, wrong
        # body. Reported as "not a WAV file" it is unactionable.
        voice = Voice(httpx.Response(200, json={"error": "voice `alloy` is unknown"}))

        async with cloud(voice) as synthesizer:
            with pytest.raises(TtsError, match="JSON, not audio") as failure:
                await synthesizer.synthesize("satu")

        assert "alloy" in str(failure.value)

    async def test_mp3_despite_asking_for_wav_says_so(self) -> None:
        voice = Voice(
            httpx.Response(200, content=b"ID3\x04\x00junk", headers={"content-type": "audio/mpeg"})
        )

        async with cloud(voice) as synthesizer:
            with pytest.raises(TtsError, match="audio/mpeg") as failure:
                await synthesizer.synthesize("satu")

        assert "no decoder" in str(failure.value)
        assert "on screen" not in str(failure.value)  # that belongs in the advice
        assert failure.value.advice

    async def test_a_200_with_no_body_is_not_silence(self) -> None:
        voice = Voice(httpx.Response(200, content=b"", headers={"content-type": "audio/wav"}))

        async with cloud(voice) as synthesizer:
            with pytest.raises(TtsError, match="no audio at all"):
                await synthesizer.synthesize("satu")

    async def test_nothing_to_say_costs_no_request(self) -> None:
        voice = Voice()

        async with cloud(voice) as synthesizer:
            audio = await synthesizer.synthesize("   ")

        assert audio.is_empty
        assert voice.requests == []

    async def test_a_missing_key_is_reported_before_the_request(self) -> None:
        voice = Voice()

        async with cloud(voice, api_key="") as synthesizer:
            with pytest.raises(LLMError):
                await synthesizer.synthesize("satu")

        assert voice.requests == []

    async def test_a_rate_limit_is_retried_like_any_other_endpoint(self) -> None:
        # The whole point of going through provider.py: a 429 on the voice
        # endpoint waits exactly as long as a 429 on the chat endpoint.
        voice = Voice(
            httpx.Response(429, json={"error": "slow down"}, headers={"retry-after": "2"}),
            spoken(),
        )

        async with cloud(voice) as synthesizer:
            audio = await synthesizer.synthesize("satu")

        assert not audio.is_empty
        assert voice.slept == [2.0]

    def test_the_endpoint_is_the_same_with_or_without_v1(self) -> None:
        assert speech_url("https://api.example.com") == "https://api.example.com/v1/audio/speech"
        assert (
            speech_url("https://api.example.com/v1/") == "https://api.example.com/v1/audio/speech"
        )


# ---------------------------------------------------------------------------
# The free voice
# ---------------------------------------------------------------------------
class TestEdgeSynthesizer:
    def test_a_cloud_voice_name_falls_back_to_one_that_exists(self) -> None:
        # speech.tts.voice defaults to alloy, which this service has never heard
        # of. Asking for it would fail every single sentence.
        assert EdgeSynthesizer(TtsConfig(voice="alloy")).voice == DEFAULT_VOICE

    def test_an_edge_voice_name_is_kept(self) -> None:
        assert EdgeSynthesizer(TtsConfig(voice="id-ID-GadisNeural")).voice == "id-ID-GadisNeural"
        assert EdgeSynthesizer(TtsConfig(voice=" en-GB-RyanNeural ")).voice == "en-GB-RyanNeural"

    def test_speed_becomes_the_percentage_the_service_takes(self) -> None:
        assert EdgeSynthesizer(TtsConfig(speed=1.0)).rate == "+0%"
        assert EdgeSynthesizer(TtsConfig(speed=1.25)).rate == "+25%"
        assert EdgeSynthesizer(TtsConfig(speed=0.5)).rate == "-50%"
        # The service refuses extremes, so the config's own maximum is clamped.
        assert EdgeSynthesizer(TtsConfig(speed=4.0)).rate == "+200%"

    async def test_sends_the_text_voice_and_rate_and_decodes_the_answer(self) -> None:
        asked: dict[str, str] = {}
        made = tone(ms=80)

        async def fetch(*, text: str, voice: str, rate: str) -> bytes:
            asked.update(text=text, voice=voice, rate=rate)
            return b"fake-mp3"

        synthesizer = EdgeSynthesizer(
            TtsConfig(voice="id-ID-GadisNeural", speed=1.1),
            fetch=fetch,
            decoder=lambda data: made if data == b"fake-mp3" else tone(),
        )

        assert await synthesizer.synthesize("  tekan tombol cue  ") is made
        assert asked == {"text": "tekan tombol cue", "voice": "id-ID-GadisNeural", "rate": "+10%"}

    async def test_a_service_that_cannot_be_reached_says_which_voice(self) -> None:
        async def fetch(**_: Any) -> bytes:
            raise RuntimeError("getaddrinfo failed")

        synthesizer = EdgeSynthesizer(TtsConfig(voice="id-ID-GadisNeural"), fetch=fetch)

        with pytest.raises(TtsError, match="id-ID-GadisNeural") as failure:
            await synthesizer.synthesize("satu")

        assert "getaddrinfo" in str(failure.value)
        assert "network" in failure.value.advice

    async def test_a_missing_decoder_is_reported_as_it_is_rather_than_wrapped(self) -> None:
        async def fetch(**_: Any) -> bytes:
            return b"fake-mp3"

        def decoder(_: bytes) -> Audio:
            raise SpeakerUnavailable("install deskagent[voice]")

        synthesizer = EdgeSynthesizer(fetch=fetch, decoder=decoder)

        with pytest.raises(SpeakerUnavailable, match=r"deskagent\[voice\]"):
            await synthesizer.synthesize("satu")

    async def test_no_audio_back_is_not_silence(self) -> None:
        async def fetch(**_: Any) -> bytes:
            return b""

        with pytest.raises(TtsError, match="no audio"):
            await EdgeSynthesizer(fetch=fetch).synthesize("satu")

    async def test_nothing_to_say_costs_no_request(self) -> None:
        called = False

        async def fetch(**_: Any) -> bytes:
            nonlocal called
            called = True
            return b"fake-mp3"

        audio = await EdgeSynthesizer(fetch=fetch).synthesize("  \n ")

        assert audio.is_empty
        assert called is False

    def test_no_mp3_decoder_names_both_candidates_and_what_to_install(self) -> None:
        # The failure a fresh install hits: edge-tts only ever returns MP3, and
        # this machine cannot have ffmpeg. Silence with no reason is the least
        # actionable bug an assistant can have.
        with pytest.raises(SpeakerUnavailable) as failure:
            _decode_mp3(b"not really an mp3")

        message = str(failure.value)
        assert "soundfile" in message
        assert "miniaudio" in message
        assert "deskagent[voice]" in message
        assert "backend to os" in message


# ---------------------------------------------------------------------------
# Which voice a profile ends up with
# ---------------------------------------------------------------------------
class TestSpeakerFor:
    def test_none_is_a_speaker_that_records_instead_of_speaking(self) -> None:
        speaker = speaker_for(Settings.model_validate({"speech": {"tts": {"backend": "none"}}}))

        assert isinstance(speaker, NullSpeaker)

    async def test_the_null_speaker_keeps_what_it_was_asked_to_say(self) -> None:
        speaker = NullSpeaker()

        assert await speaker.say("tekan tombol cue") is True
        speaker.stop()
        await speaker.aclose()

        assert speaker.said == ("tekan tombol cue",)
        assert speaker.is_speaking is False

    def test_os_bypasses_the_pipeline_and_the_device(self) -> None:
        speaker = speaker_for(Settings.model_validate({"speech": {"tts": {"backend": "os"}}}))

        assert isinstance(speaker, OsSpeaker)

    def test_edge_is_pipelined_over_the_free_service(self) -> None:
        speaker = speaker_for(Settings.model_validate({"speech": {"tts": {"backend": "edge"}}}))

        assert isinstance(speaker, PipelineSpeaker)
        assert speaker.name == "edge"

    def test_cloud_is_the_default_and_is_pipelined(self) -> None:
        speaker = speaker_for(Settings())

        assert isinstance(speaker, PipelineSpeaker)
        assert speaker.name == "cloud"

    def test_local_only_is_refused_by_the_config_not_here(self) -> None:
        # One place enforces it. Two would eventually disagree, and the version
        # that lost would be the one that quietly sent an answer to a server.
        with pytest.raises(ValueError, match="local_only"):
            Settings.model_validate(
                {"privacy": {"local_only": True}, "speech": {"tts": {"backend": "cloud"}}}
            )
