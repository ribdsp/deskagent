"""Speech through an OpenAI-compatible endpoint: ``/v1/audio/speech``.

WAV is asked for explicitly, and that is the whole reason this module is short.
The default for this endpoint is MP3, which cannot be decoded here without a
transcoder -- this machine has no ``ffmpeg`` and Smart App Control will not let it
have one -- whereas WAV is read by the standard library's ``wave`` module and
handed straight to the device. Every provider in this family supports
``response_format: wav``; asking for it turns a decoding problem into no problem.

URLs, headers, retries and failure classification are :mod:`deskagent.provider`'s,
so a 429 on the voice endpoint waits exactly as long as a 429 on the chat endpoint.

Two smaller decisions. ``speed`` is only sent when it is not 1.0: it is an
optional field, some gateways reject fields they do not implement, and the default
does nothing. And a 200 carrying JSON instead of audio -- which is how several
gateways report a bad voice name -- is read as the error it is, rather than
reported as "not a WAV file".
"""

from __future__ import annotations

import asyncio
import logging
from typing import Final

import httpx

from deskagent.config import ProviderConfig, Settings, TtsConfig
from deskagent.provider import (
    Sleeper,
    decode_json,
    endpoint_url,
    excerpt,
    request_headers,
    require_key,
    send,
)
from deskagent.speech.audio import Audio, AudioError, silence
from deskagent.speech.tts.base import TtsError

__all__ = ["CloudSynthesizer", "speech_url"]

log = logging.getLogger(__name__)

# Only used to give an empty answer a shape. Cloud voices in this family return
# 24 kHz, so an empty block claims the same rate the next one will really have.
FALLBACK_RATE: Final = 24_000


def speech_url(base_url: str) -> str:
    """The speech endpoint for a base URL given with or without ``/v1``."""
    return endpoint_url(base_url, "audio/speech")


class CloudSynthesizer:
    """Talks to any endpoint that implements OpenAI's speech API."""

    name = "cloud"

    def __init__(
        self,
        provider: ProviderConfig,
        *,
        model: str,
        config: TtsConfig | None = None,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        sleep: Sleeper | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self._config = config if config is not None else TtsConfig()
        self._api_key = (api_key or "").strip()
        self._client = client if client is not None else self._build_client(provider)
        self._owns_client = client is None
        self._sleep: Sleeper = sleep if sleep is not None else asyncio.sleep

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Sleeper | None = None,
    ) -> CloudSynthesizer:
        return cls(
            settings.provider,
            model=settings.models.tts,
            config=settings.speech.tts,
            api_key=settings.provider.api_key(),
            client=client,
            sleep=sleep,
        )

    @staticmethod
    def _build_client(provider: ProviderConfig) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(provider.timeout_s, connect=provider.connect_timeout_s),
        )

    @property
    def voice(self) -> str:
        """The voice this synthesizer asks for when a call does not name one."""
        return self._config.voice

    async def aclose(self) -> None:
        """Close the HTTP client, if this synthesizer is the one that made it."""
        if self._owns_client:
            await self._client.aclose()

    async def synthesize(self, text: str, *, voice: str | None = None) -> Audio:
        """Turn one sentence into audio the player can hand to the device."""
        spoken = text.strip()
        if not spoken:
            return silence(0, sample_rate=FALLBACK_RATE)
        require_key(self.provider, self._api_key)

        body: dict[str, object] = {
            "model": self.model,
            "input": spoken,
            "voice": voice if voice else self._config.voice,
            # Not the endpoint's default, and the reason this module works at all.
            "response_format": "wav",
        }
        if self._config.speed != 1.0:
            body["speed"] = self._config.speed

        headers = request_headers(
            api_key=self._api_key,
            extra=self.provider.headers,
            accept="audio/wav, application/json",
        )
        url = speech_url(self.provider.base_url)
        response = await send(
            lambda: self._client.post(url, json=body, headers=headers),
            attempts=self.provider.max_retries + 1,
            host=self.provider.host,
            sleep=self._sleep,
            endpoint="speech",
        )
        return self._audio(response)

    def _audio(self, response: httpx.Response) -> Audio:
        """The WAV that came back, or a sentence about what came back instead."""
        content_type = response.headers.get("content-type", "")
        if content_type.startswith("application/json"):
            # A 200 with a JSON body is a provider reporting a problem in the
            # wrong place -- usually an unknown voice name. Its own words are the
            # most useful thing here.
            body = decode_json(response)
            detail = str(body.get("error") or body.get("message") or body)
            raise TtsError(f"the voice endpoint answered with JSON, not audio: {excerpt(detail)}")
        if not response.content:
            raise TtsError("the voice endpoint answered with no audio at all")

        try:
            return Audio.from_wav(response.content)
        except AudioError as exc:
            raise TtsError(
                f"the voice endpoint sent {content_type or 'unknown audio'} despite being "
                f"asked for WAV ({exc}); deskagent has no decoder for it",
                advice="the provider's audio format is not one deskagent can play",
            ) from exc
