"""Transcription through an OpenAI-compatible endpoint: ``/v1/audio/transcriptions``.

The recording goes up as a multipart WAV, which is the one format every provider
in this family accepts and the one the standard library can write without a
transcoder. URLs, headers, retries and failures are :mod:`deskagent.provider`'s,
so a 429 here behaves exactly like a 429 on the chat endpoint.

Three choices deserve their reasons.

*The upload is downsampled to 16 kHz.* Whisper and everything shaped like it work
at 16 kHz internally, so a 48 kHz recording is three times the bytes for the same
transcript -- and those bytes are uploaded while somebody waits to be answered.
Audio already at or below 16 kHz is sent untouched; upsampling would invent
detail and cost more.

*The reply is asked for as plain ``json``.* ``verbose_json`` would add the detected
language and the duration, which this module would happily report, but it is an
extension some gateways answer with a 400 -- and losing the question to get a
metadata field back is the wrong trade. Those fields are read when a provider
volunteers them anyway, which several do.

*Silence never becomes a request.* An empty recording is answered locally with an
empty transcript: uploading nothing costs a round trip and returns whatever the
model hallucinates over silence, which is worse than nothing.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from deskagent.config import ProviderConfig, Settings, SttConfig
from deskagent.provider import (
    Sleeper,
    decode_json,
    endpoint_url,
    excerpt,
    request_headers,
    require_key,
    send,
)
from deskagent.speech.audio import Audio
from deskagent.speech.stt.base import SttError, Transcript

__all__ = ["CloudTranscriber", "transcriptions_url"]

log = logging.getLogger(__name__)

# What every model in this family works at internally. Sending more is upload
# latency the user waits through for an identical transcript.
UPLOAD_RATE = 16_000


def transcriptions_url(base_url: str) -> str:
    """The transcription endpoint for a base URL given either way."""
    return endpoint_url(base_url, "audio/transcriptions")


class CloudTranscriber:
    """Talks to any endpoint that implements OpenAI's transcription API."""

    name = "cloud"

    def __init__(
        self,
        provider: ProviderConfig,
        *,
        model: str,
        config: SttConfig | None = None,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        sleep: Sleeper | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self._config = config if config is not None else SttConfig()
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
    ) -> CloudTranscriber:
        return cls(
            settings.provider,
            model=settings.models.stt,
            config=settings.speech.stt,
            api_key=settings.provider.api_key(),
            client=client,
            sleep=sleep,
        )

    @staticmethod
    def _build_client(provider: ProviderConfig) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(provider.timeout_s, connect=provider.connect_timeout_s),
        )

    async def aclose(self) -> None:
        """Close the HTTP client, if this transcriber is the one that made it."""
        if self._owns_client:
            await self._client.aclose()

    async def transcribe(self, audio: Audio, *, language: str | None = None) -> Transcript:
        """Upload the recording and return what the provider heard in it."""
        if audio.is_empty:
            return Transcript()
        require_key(self.provider, self._api_key)

        wav = _for_upload(audio).to_wav()
        data = {"model": self.model, "response_format": "json"}
        chosen = language if language is not None else self._config.language
        if chosen:
            data["language"] = chosen

        url = transcriptions_url(self.provider.base_url)
        # No content-type of our own: only httpx knows the multipart boundary it
        # is about to generate, and a wrong one is a 400 that reads like a bad key.
        headers = request_headers(
            api_key=self._api_key, extra=self.provider.headers, content_type=None
        )
        response = await send(
            lambda: self._client.post(
                url,
                data=data,
                files={"file": ("speech.wav", wav, "audio/wav")},
                headers=headers,
            ),
            attempts=self.provider.max_retries + 1,
            host=self.provider.host,
            sleep=self._sleep,
            endpoint="transcriptions",
        )
        return self._parse(decode_json(response))

    def _parse(self, body: dict[str, Any]) -> Transcript:
        if "text" not in body:
            # A 200 with no text is a provider speaking a dialect deskagent does
            # not know. Saying which keys did arrive is what makes that reportable.
            raise SttError(
                "the transcription reply has no text field "
                f"(keys: {excerpt(', '.join(sorted(map(str, body)))) or 'none'})",
                advice="the provider sent a transcript deskagent could not read",
            )
        return Transcript(
            text=str(body.get("text") or "").strip(),
            language=str(body.get("language") or ""),
            duration_s=_as_float(body.get("duration")),
            model=str(body.get("model") or self.model),
        )


def _for_upload(audio: Audio) -> Audio:
    """Mono, and no finer than the model works at."""
    mono = audio.to_mono()
    if mono.sample_rate <= UPLOAD_RATE:
        return mono
    return mono.resampled(UPLOAD_RATE)


def _as_float(value: Any) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0
