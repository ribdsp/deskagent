"""What deskagent uploads to be transcribed, and what it does with the answer.

No network and no model download: the cloud backend drives a fake transport and
the local one a fake model, so both run in CI on a machine with neither a key nor
a GPU.

The cases are the ones that cost a question in the field rather than the ones the
API reference lists. A gateway answered ``verbose_json`` with a 400. A 48 kHz
stereo device tripled the upload for an identical transcript. Whisper returned a
single space for a cough. ``privacy.local_only`` was on while ``stt.backend`` still
said ``cloud`` -- and the recording went out anyway. Each of those is a test here.
"""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from typing import Any

import httpx
import numpy as np
import pytest

from deskagent.config import ProviderConfig, Settings, SttConfig
from deskagent.llm.base import (
    AuthError,
    BadRequest,
    LLMError,
    MalformedResponse,
    ProviderUnavailable,
    RateLimited,
)
from deskagent.speech.audio import Audio, silence
from deskagent.speech.stt import transcriber_for
from deskagent.speech.stt.base import (
    SttError,
    Transcriber,
    TranscriberUnavailable,
    Transcript,
)
from deskagent.speech.stt.cloud_openai import CloudTranscriber, transcriptions_url
from deskagent.speech.stt.local_whisper import WARM_UP, LocalTranscriber, first_working

RATE = 16_000


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
def spoken(rate: int = RATE, *, channels: int = 1, ms: int = 500) -> Audio:
    """Half a second of something, loud enough to be a question."""
    count = rate * ms // 1000
    at = np.arange(count, dtype=np.float32)
    tone = (np.sin(at * 2 * np.pi * 220 / rate) * 8000).astype("<i2")
    if channels == 2:
        tone = np.repeat(tone, 2)
    return Audio(tone.tobytes(), sample_rate=rate, channels=channels)


def heard(text: str = "what does this button do", **extra: Any) -> httpx.Response:
    """A 200 in the shape ``response_format=json`` is documented to return."""
    body: dict[str, Any] = {"text": text}
    body.update(extra)
    return httpx.Response(200, json=body)


def fail(status: int, body: Any = None, **headers: str) -> httpx.Response:
    if body is None:
        body = {"error": {"message": "something went wrong", "type": "server_error"}}
    return httpx.Response(status, json=body, headers=headers)


class Provider:
    """Answers from a script, remembers the uploads, and never really sleeps."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses) or [heard()]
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
    def form(self) -> dict[str, bytes]:
        return form_parts(self.requests[-1])

    @property
    def uploaded(self) -> Audio:
        """The recording as the provider received it."""
        return Audio.from_wav(self.form["file"])

    @property
    def field(self) -> dict[str, str]:
        return {name: value.decode() for name, value in self.form.items() if name != "file"}


def form_parts(request: httpx.Request) -> dict[str, bytes]:
    """The multipart body, split back into named parts.

    Reading the body the way a provider does is the only way to assert that the
    upload really is a WAV and really carries the configured model, rather than
    that deskagent called a method that was supposed to do that.
    """
    content_type = request.headers["content-type"]
    boundary = content_type.split("boundary=", 1)[1].strip().strip('"').encode()
    parts: dict[str, bytes] = {}
    for chunk in request.content.split(b"--" + boundary):
        head, _, body = chunk.partition(b"\r\n\r\n")
        found = re.search(rb'name="([^"]+)"', head)
        if found:
            parts[found.group(1).decode()] = body.removesuffix(b"\r\n")
    return parts


@asynccontextmanager
async def cloud(
    provider: Provider,
    *,
    base_url: str = "https://api.example.com",
    api_key: str | None = "sk-test",
    model: str = "whisper-1",
    config: SttConfig | None = None,
    **provider_kwargs: Any,
) -> Any:
    settings = ProviderConfig(base_url=base_url, **provider_kwargs)
    transport = httpx.MockTransport(provider.handle)
    async with httpx.AsyncClient(transport=transport) as client:
        yield CloudTranscriber(
            settings,
            model=model,
            config=config,
            api_key=api_key,
            client=client,
            sleep=provider.sleep,
        )


class Segment:
    """One piece of what faster-whisper heard."""

    def __init__(self, text: str) -> None:
        self.text = text


class Info:
    def __init__(self, language: str = "en", duration: float = 0.5) -> None:
        self.language = language
        self.duration = duration


class FakeModel:
    """A ``WhisperModel`` without the 75 MB download."""

    def __init__(
        self,
        *texts: str,
        info: Any = None,
        error: Exception | None = None,
        lazy_error: Exception | None = None,
    ) -> None:
        self.texts = texts or ("what does this button do",)
        self.info = info if info is not None else Info()
        self.error = error
        self.lazy_error = lazy_error
        self.calls: list[tuple[np.ndarray, dict[str, Any]]] = []

    def transcribe(self, samples: np.ndarray, **kwargs: Any) -> Any:
        self.calls.append((samples, kwargs))
        if self.error is not None:
            raise self.error
        # A generator, like the real one: whoever iterates it does the work.
        return self._segments(), self.info

    def _segments(self) -> Any:
        # ``lazy_error`` is the CUDA shape: a generator function raises nothing until
        # it is iterated, so a missing cuBLAS surfaces here rather than at the call.
        if self.lazy_error is not None:
            raise self.lazy_error
        for text in self.texts:
            yield Segment(text)

    @property
    def samples(self) -> np.ndarray:
        return self.calls[-1][0]


class Factory:
    """Counts how many models were built, which should be one per transcriber."""

    def __init__(self, model: Any = None, *, error: Exception | None = None) -> None:
        self.model = model if model is not None else FakeModel()
        self.error = error
        self.builds = 0

    def __call__(self) -> Any:
        self.builds += 1
        if self.error is not None:
            raise self.error
        return self.model


def local(model: Any = None, **config: Any) -> tuple[LocalTranscriber, Factory]:
    factory = Factory(model)
    return LocalTranscriber(SttConfig(**config), model_factory=factory), factory


# ---------------------------------------------------------------------------
# The endpoint
# ---------------------------------------------------------------------------
class TestTheEndpointUrl:
    def test_a_hosted_base_url_gets_the_full_path(self) -> None:
        assert (
            transcriptions_url("https://api.example.com")
            == "https://api.example.com/v1/audio/transcriptions"
        )

    def test_a_base_url_that_already_ends_in_v1_is_not_doubled(self) -> None:
        assert (
            transcriptions_url("http://localhost:1234/v1")
            == "http://localhost:1234/v1/audio/transcriptions"
        )

    async def test_the_upload_goes_where_the_url_says(self) -> None:
        provider = Provider()
        async with cloud(provider, base_url="http://localhost:1234/v1/") as stt:
            await stt.transcribe(spoken())

        assert str(provider.requests[0].url) == "http://localhost:1234/v1/audio/transcriptions"


# ---------------------------------------------------------------------------
# The upload
# ---------------------------------------------------------------------------
class TestWhatIsUploaded:
    async def test_the_recording_arrives_as_a_readable_wav(self) -> None:
        provider = Provider()
        async with cloud(provider) as stt:
            await stt.transcribe(spoken())

        assert provider.form["file"].startswith(b"RIFF")
        assert provider.uploaded.duration_ms == 500

    async def test_the_configured_model_is_named(self) -> None:
        provider = Provider()
        async with cloud(provider, model="deskagent/transcribe") as stt:
            await stt.transcribe(spoken())

        assert provider.field["model"] == "deskagent/transcribe"

    async def test_the_reply_is_asked_for_as_plain_json(self) -> None:
        # verbose_json would carry the language and duration, and is also what a
        # few gateways answer with a 400. The question matters more.
        provider = Provider()
        async with cloud(provider) as stt:
            await stt.transcribe(spoken())

        assert provider.field["response_format"] == "json"

    async def test_httpx_writes_the_content_type_because_only_it_knows_the_boundary(
        self,
    ) -> None:
        provider = Provider()
        async with cloud(provider) as stt:
            await stt.transcribe(spoken())

        content_type = provider.requests[0].headers["content-type"]
        assert content_type.startswith("multipart/form-data; boundary=")

    async def test_the_key_travels_as_a_bearer_token(self) -> None:
        provider = Provider()
        async with cloud(provider, api_key="sk-secret") as stt:
            await stt.transcribe(spoken())

        assert provider.requests[0].headers["authorization"] == "Bearer sk-secret"

    async def test_no_language_is_sent_when_none_is_configured(self) -> None:
        # An empty language field is not the same as an absent one: some servers
        # take it literally and try to transcribe English as "".
        provider = Provider()
        async with cloud(provider) as stt:
            await stt.transcribe(spoken())

        assert "language" not in provider.field

    async def test_the_configured_language_is_sent(self) -> None:
        provider = Provider()
        async with cloud(provider, config=SttConfig(language="id")) as stt:
            await stt.transcribe(spoken())

        assert provider.field["language"] == "id"

    async def test_a_language_given_for_one_question_wins(self) -> None:
        provider = Provider()
        async with cloud(provider, config=SttConfig(language="id")) as stt:
            await stt.transcribe(spoken(), language="en")

        assert provider.field["language"] == "en"

    async def test_an_empty_language_asks_the_provider_to_detect_it(self) -> None:
        provider = Provider()
        async with cloud(provider, config=SttConfig(language="id")) as stt:
            await stt.transcribe(spoken(), language="")

        assert "language" not in provider.field

    async def test_a_48khz_stereo_recording_is_uploaded_as_16khz_mono(self) -> None:
        # Three times the bytes for the same transcript, uploaded while somebody
        # waits to be answered out loud.
        provider = Provider()
        async with cloud(provider) as stt:
            await stt.transcribe(spoken(48_000, channels=2))

        uploaded = provider.uploaded
        assert (uploaded.sample_rate, uploaded.channels) == (16_000, 1)
        assert uploaded.duration_ms == pytest.approx(500, abs=2)

    async def test_a_recording_below_the_model_rate_is_not_upsampled(self) -> None:
        # Interpolating 8 kHz up to 16 kHz invents detail and doubles the upload.
        provider = Provider()
        async with cloud(provider) as stt:
            await stt.transcribe(spoken(8_000))

        assert provider.uploaded.sample_rate == 8_000

    async def test_silence_is_never_uploaded(self) -> None:
        provider = Provider()
        async with cloud(provider) as stt:
            transcript = await stt.transcribe(Audio(b"", sample_rate=RATE))

        assert transcript.is_empty
        assert provider.requests == []


# ---------------------------------------------------------------------------
# The answer
# ---------------------------------------------------------------------------
class TestWhatComesBack:
    async def test_the_text_is_what_was_said(self) -> None:
        provider = Provider(heard("  ini fungsinya apa  "))
        async with cloud(provider) as stt:
            transcript = await stt.transcribe(spoken())

        assert transcript.text == "ini fungsinya apa"
        assert not transcript.is_empty

    async def test_nothing_said_is_data_rather_than_a_failure(self) -> None:
        # Whisper answers a cough with a space. The session goes quiet again; it
        # does not have to catch an exception to do that.
        provider = Provider(heard("   "))
        async with cloud(provider) as stt:
            transcript = await stt.transcribe(spoken())

        assert transcript.is_empty

    async def test_the_model_that_ran_is_reported(self) -> None:
        provider = Provider(heard(model="whisper-large-v3"))
        async with cloud(provider) as stt:
            transcript = await stt.transcribe(spoken())

        assert transcript.model == "whisper-large-v3"

    async def test_the_requested_model_is_reported_when_the_provider_is_quiet(
        self,
    ) -> None:
        provider = Provider()
        async with cloud(provider, model="deskagent/transcribe") as stt:
            transcript = await stt.transcribe(spoken())

        assert transcript.model == "deskagent/transcribe"

    async def test_language_and_duration_are_kept_when_volunteered(self) -> None:
        provider = Provider(heard(language="id", duration=1.25))
        async with cloud(provider) as stt:
            transcript = await stt.transcribe(spoken())

        assert (transcript.language, transcript.duration_s) == ("id", 1.25)

    async def test_a_plain_json_reply_reports_neither_rather_than_guessing(self) -> None:
        provider = Provider()
        async with cloud(provider) as stt:
            transcript = await stt.transcribe(spoken())

        assert transcript.language == ""
        assert transcript.duration_s == 0.0

    @pytest.mark.parametrize("duration", ["soon", None, -3, [1]])
    async def test_a_duration_that_is_not_a_number_is_not_a_failed_question(
        self, duration: Any
    ) -> None:
        provider = Provider(heard(duration=duration))
        async with cloud(provider) as stt:
            transcript = await stt.transcribe(spoken())

        assert transcript.duration_s == 0.0

    async def test_a_reply_with_no_text_field_says_which_keys_arrived(self) -> None:
        provider = Provider(httpx.Response(200, json={"transcript": "hi", "id": "1"}))
        async with cloud(provider) as stt:
            with pytest.raises(SttError) as caught:
                await stt.transcribe(spoken())

        assert "id, transcript" in str(caught.value)
        assert "could not read" in caught.value.spoken()

    async def test_a_reply_with_no_fields_at_all_still_reads(self) -> None:
        provider = Provider(httpx.Response(200, json={}))
        async with cloud(provider) as stt:
            with pytest.raises(SttError) as caught:
                await stt.transcribe(spoken())

        assert "none" in str(caught.value)


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------
class TestWhenItGoesWrong:
    async def test_a_missing_key_is_caught_before_the_upload(self) -> None:
        provider = Provider()
        async with cloud(provider, api_key=None) as stt:
            with pytest.raises(AuthError) as caught:
                await stt.transcribe(spoken())

        assert "DESKAGENT_API_KEY" in str(caught.value)
        assert provider.requests == []

    async def test_a_local_provider_needs_no_key(self) -> None:
        # LM Studio and llama.cpp are reached without one; demanding a key would
        # make the offline-ish setup impossible to configure.
        provider = Provider()
        async with cloud(provider, base_url="http://localhost:1234/v1", api_key=None) as stt:
            transcript = await stt.transcribe(spoken())

        assert transcript.text == "what does this button do"

    async def test_a_rejected_key_says_so(self) -> None:
        provider = Provider(fail(401, {"error": {"message": "invalid api key"}}))
        async with cloud(provider) as stt:
            with pytest.raises(AuthError) as caught:
                await stt.transcribe(spoken())

        assert "invalid api key" in str(caught.value)

    async def test_a_rate_limit_is_retried_and_then_reported(self) -> None:
        provider = Provider(fail(429, **{"retry-after": "2"}))
        async with cloud(provider, max_retries=1) as stt:
            with pytest.raises(RateLimited):
                await stt.transcribe(spoken())

        assert len(provider.requests) == 2
        assert provider.slept == [2.0]

    async def test_a_second_attempt_builds_its_own_upload(self) -> None:
        # A multipart body is consumed by sending it, so a retry that reused the
        # first one would upload nothing at all.
        provider = Provider(fail(503), heard("second time lucky"))
        async with cloud(provider, max_retries=1) as stt:
            transcript = await stt.transcribe(spoken())

        assert transcript.text == "second time lucky"
        assert form_parts(provider.requests[1])["file"].startswith(b"RIFF")

    async def test_a_provider_that_cannot_be_reached_names_the_host(self) -> None:
        provider = Provider(httpx.ConnectError("no route to host"))
        async with cloud(provider, max_retries=0) as stt:
            with pytest.raises(ProviderUnavailable) as caught:
                await stt.transcribe(spoken())

        assert "api.example.com" in str(caught.value)

    async def test_a_wrong_url_answering_html_is_not_a_transcript(self) -> None:
        provider = Provider(httpx.Response(200, text="<html>nope</html>"))
        async with cloud(provider) as stt:
            with pytest.raises(MalformedResponse):
                await stt.transcribe(spoken())

    async def test_a_404_points_at_the_setting_that_is_wrong(self) -> None:
        provider = Provider(fail(404))
        async with cloud(provider) as stt:
            with pytest.raises(BadRequest) as caught:
                await stt.transcribe(spoken())

        assert "transcriptions" in str(caught.value)
        assert "base_url" in caught.value.spoken()

    async def test_every_failure_can_be_said_out_loud(self) -> None:
        # The session catches one exception type and speaks it; a transcription
        # that failed has to travel that same road.
        assert issubclass(SttError, LLMError)
        assert issubclass(TranscriberUnavailable, SttError)
        assert SttError("technical detail").spoken() != "technical detail"


# ---------------------------------------------------------------------------
# The model on this machine
# ---------------------------------------------------------------------------
class TestTheLocalModel:
    async def test_the_segments_become_one_question(self) -> None:
        stt, _ = local(FakeModel(" ini ", " fungsinya apa "))
        transcript = await stt.transcribe(spoken())

        assert transcript.text == "ini fungsinya apa"

    async def test_what_the_model_knew_is_reported(self) -> None:
        stt, _ = local(FakeModel(info=Info(language="id", duration=2.5)), local_model="small")
        transcript = await stt.transcribe(spoken())

        assert (transcript.language, transcript.duration_s) == ("id", 2.5)
        assert transcript.model == "small"

    async def test_a_version_that_reports_nothing_still_gives_a_transcript(self) -> None:
        stt, _ = local(FakeModel("hello", info=object()))
        transcript = await stt.transcribe(spoken())

        assert transcript.text == "hello"
        assert (transcript.language, transcript.duration_s) == ("", 0.0)

    async def test_a_cough_is_nothing_said_rather_than_a_failure(self) -> None:
        stt, _ = local(FakeModel(" ", "\n"))
        transcript = await stt.transcribe(spoken())

        assert transcript.is_empty

    async def test_the_model_reads_mono_16khz_floats(self) -> None:
        model = FakeModel()
        stt, _ = local(model)
        await stt.transcribe(spoken(48_000, channels=2))

        samples = model.samples
        assert samples.dtype == np.float32
        assert samples.ndim == 1
        assert len(samples) == pytest.approx(8_000, abs=2)  # 500ms at 16kHz
        assert np.max(np.abs(samples)) <= 1.0

    async def test_whispers_own_voice_detection_is_left_off(self) -> None:
        # The utterance tracker already decided where speech starts and stops.
        # Trimming twice is how a short question becomes an empty transcript.
        model = FakeModel()
        stt, _ = local(model)
        await stt.transcribe(spoken())

        assert model.calls[-1][1]["vad_filter"] is False
        assert model.calls[-1][1]["condition_on_previous_text"] is False

    async def test_the_configured_language_is_passed_down(self) -> None:
        model = FakeModel()
        stt, _ = local(model, language="id")
        await stt.transcribe(spoken())

        assert model.calls[-1][1]["language"] == "id"

    async def test_a_language_given_for_one_question_wins(self) -> None:
        model = FakeModel()
        stt, _ = local(model, language="id")
        await stt.transcribe(spoken(), language="en")

        assert model.calls[-1][1]["language"] == "en"

    async def test_the_model_is_loaded_once_and_kept_warm(self) -> None:
        stt, factory = local()
        await stt.transcribe(spoken())
        await stt.transcribe(spoken())

        assert factory.builds == 1
        assert stt.is_loaded

    async def test_two_questions_at_once_still_load_one_model(self) -> None:
        stt, factory = local()
        await asyncio.gather(stt.transcribe(spoken()), stt.transcribe(spoken()))

        assert factory.builds == 1

    async def test_silence_never_loads_the_model(self) -> None:
        stt, factory = local()
        transcript = await stt.transcribe(Audio(b"", sample_rate=RATE))

        assert transcript.is_empty
        assert factory.builds == 0
        assert not stt.is_loaded

    async def test_closing_releases_the_model(self) -> None:
        stt, factory = local()
        await stt.transcribe(spoken())
        await stt.aclose()

        assert not stt.is_loaded
        await stt.transcribe(spoken())
        assert factory.builds == 2

    async def test_a_missing_extra_says_what_to_install(self) -> None:
        stt = LocalTranscriber(
            model_factory=Factory(error=TranscriberUnavailable("install deskagent[wakeword]"))
        )
        with pytest.raises(TranscriberUnavailable) as caught:
            await stt.transcribe(spoken())

        assert "deskagent[wakeword]" in str(caught.value)

    async def test_a_model_that_will_not_load_names_itself(self) -> None:
        # A first run with no network, a full disk, a typo in the model name.
        stt = LocalTranscriber(
            SttConfig(local_model="tinyy"),
            model_factory=Factory(error=OSError("no such file")),
        )
        with pytest.raises(SttError) as caught:
            await stt.transcribe(spoken())

        assert "tinyy" in str(caught.value)
        assert "no such file" in str(caught.value)

    async def test_a_model_that_fails_mid_transcription_is_reported(self) -> None:
        stt, _ = local(FakeModel(error=RuntimeError("CUDA out of memory")))
        with pytest.raises(SttError) as caught:
            await stt.transcribe(spoken())

        assert "CUDA out of memory" in str(caught.value)

    async def test_a_failure_that_waits_for_the_generator_is_reported_too(self) -> None:
        # The segments are drained inside _run's try for this reason: faster-whisper
        # does the work on iteration, so a failure arrives after transcribe() returned.
        stt, _ = local(FakeModel(lazy_error=RuntimeError("cudnn64_9.dll is not found")))
        with pytest.raises(SttError) as caught:
            await stt.transcribe(spoken())

        assert "cudnn64_9.dll" in str(caught.value)

    def test_settings_choose_the_model_and_the_precision(self) -> None:
        settings = Settings.model_validate(
            {"speech": {"stt": {"local_model": "base", "local_compute_type": "float16"}}}
        )
        stt = LocalTranscriber.from_settings(settings)

        assert stt.model == "base"
        assert stt._config.local_compute_type == "float16"


# ---------------------------------------------------------------------------
# Which device it runs on
# ---------------------------------------------------------------------------
class TestChoosingTheDevice:
    """The GPU is not accepted until it has actually transcribed something.

    Measured on this machine, and the reason this code exists: an RTX 4050 with
    faster-whisper but without the ``[cuda]`` wheels *builds* a CUDA model happily,
    logs that it is using it, and then raises ``Library cublas64_12.dll is not
    found`` when the first audio arrives. Trying the constructor proves nothing, so
    every NVIDIA user without those wheels -- deskagent's own audience -- got a wake
    word that silently never worked and a question that failed at the last step.
    """

    def test_the_gpu_is_kept_when_it_can_transcribe(self) -> None:
        built: list[str] = []

        def make(device: str) -> Any:
            built.append(device)
            return FakeModel()

        model = first_working(make)

        assert isinstance(model, FakeModel)
        # No second model: a working GPU must not also pay for a CPU one.
        assert built == ["auto"]

    def test_a_gpu_that_only_fails_on_the_first_audio_falls_back(self) -> None:
        cublas = RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
        models = {"auto": FakeModel(lazy_error=cublas), "cpu": FakeModel()}

        # The bug this guards: with the failure only raised on iteration, a fallback
        # that trusts the constructor returns the broken model.
        assert first_working(models.__getitem__) is models["cpu"]

    def test_a_gpu_that_cannot_even_be_built_falls_back_too(self) -> None:
        cpu = FakeModel()

        def make(device: str) -> Any:
            if device == "auto":
                raise ValueError("unsupported device auto")
            return cpu

        assert first_working(make) is cpu

    def test_the_reason_the_gpu_was_dropped_is_in_the_log(self, caplog) -> None:
        models = {"auto": FakeModel(lazy_error=RuntimeError("cublas64_12.dll")), "cpu": FakeModel()}

        with caplog.at_level(logging.INFO, logger="deskagent.speech.stt.local_whisper"):
            first_working(models.__getitem__)

        # Both halves matter: which device ran, and why the other one did not.
        assert "cublas64_12.dll" in caplog.text
        assert "CPU" in caplog.text

    def test_a_machine_where_neither_works_raises_what_the_cpu_said(self) -> None:
        # Not the GPU's error: the user can do something about a missing CPU backend,
        # whereas "no CUDA" would send them shopping for wheels they do not need.
        def make(device: str) -> Any:
            raise RuntimeError(f"no {device} backend in this build")

        with pytest.raises(RuntimeError, match="no cpu backend"):
            first_working(make)

    def test_what_the_device_is_asked_to_transcribe_is_silence(self) -> None:
        model = FakeModel()
        first_working(lambda _device: model)

        samples, kwargs = model.calls[-1]
        assert not samples.any()  # nothing is said, so nothing can be misheard
        assert len(samples) == RATE // 10  # a tenth of a second, not a whole question
        assert samples.dtype == np.float32  # what CTranslate2 accepts without a copy
        # With the VAD on, an empty result would mean "trimmed", not "it works".
        assert kwargs == {"vad_filter": False}

    def test_the_warm_up_is_shared_rather_than_rebuilt_per_attempt(self) -> None:
        # Both attempts hand over the same array: it is a constant, and allocating a
        # fresh one per device would be work done at the worst moment, model load.
        models = {"auto": FakeModel(lazy_error=RuntimeError("nope")), "cpu": FakeModel()}
        first_working(models.__getitem__)

        assert models["auto"].samples is WARM_UP
        assert models["cpu"].samples is WARM_UP


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------
class TestChoosingATranscriber:
    async def test_the_default_is_the_configured_cloud_endpoint(self) -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(Provider().handle)) as client:
            stt = transcriber_for(Settings(), client=client)

        assert isinstance(stt, CloudTranscriber)
        assert stt.name == "cloud"

    def test_the_local_backend_is_built_when_asked_for(self) -> None:
        settings = Settings.model_validate({"speech": {"stt": {"backend": "local"}}})
        stt = transcriber_for(settings)

        assert isinstance(stt, LocalTranscriber)
        assert stt.name == "local"

    def test_local_only_cannot_be_configured_with_a_cloud_transcriber(self) -> None:
        # Not enforced here, and deliberately so: a profile that promises nothing
        # leaves the machine while naming a cloud transcriber is refused at load,
        # which is a message at startup rather than a surprise mid-question. A
        # second check in this factory would be a second place to disagree.
        with pytest.raises(ValueError, match=r"speech\.stt\.backend"):
            Settings.model_validate(
                {
                    "privacy": {"local_only": True},
                    "provider": {"base_url": "http://localhost:11434"},
                    "speech": {"stt": {"backend": "cloud"}, "tts": {"backend": "os"}},
                }
            )

    def test_a_fully_local_profile_transcribes_here(self) -> None:
        settings = Settings.model_validate(
            {
                "privacy": {"local_only": True},
                "provider": {"base_url": "http://localhost:11434"},
                "speech": {"stt": {"backend": "local"}, "tts": {"backend": "os"}},
            }
        )
        assert isinstance(transcriber_for(settings), LocalTranscriber)

    async def test_both_backends_satisfy_the_contract(self) -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(Provider().handle)) as client:
            assert isinstance(
                CloudTranscriber(ProviderConfig(), model="m", client=client), Transcriber
            )
        assert isinstance(LocalTranscriber(model_factory=Factory()), Transcriber)

    async def test_a_borrowed_client_is_not_closed_by_the_transcriber(self) -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(Provider().handle))
        stt = CloudTranscriber(ProviderConfig(), model="m", api_key="k", client=client)

        await stt.aclose()
        assert not client.is_closed
        await client.aclose()

    async def test_a_client_the_transcriber_made_is_closed(self) -> None:
        stt = CloudTranscriber(ProviderConfig(), model="m", api_key="k")

        await stt.aclose()
        assert stt._client.is_closed


# ---------------------------------------------------------------------------
# The transcript itself
# ---------------------------------------------------------------------------
class TestTheTranscript:
    def test_nothing_said_is_the_default(self) -> None:
        assert Transcript().is_empty

    def test_a_transcript_cannot_be_edited_after_the_fact(self) -> None:
        # The same transcript goes to the orb, the log and the model.
        transcript = Transcript(text="hello")
        with pytest.raises(AttributeError):
            transcript.text = "goodbye"  # type: ignore[misc]

    def test_silence_has_a_duration_but_no_words(self) -> None:
        assert silence(200, sample_rate=RATE).duration_ms == 200
