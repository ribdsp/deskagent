"""Transcription on this machine, through faster-whisper.

This is the backend that makes ``privacy.local_only`` mean something: the
recording never leaves the laptop. It costs a model download once (``tiny`` is
about 75 MB) and roughly a second of CPU per question, which is the honest price
of not sending audio anywhere.

The same model serves the wake word in :mod:`deskagent.speech.wake`, which is why
it lives behind the ``[wakeword]`` extra rather than ``[voice]``: one small model,
two jobs, one download.

Four details are deliberate.

*The audio is handed over as samples, not as a file.* faster-whisper accepts a
float32 array, so there is no temporary WAV, no directory to clean up, and no
transcoder -- which matters, because this machine cannot install one.

*The model is loaded once, off the event loop.* Loading takes seconds and holds
the GIL; doing it inline would freeze the orb and every animation on it. A lock
means two questions asked at once still load one model.

*The GPU is not trusted until it has transcribed something.* CTranslate2 builds a
CUDA model happily on a machine that has a GPU but not the cuBLAS and cuDNN wheels
(the ``[cuda]`` extra) and only fails when the first audio arrives -- so trying the
constructor proves nothing. A tenth of a second of silence at load time is a much
better place to discover that than the middle of a question, and the CPU gives the
same transcript more slowly. The log says which one ran.

*Voice detection is not run twice.* The utterance tracker already decided where
speech starts and stops; letting Whisper's own VAD trim the recording again is how
a short question becomes an empty transcript.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, Final

import numpy as np

from deskagent.config import Settings, SttConfig
from deskagent.speech.audio import FULL_SCALE, Audio
from deskagent.speech.stt.base import SttError, TranscriberUnavailable, Transcript

__all__ = ["LocalTranscriber", "first_working"]

log = logging.getLogger(__name__)

# What Whisper is trained at. Anything else is resampled, in both directions.
MODEL_RATE = 16_000

# The audio a device has to survive before it is used for a question: a tenth of a
# second of silence, which every backend answers with no segments at all.
WARM_UP: Final = np.zeros(MODEL_RATE // 10, dtype=np.float32)

ModelFactory = Callable[[], Any]


class LocalTranscriber:
    """A local Whisper model, loaded on the first question and kept warm."""

    name = "local"

    def __init__(
        self,
        config: SttConfig | None = None,
        *,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self._config = config if config is not None else SttConfig()
        self._factory = (
            model_factory if model_factory is not None else _whisper_factory(self._config)
        )
        self._model: Any = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> LocalTranscriber:
        return cls(settings.speech.stt)

    @property
    def model(self) -> str:
        """Which Whisper size this is, named the way the cloud backend names its."""
        return self._config.local_model

    @property
    def is_loaded(self) -> bool:
        """Whether the model is in memory, which the first question pays for."""
        return self._model is not None

    async def aclose(self) -> None:
        """Drop the model, releasing its memory and any GPU it was holding."""
        self._model = None

    async def transcribe(self, audio: Audio, *, language: str | None = None) -> Transcript:
        """Transcribe here, on a worker thread, without touching the network."""
        if audio.is_empty:
            return Transcript()
        model = await self._loaded()
        samples = _for_model(audio)
        chosen = language if language is not None else self._config.language
        return await asyncio.to_thread(self._run, model, samples, chosen)

    async def _loaded(self) -> Any:
        async with self._lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load)
            return self._model

    def _load(self) -> Any:
        try:
            model = self._factory()
        except SttError:
            raise  # already says what to install
        except Exception as exc:
            # A first run with no network, a full disk, a model name with a typo:
            # all arrive here, and all are things the user can act on once named.
            raise SttError(
                f"could not load the offline speech model {self._config.local_model!r}: {exc}",
                advice="the offline speech model could not be loaded; see the log",
            ) from exc
        log.info(
            "offline transcription is using the %r model (%s)",
            self._config.local_model,
            self._config.local_compute_type,
        )
        return model

    def _run(self, model: Any, samples: np.ndarray, language: str | None) -> Transcript:
        """Called on a worker thread: everything expensive happens in here."""
        try:
            segments, info = model.transcribe(
                samples,
                language=language,
                # Both off on purpose: see the module docstring.
                vad_filter=False,
                condition_on_previous_text=False,
            )
            # The generator is lazy -- this loop is the transcription, and it has
            # to run on this thread rather than back on the event loop.
            spoken = " ".join(str(getattr(segment, "text", "")).strip() for segment in segments)
        except Exception as exc:
            raise SttError(
                f"offline transcription failed: {exc}",
                advice="offline transcription failed; see the log",
            ) from exc

        return Transcript(
            text=" ".join(spoken.split()),
            language=str(_reported(info, "language", "") or ""),
            duration_s=float(_reported(info, "duration", 0.0) or 0.0),
            model=self._config.local_model,
        )


def _reported(info: Any, name: str, default: Any) -> Any:
    """A field faster-whisper reports, tolerating a version that does not.

    ``TranscriptionInfo`` is a third-party shape behind an optional extra; losing
    the detected language to a renamed attribute would be a poor reason to fail a
    transcript that is otherwise perfectly good.
    """
    return getattr(info, name, default)


def _for_model(audio: Audio) -> np.ndarray:
    """Mono 16 kHz float32 in -1.0 to 1.0, which is what Whisper reads."""
    block = audio.to_mono()
    if block.sample_rate != MODEL_RATE:
        block = block.resampled(MODEL_RATE)
    return block.samples.astype(np.float32) / FULL_SCALE


def _whisper_factory(config: SttConfig) -> ModelFactory:
    """Build the model faster-whisper offers, GPU first and CPU if that fails."""

    def build() -> Any:  # pragma: no cover - needs the model files on disk
        whisper = _faster_whisper()

        def make(device: str) -> Any:
            return whisper.WhisperModel(
                config.local_model,
                device=device,
                compute_type=config.local_compute_type,
            )

        return first_working(make)

    return build


def first_working(make: Callable[[str], Any]) -> Any:
    """The GPU if it can actually transcribe, otherwise the CPU.

    A CUDA model *constructs* on a machine with an NVIDIA card and no cuBLAS, and
    then raises ``Library cublas64_12.dll is not found`` on the first audio -- which
    is a per-question failure, and for the wake word a phrase that silently never
    works. So the device is not accepted until it has transcribed the silence in
    :data:`WARM_UP`, generator drained, because that is where the error comes from.
    """
    attempts = ("auto", "cpu")
    for attempt, device in enumerate(attempts, start=1):
        try:
            model = make(device)
            # Drained, not just called: transcribe() is lazy, so an unconsumed
            # generator would forgive nothing and prove nothing.
            list(model.transcribe(WARM_UP, vad_filter=False)[0])
        except Exception as exc:
            if attempt == len(attempts):
                raise
            log.info(
                "the GPU cannot be used for offline transcription (%s); "
                "using the CPU, which is slower but identical",
                exc,
            )
        else:
            return model
    raise AssertionError("unreachable: the last attempt either returns or raises")


def _faster_whisper() -> Any:  # pragma: no cover - the import is the whole function
    try:
        import faster_whisper
    except ImportError as exc:
        raise TranscriberUnavailable(
            "offline transcription needs faster-whisper: install deskagent[wakeword]"
        ) from exc
    except OSError as exc:
        # CTranslate2 is a compiled extension: it imports and then fails when its
        # runtime is missing, which on Windows means the MSVC redistributable.
        raise TranscriberUnavailable(
            f"faster-whisper cannot load its runtime ({exc}); "
            "on Windows install the Microsoft Visual C++ redistributable"
        ) from exc
    return faster_whisper
