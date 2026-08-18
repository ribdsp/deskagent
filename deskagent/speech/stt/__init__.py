"""Transcribers, chosen by configuration rather than by import.

Everything above this package works with
:class:`~deskagent.speech.stt.base.Transcriber`, so moving a user between a cloud
endpoint and the model on their own disk is a config change.

``privacy.local_only`` is deliberately *not* re-checked here: :class:`Settings`
already refuses to load a profile that promises nothing leaves the machine while
also naming a cloud transcriber, and it says so at startup with every offending
field listed. Enforcing the same rule twice would mean one of the two eventually
disagreeing with the other, and the version that lost would be the one that
quietly uploaded a recording.

There is also no automatic fall back from cloud to local when the network is down.
The local model has to be downloaded before it can run, so offline it is usually
not there either -- and quietly moving where somebody's voice is processed is not a
decision to make on their behalf. The failure says what happened instead.
"""

from __future__ import annotations

import httpx

from deskagent.config import Settings
from deskagent.speech.stt.base import (
    SttError,
    Transcriber,
    TranscriberUnavailable,
    Transcript,
)
from deskagent.speech.stt.cloud_openai import CloudTranscriber
from deskagent.speech.stt.local_whisper import LocalTranscriber

__all__ = [
    "CloudTranscriber",
    "LocalTranscriber",
    "SttError",
    "Transcriber",
    "TranscriberUnavailable",
    "Transcript",
    "transcriber_for",
]


def transcriber_for(settings: Settings, *, client: httpx.AsyncClient | None = None) -> Transcriber:
    """The transcriber named by ``speech.stt.backend``."""
    if settings.speech.stt.backend == "local":
        return LocalTranscriber.from_settings(settings)
    return CloudTranscriber.from_settings(settings, client=client)
