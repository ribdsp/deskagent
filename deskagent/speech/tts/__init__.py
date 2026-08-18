"""Voices, chosen by configuration rather than by import.

Four backends, and only three of them speak: ``cloud`` for an OpenAI-compatible
endpoint, ``edge`` for Microsoft's free voices, ``os`` for the engine already on the
machine, and ``none`` for a run with no sound at all (a test, a headless session, or
somebody who wants the answer on screen and nowhere else).

Two of those are audio to play and one is a program that plays it itself, which is
why the shapes differ: ``cloud`` and ``edge`` are wrapped in a
:class:`~deskagent.speech.tts.pipeline.PipelineSpeaker` with an output device, while
:class:`~deskagent.speech.tts.os_native.OsSpeaker` owns the device and never touches
:class:`~deskagent.speech.player.Player` at all.

``privacy.local_only`` is deliberately *not* re-checked here: :class:`Settings`
already refuses to load a profile that promises nothing leaves the machine while
also naming a cloud voice, and it says so at startup with every offending field
listed. Enforcing the same rule twice would mean one of the two eventually
disagreeing with the other, and the version that lost would be the one that quietly
sent an answer to a server.

There is also no automatic fall back from a cloud voice to the system voice when the
network is down. A voice that changes halfway through a conversation reads as a bug,
and the failure already says what happened -- with the answer still on screen, which
is where the words were all along.
"""

from __future__ import annotations

import httpx

from deskagent.config import Settings
from deskagent.speech.player import Playback, Player
from deskagent.speech.tts.base import (
    NullSpeaker,
    Speaker,
    SpeakerUnavailable,
    Synthesizer,
    TtsError,
)
from deskagent.speech.tts.cloud_openai import CloudSynthesizer
from deskagent.speech.tts.edge import EdgeSynthesizer
from deskagent.speech.tts.os_native import OsSpeaker
from deskagent.speech.tts.pipeline import PipelineSpeaker
from deskagent.speech.tts.sentences import into_sentences, speakable

__all__ = [
    "CloudSynthesizer",
    "EdgeSynthesizer",
    "NullSpeaker",
    "OsSpeaker",
    "PipelineSpeaker",
    "Speaker",
    "SpeakerUnavailable",
    "Synthesizer",
    "TtsError",
    "into_sentences",
    "speakable",
    "speaker_for",
]


def speaker_for(
    settings: Settings,
    *,
    client: httpx.AsyncClient | None = None,
    player: Playback | None = None,
) -> Speaker:
    """The voice named by ``speech.tts.backend``.

    ``player`` is here for the session, which has one output device and more than
    one reason to use it; left out, the speaker opens its own and closes it again.
    """
    backend = settings.speech.tts.backend
    if backend == "none":
        return NullSpeaker()
    if backend == "os":
        return OsSpeaker.from_settings(settings)

    synthesizer: Synthesizer = (
        EdgeSynthesizer.from_settings(settings)
        if backend == "edge"
        else CloudSynthesizer.from_settings(settings, client=client)
    )
    return PipelineSpeaker(
        synthesizer,
        player if player is not None else Player(settings.speech),
        config=settings.speech.tts,
    )
