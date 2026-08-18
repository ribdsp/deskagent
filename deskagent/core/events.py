"""What happened during a turn, told to whoever is listening.

The session runs in asyncio; the orb, the transcript and the tray live in Qt.
Rather than have the session hold widgets -- which would make it untestable and
would make a hidden window a crash -- it publishes small immutable events here
and each surface subscribes.

Two things are decided in code rather than left to the listeners:

*A listener that raises does not lose the turn.* The transcript window can be
closed, the orb can be mid-repaint, a P3 speaker can find no audio device. Any of
those raising inside ``emit`` would abandon a turn the user is waiting for, so
every listener is called inside a ``try`` and its failure is logged and dropped.

*Events describe the past, never request the future.* Nothing here has a return
value or a reply, so no listener can change what the session does. That is what
keeps "the UI is listening" from quietly becoming "the UI is in charge".
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from deskagent.core.agent import Answer

__all__ = [
    "Answered",
    "Asked",
    "Event",
    "EventBus",
    "Failed",
    "Listener",
    "SessionState",
    "StateChanged",
]

log = logging.getLogger(__name__)


class SessionState(Enum):
    """What deskagent is doing, in the words the orb shows.

    Mirrors :class:`deskagent.ui.orb.OrbState` deliberately: the orb is the only
    status display most users will ever look at, so a state the orb cannot draw
    is a state the user cannot be told about.
    """

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


@dataclass(frozen=True, slots=True)
class StateChanged:
    state: SessionState
    previous: SessionState


@dataclass(frozen=True, slots=True)
class Asked:
    """A question deskagent has accepted and is about to work on."""

    question: str
    # False for typed questions; True once the microphone puts words here.
    from_voice: bool = False


@dataclass(frozen=True, slots=True)
class Answered:
    answer: Answer

    @property
    def text(self) -> str:
        return self.answer.text


@dataclass(frozen=True, slots=True)
class Failed:
    """A turn that reached the user with something missing, said in one sentence.

    Usually that means no answer -- a refused question, a provider that was down.
    It also covers an answer that arrived and could not be *spoken*, which is worth
    saying because the alternative is a voice assistant that goes quiet for no
    visible reason.

    ``detail`` is for the log and the transcript; ``spoken`` is what the user
    hears. They differ on purpose -- "HTTP 401 from api.example.com" is useless
    to a person who is holding a mouse and waiting.
    """

    spoken: str
    detail: str = ""

    @property
    def text(self) -> str:
        return self.detail or self.spoken


Event = StateChanged | Asked | Answered | Failed
Listener = Callable[[Event], None]


@dataclass(slots=True)
class EventBus:
    """Synchronous fan-out to every listener, in subscription order.

    Synchronous because the listeners are Qt widgets and Qt objects must be
    touched from the thread that owns them -- which, with qasync, is the thread
    the session already runs on. Queueing would buy nothing and would let the orb
    show "thinking" after the answer had already been spoken.
    """

    listeners: list[Listener] = field(default_factory=list)

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Register ``listener``; the returned callable unsubscribes it."""
        self.listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self.listeners:
                self.listeners.remove(listener)

        return unsubscribe

    def emit(self, event: Event) -> None:
        # A copy, so a listener that unsubscribes itself while being notified
        # does not shorten the list mid-iteration and skip the next one.
        for listener in tuple(self.listeners):
            try:
                listener(event)
            except Exception:
                log.warning("event listener failed on %r", event, exc_info=True)
