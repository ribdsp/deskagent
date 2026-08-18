"""The phrase that starts a conversation without touching anything.

Push-to-talk already works, so this exists for the moment when both your hands are
on something else -- which is most of the moments deskagent is for. You say "hey
deskagent" and the turn begins.

*No wake-word model is trained, and none is downloaded.* The pipeline is the one
already in the app: the voice detector finds an utterance, the small local Whisper
model turns it into words, and those words are matched against the phrases in your
config. The cost is that a phrase is only recognised as well as Whisper hears it;
the benefit is the thing the alternatives cannot do -- **you can change the phrase
to any text you like**, in your own language, from Settings, and it works on the
next utterance. Porcupine wants a paid key per phrase and openWakeWord wants a
trained model per phrase; both would make "make it say my dog's name" a support
ticket instead of a text field.

*What is heard is transcribed on this machine, never uploaded.* Everything said
near the microphone reaches this module, so a cloud transcriber here would mean
paying a provider to hear your entire day and hoping it never keeps any of it.
:meth:`WakeListener.from_settings` therefore builds a local transcriber whatever
``speech.stt.backend`` says. That backend still decides where the *question* goes,
which is a choice the user makes knowingly, once per turn.

*The text of what did not wake it is never logged.* Only a word count and the best
score, because a log file is something people paste into bug reports.

*The device is handed back before the question is answered.* The listener closes
the microphone the moment it wakes, so the turn can open it for itself: two streams
on one device is how you get half a question in each. That sequencing is also what
keeps deskagent from waking on its own voice -- nothing is recording while the
answer is being spoken -- and ``mute_while_speaking`` plus ``cooldown_ms`` cover
the edges where an answer and the room overlap anyway.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Final

from rapidfuzz import fuzz

from deskagent.config import Settings, WakeConfig
from deskagent.speech.mic import Microphone, MicrophoneError, record
from deskagent.speech.stt.base import SttError, Transcriber, TranscriberUnavailable
from deskagent.speech.stt.local_whisper import LocalTranscriber
from deskagent.speech.vad import Utterance

__all__ = [
    "MAX_LEAD_WORDS",
    "WINDOW_SLACK",
    "WakeListener",
    "WakeMatch",
    "find_phrase",
]

log = logging.getLogger(__name__)

# Words, in any script, without the punctuation a transcriber sprinkles in. "Hey,
# DeskAgent!" and "hey deskagent" have to score the same or the phrase would only
# work when Whisper felt uncommitted about commas.
WORD: Final = re.compile(r"\w+")

# How far into an utterance the phrase may begin. A wake phrase is said *first*;
# scoring the whole string would let any sentence that merely mentions deskagent
# start a conversation. Three words of room covers the "erm," and "so," that
# Whisper likes to prepend.
#
# The bound is soft on purpose, because it cannot be made exact: two filler words
# before the phrase and two words of a sentence before the phrase are the same
# shape to a word window. So "the other day i said hey deskagent to a friend"
# scores 46% and is ignored, while "i told him hey deskagent is useful" scores 87%
# and is not. Being talked *about* is much rarer than being talked *to*, and one
# spurious turn costs a cooldown and one screenshot -- whereas tightening this
# until that sentence failed would also fail "hey the skagent", which is what
# Whisper actually hears about one time in ten.
MAX_LEAD_WORDS: Final = 3

# Words either side of the phrase length to try as a window. One is enough for the
# mistake that actually happens: a transcriber splitting or joining the name, so
# "hey deskagent" arrives as "hey desk agent".
WINDOW_SLACK: Final = 1


@dataclass(frozen=True, slots=True)
class WakeMatch:
    """How close the best thing heard came to a wake phrase.

    Returned for a miss as well as a hit, because the near-misses are what a user
    debugging their own phrase needs to see: "best 79%" says raise the tolerance or
    pick a phrase Whisper can spell, while nothing at all says only "it ignored me".
    """

    phrase: str = ""
    score: float = 0.0
    question: str = ""

    @property
    def woke(self) -> bool:
        """Whether this cleared ``wake.min_score`` and should start a turn."""
        return bool(self.phrase)


def find_phrase(
    heard: str,
    phrases: Sequence[str],
    *,
    min_score: int = 82,
) -> WakeMatch:
    """Look for any of ``phrases`` at the start of ``heard``.

    Scored on a window of words rather than the whole string, which is what makes
    the difference between hearing the phrase and hearing something like it. On the
    real cases: "hey desk agent" scores 96 against "hey deskagent" and wakes it,
    while "hey desk lamp" scores 76 and does not -- whereas scoring the whole
    string with ``partial_ratio`` puts the lamp at 82, which is the default
    tolerance, and ``token_set_ratio`` puts the genuine mishearing at 67.

    Anything said after the phrase comes back as :attr:`WakeMatch.question`, with
    its original spelling and punctuation, because "hey deskagent, what does this
    do?" is one breath and asking the user to say the second half again would be a
    worse app.
    """
    spans = [match.span() for match in WORD.finditer(heard)]
    if not spans:
        return WakeMatch()
    words = [heard[start:end].lower() for start, end in spans]

    best = WakeMatch()
    for phrase in phrases:
        wanted = WORD.findall(phrase.lower())
        if not wanted:
            continue
        target = " ".join(wanted)
        sizes = range(max(1, len(wanted) - WINDOW_SLACK), len(wanted) + WINDOW_SLACK + 1)
        for start in range(min(len(words), MAX_LEAD_WORDS)):
            for size in sizes:
                end = start + size
                if end > len(words):
                    break
                score = fuzz.ratio(" ".join(words[start:end]), target)
                if score <= best.score:
                    continue
                if score < min_score:
                    # Kept for the log, without the phrase: a score is not a wake.
                    best = WakeMatch(score=score)
                    continue
                # From the first word of the remainder, so the question never
                # begins with the comma that followed the phrase.
                asked = heard[spans[end][0] :].strip() if end < len(words) else ""
                best = WakeMatch(phrase=phrase, score=score, question=asked)
    return best


class WakeListener:
    """Keeps one ear on the room and calls back when the phrase is said.

    Fed by its own :class:`~deskagent.speech.mic.Microphone` rather than by the
    session's: it holds the device only between turns, and hands it over by closing
    it. The transcriber is injected so the matching can be tested against words
    instead of against a Whisper model.
    """

    def __init__(
        self,
        microphone: Microphone,
        transcriber: Transcriber,
        config: WakeConfig | None = None,
        *,
        is_speaking: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._microphone = microphone
        self._transcriber = transcriber
        self._config = config if config is not None else WakeConfig()
        self._is_speaking = is_speaking
        # Injected so the cooldown can be tested without sleeping through it.
        self._clock = clock
        self._stop = asyncio.Event()
        self._woke_at: float | None = None
        # Counted rather than logged per utterance: these are the numbers that
        # explain "it never hears me" and "it keeps waking up on the radio".
        self.transcribed = 0
        self.ignored = 0
        self.woke = 0

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        is_speaking: Callable[[], bool] | None = None,
        transcriber: Transcriber | None = None,
    ) -> WakeListener:
        """The configured phrases, listened for with a *local* transcriber.

        ``transcriber`` is for a caller that already has a local model loaded and
        would rather not pay for a second copy in memory. Passing a cloud one is
        possible and is a bad idea: see the module docstring.
        """
        return cls(
            Microphone(settings.speech),
            transcriber if transcriber is not None else LocalTranscriber(settings.speech.stt),
            settings.wake,
            is_speaking=is_speaking,
        )

    @property
    def phrases(self) -> str:
        """The phrases, for a banner: ``"hey deskagent" or "hai deskagent"``."""
        return " or ".join(f'"{phrase}"' for phrase in self._config.phrases)

    @property
    def transcriber(self) -> str:
        """Which backend is hearing the room. Should always be ``"local"``."""
        return self._transcriber.name

    @property
    def is_running(self) -> bool:
        return self._microphone.is_open

    async def run(self, on_wake: Callable[[WakeMatch], Awaitable[object]]) -> None:
        """Listen until :meth:`stop`, calling ``on_wake`` for each phrase heard.

        ``on_wake`` is awaited with the microphone closed, which is what lets it be
        a whole turn -- record, think, answer out loud -- rather than something that
        has to finish quickly. Nothing is heard while it runs, and that is the
        point: deskagent is not listening for its own answer.
        """
        log.info("listening for %s", self.phrases)
        while not self._stop.is_set():
            try:
                match = await self._until_woken()
            except (MicrophoneError, TranscriberUnavailable) as exc:
                # Not retried: a device that will not open will not open fifty
                # times a second either, and the log would be the only thing that
                # grew. Push-to-talk still works, so say so rather than exiting.
                log.error("the wake word gave up: %s (the orb still works)", exc)
                return
            if match is None:  # stopped, or the device went away
                return
            self.woke += 1
            log.info("woken by %r at %.0f%%", match.phrase, match.score)
            try:
                await on_wake(match)
            except Exception:
                # The turn has its own way of telling the user it went wrong.
                # Losing the wake word as well would turn one bad answer into an
                # app that quietly stopped listening. A cancellation is not caught
                # here -- that is a shutdown, and it should carry through.
                log.exception("the turn started by %r failed", match.phrase)
            finally:
                # Timed from the end of the turn, not the start: the cooldown is
                # here to stop the tail of deskagent's own answer waking it again.
                self._woke_at = self._clock()

    def stop(self) -> None:
        """Stop listening. Noticed within one frame, so about 20 ms."""
        self._stop.set()

    async def aclose(self) -> None:
        """Stop, let go of the device, and drop the model it loaded."""
        self.stop()
        self._microphone.close()
        await self._transcriber.aclose()

    # -- the loop ------------------------------------------------------------
    async def _until_woken(self) -> WakeMatch | None:
        """Hold the device until the phrase is heard, then let go of it."""
        tracker = self._microphone.tracker()
        try:
            # Inside the try, so a device that fails half way through opening is
            # still closed. Otherwise the microphone indicator can be left on by
            # the one path where nothing was ever recorded.
            self._microphone.open()
            while not self._stop.is_set():
                spoken = await record(self._microphone, tracker, until=self._stop)
                if spoken is None:
                    return None
                match = await self._examine(spoken)
                if match is not None:
                    return match
            return None
        finally:
            self._microphone.close()

    async def _examine(self, spoken: Utterance) -> WakeMatch | None:
        """Transcribe one utterance, if it is worth transcribing, and match it."""
        if self._muted():
            self.ignored += 1
            log.debug("ignored %dms heard while deskagent was speaking", spoken.duration_ms)
            return None
        if self._cooling():
            self.ignored += 1
            log.debug("ignored %dms inside the wake cooldown", spoken.duration_ms)
            return None

        self.transcribed += 1
        try:
            transcript = await self._transcriber.transcribe(spoken.audio)
        except TranscriberUnavailable:
            raise  # never going to work; run() turns it into one line
        except SttError as exc:
            # One failed transcription is not a reason to stop listening: a model
            # that fails on one utterance usually manages the next.
            log.warning("could not check whether that was the phrase: %s", exc)
            return None

        match = find_phrase(
            transcript.text,
            self._config.phrases,
            min_score=self._config.min_score,
        )
        if not match.woke:
            # Deliberately without the text. Everything said in the room passes
            # through here, and this line ends up in a file.
            log.debug(
                "not the phrase: %d word(s), best %.0f%% of %d needed",
                len(transcript.text.split()),
                match.score,
                self._config.min_score,
            )
            return None
        return match

    def _muted(self) -> bool:
        """Whether deskagent is talking, and so should not be listening."""
        return (
            self._config.mute_while_speaking
            and self._is_speaking is not None
            and self._is_speaking()
        )

    def _cooling(self) -> bool:
        """Whether the last turn ended too recently to wake again."""
        if self._woke_at is None or not self._config.cooldown_ms:
            return False
        return (self._clock() - self._woke_at) * 1000.0 < self._config.cooldown_ms
