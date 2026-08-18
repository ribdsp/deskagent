"""The voice the machine already has: no key, no download, no network.

This is what ``privacy.local_only`` leaves you with, and what answers when the
provider is unreachable -- so it has to work on a laptop with nothing installed but
deskagent. Every desktop already ships a speech engine: SAPI behind
``System.Speech`` on Windows, ``say`` on macOS, ``espeak-ng`` or
``speech-dispatcher`` on Linux.

Those engines are asked to speak, not to hand back samples, so this module is a
:class:`~deskagent.speech.tts.base.Speaker` rather than a
:class:`~deskagent.speech.tts.base.Synthesizer`: there is no audio to split, no
sentence to prefetch and no device to open. Three consequences are deliberate.

*One process per answer, not per sentence.* Sentence pipelining exists to hide
synthesis latency, and there is none to hide here -- the engine starts talking
immediately. Spawning per sentence would only add process startup to every full
stop, which on Windows is the slowest part by far.

*The text goes in on stdin, never on the command line.* An answer contains quotes,
newlines and whatever the model wrote; putting that in a shell command is a quoting
bug at best. Nothing here goes through a shell, and the Windows helper reads stdin
as raw UTF-8 bytes rather than trusting the console code page, which is what turns
a curly quote into two pieces of noise.

*Barge-in kills the process.* The engine owns the audio device, so this is the only
way to stop it mid-word -- and it stops it completely, with no buffer left to play
out.

``speech.tts.voice`` is ignored here. It names a cloud voice (``alloy`` by
default), and handing that to ``say -v`` or ``SelectVoice`` fails outright rather
than falling back, which would turn a cosmetic mismatch into total silence.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import subprocess
import sys
from collections.abc import Awaitable, Callable, Iterator
from typing import Any, Final, Protocol, cast

from deskagent.config import Settings, TtsConfig
from deskagent.speech.tts.base import SpeakerUnavailable, TtsError
from deskagent.speech.tts.sentences import speakable

__all__ = ["OsSpeaker", "voice_commands"]

log = logging.getLogger(__name__)

# Roughly a natural speaking pace, and what "speed: 1.0" means for the engines
# that take words per minute.
BASE_WPM: Final = 180
MIN_WPM: Final = 80
MAX_WPM: Final = 450
# SAPI takes -10 to 10, where each step is roughly a 40% change in pace.
SAPI_STEPS_PER_DOUBLING: Final = 5
# speech-dispatcher takes -100 to 100.
SPD_RANGE: Final = 100

# What the Windows helper runs. No double quotes anywhere on purpose: this string
# becomes one argv entry, and Windows argument quoting is the kind of detail that
# works until somebody's answer contains a quotation mark. Reading stdin as bytes
# and decoding UTF-8 explicitly avoids the console code page entirely.
POWERSHELL_SCRIPT: Final = (
    "Add-Type -AssemblyName System.Speech; "
    "$in = [Console]::OpenStandardInput(); "
    "$ms = New-Object System.IO.MemoryStream; "
    "$in.CopyTo($ms); "
    "$text = [System.Text.Encoding]::UTF8.GetString($ms.ToArray()); "
    "$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$voice.Rate = {rate}; "
    "$voice.Speak($text)"
)


class Process(Protocol):
    """The part of ``asyncio.subprocess.Process`` this module uses."""

    stdin: Any
    returncode: int | None

    async def wait(self) -> int: ...
    def kill(self) -> None: ...


# Called as ``spawn(*argv, stdin=..., stdout=..., stderr=...)``.
Spawn = Callable[..., Awaitable[Process]]


def voice_commands(
    config: TtsConfig, *, platform: str = sys.platform
) -> tuple[tuple[str, ...], ...]:
    """The engines to try on this platform, best first.

    A tuple of argv tuples rather than one command, because "the system voice" is
    three different programs and, on Linux, whichever of them the distribution
    happened to package.
    """
    if platform.startswith("win"):
        script = POWERSHELL_SCRIPT.format(rate=_sapi_rate(config.speed))
        arguments = ("-NoProfile", "-NonInteractive", "-Command", script)
        # Windows PowerShell first: it is on every Windows install. pwsh is the
        # cross-platform one and is only there if somebody installed it.
        return (("powershell", *arguments), ("pwsh", *arguments))
    if platform == "darwin":
        # say reads standard input when given no words to speak.
        return (("say", "-r", str(_words_per_minute(config.speed))),)
    speed = str(_words_per_minute(config.speed))
    return (
        ("espeak-ng", "--stdin", "-s", speed),
        ("espeak", "--stdin", "-s", speed),
        # -w waits until it has finished, -e reads the text from stdin.
        ("spd-say", "-w", "-e", "-r", str(_spd_rate(config.speed))),
    )


class OsSpeaker:
    """The system speech engine, driven as a subprocess fed on stdin."""

    name = "os"

    def __init__(
        self,
        config: TtsConfig | None = None,
        *,
        spawn: Spawn | None = None,
        platform: str = sys.platform,
    ) -> None:
        self._config = config if config is not None else TtsConfig()
        self._spawn: Spawn = spawn if spawn is not None else _subprocess_spawn
        self._platform = platform
        self._commands = voice_commands(self._config, platform=platform)
        # The engine that worked, tried first next time so a missing espeak is
        # only discovered once per session rather than once per answer.
        self._working: tuple[str, ...] | None = None
        self._process: Process | None = None
        self._stopped = False

    @classmethod
    def from_settings(cls, settings: Settings) -> OsSpeaker:
        return cls(settings.speech.tts)

    @property
    def is_speaking(self) -> bool:
        return self._process is not None

    @property
    def engine(self) -> str:
        """Which program is doing the talking, once one has been found."""
        return self._working[0] if self._working else ""

    async def say(self, text: str) -> bool:
        """Speak the whole answer, returning ``False`` if it was cut short."""
        spoken = speakable(text)
        if not spoken:
            return True

        self._stopped = False
        process, argv = await self._start()
        self._process = process
        try:
            await _feed(process, spoken)
            code = await process.wait()
        finally:
            self._process = None

        if self._stopped:
            return False
        if code != 0:
            raise TtsError(
                f"the system voice ({argv[0]}) stopped with exit code {code}",
                advice="the system voice failed; the answer is on screen",
            )
        return True

    def stop(self) -> None:
        """Kill the engine, which is the only way to interrupt one."""
        self._stopped = True
        process = self._process
        if process is None:
            return
        with contextlib.suppress(OSError, ProcessLookupError):
            process.kill()

    async def aclose(self) -> None:
        """Stop anything still talking; there is nothing else to release."""
        self.stop()

    async def _start(self) -> tuple[Process, tuple[str, ...]]:
        """Spawn the first engine that exists, remembering which one that was."""
        problems: list[str] = []
        for argv in self._candidates():
            try:
                process = await self._spawn(
                    *argv,
                    stdin=subprocess.PIPE,
                    # The engines log to both streams and none of it is useful
                    # once the exit code is known.
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (OSError, NotImplementedError) as exc:
                # Not installed, not executable, or a platform with no subprocess
                # support at all. All three mean "try the next one".
                problems.append(f"{argv[0]} ({exc})")
                continue
            if self._working != argv:
                log.info("the system voice is %s", argv[0])
            self._working = argv
            return process, argv

        raise SpeakerUnavailable(
            f"no system voice on this machine: tried {', '.join(problems)}; "
            f"{_install_advice(self._platform)}"
        )

    def _candidates(self) -> Iterator[tuple[str, ...]]:
        if self._working is not None:
            yield self._working
        yield from (argv for argv in self._commands if argv != self._working)


async def _feed(process: Process, text: str) -> None:
    """Hand the answer over on stdin and close it, whatever the engine does.

    A closed pipe here is not worth reporting: it means the engine has already
    exited, and its exit code says far more about why than a BrokenPipeError.
    """
    stdin = process.stdin
    if stdin is None:  # pragma: no cover - only if stdin was not a pipe
        return
    with contextlib.suppress(OSError, ConnectionError, ValueError):
        stdin.write(text.encode("utf-8", "replace"))
        drain = getattr(stdin, "drain", None)
        if drain is not None:
            await drain()
        stdin.close()


def _words_per_minute(speed: float) -> int:
    """``speed`` as words per minute, for ``say`` and ``espeak``."""
    return max(MIN_WPM, min(MAX_WPM, round(BASE_WPM * speed)))


def _sapi_rate(speed: float) -> int:
    """``speed`` as SAPI's -10 to 10, which is roughly exponential."""
    steps = round((speed - 1.0) * SAPI_STEPS_PER_DOUBLING)
    return max(-10, min(10, steps))


def _spd_rate(speed: float) -> int:
    """``speed`` as speech-dispatcher's -100 to 100."""
    return max(-SPD_RANGE, min(SPD_RANGE, round((speed - 1.0) * 50)))


def _install_advice(platform: str) -> str:
    """What to install, in the words of the platform being spoken to."""
    if platform.startswith("win"):
        return "PowerShell with System.Speech is required for the Windows voice"
    if platform == "darwin":
        return "the say command should be part of macOS; check the PATH"
    return (
        "install a speech engine (Debian/Ubuntu: apt install espeak-ng, "
        "or apt install speech-dispatcher)"
    )


async def _subprocess_spawn(*argv: str, **options: Any) -> Process:  # pragma: no cover - real
    """``asyncio.create_subprocess_exec``, with no shell anywhere near it."""
    process = await asyncio.create_subprocess_exec(*argv, **options)
    return cast(Process, process)
