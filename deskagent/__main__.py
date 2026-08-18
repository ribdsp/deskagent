"""Command line entry point.

Subcommands land as phases do, and each one is a way of using the same pieces:
``config`` and ``doctor`` only read, ``demo-annotate`` draws without a model,
``ask`` runs one typed turn, and ``listen`` is the app itself -- orb, microphone
and voice -- kept running until you quit it.

Every Qt-facing or audio-facing import is inside the function that needs it, so
``deskagent config`` still works on a machine with no display, no audio device and
none of the optional extras installed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import io
import json
import os
import platform
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any

import yaml

from deskagent import __version__, paths
from deskagent.config import ConfigError, Settings, load_settings
from deskagent.logging_setup import setup_logging
from deskagent.overlay.demo import DEMO_KINDS

if TYPE_CHECKING:  # imports Qt or Pillow, so only for type checkers
    from PIL import Image

    from deskagent.app import DeskAgentApp
    from deskagent.core.agent import Agent, Answer
    from deskagent.core.events import Event, EventBus
    from deskagent.core.session import Session
    from deskagent.llm.base import LLMBackend
    from deskagent.overlay.scene import Scene
    from deskagent.speech.voice import Voice
    from deskagent.speech.wake import WakeListener, WakeMatch
    from deskagent.ui.transcript import TranscriptWindow
    from deskagent.vision.geometry import ScreenGeometry

# Optional extras, and what stops working without them.
OPTIONAL_MODULES: tuple[tuple[str, str, str], ...] = (
    ("sounddevice", "voice", "microphone capture and audio playback"),
    ("webrtcvad", "wakeword", "voice activity detection"),
    ("faster_whisper", "wakeword", "offline speech-to-text and wake word"),
    ("edge_tts", "voice", "free offline-ish text-to-speech voices"),
    ("rapidocr_onnxruntime", "ocr", "snapping annotations onto on-screen text"),
    ("comtypes", "uia", "pixel-exact Windows UI element rects"),
    ("pynput", "control", "global hotkeys and control mode"),
)


def _add_global_options(parser: argparse.ArgumentParser, *, default: Any = None) -> None:
    """The options that apply to every subcommand, wherever they are typed."""
    parser.add_argument(
        "-p",
        "--profile",
        default=default,
        help="provider profile from profiles/ (default: DESKAGENT_PROFILE or config/default.yaml)",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=default,
        help="override logging.level for this run",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deskagent",
        description="Desktop assistant that sees your screen and points at what it means.",
    )
    parser.add_argument("--version", action="version", version=f"deskagent {__version__}")
    _add_global_options(parser)

    # The same options again on every subcommand, because ``deskagent listen -p
    # mine`` is the order people type and argparse only accepts an option where it
    # was declared. ``SUPPRESS`` is what lets both orders work: with an ordinary
    # default, the subcommand would write its own ``None`` over a profile that was
    # given before it, and ``deskagent -p mine listen`` would silently lose the
    # profile and run against the default provider.
    shared = argparse.ArgumentParser(add_help=False)
    _add_global_options(shared, default=argparse.SUPPRESS)

    sub = parser.add_subparsers(dest="command")

    config_cmd = sub.add_parser(
        "config", help="print the effective configuration", parents=[shared]
    )
    config_cmd.add_argument("--json", action="store_true", help="emit JSON instead of YAML")
    config_cmd.add_argument("--section", help="print only one section, e.g. provider")

    sub.add_parser("doctor", help="check dependencies and platform support", parents=[shared])

    demo = sub.add_parser(
        "demo-annotate",
        parents=[shared],
        help="draw every annotation shape on your screen and keep it there for a moment",
        description=(
            "Draws the annotation shapes at known fractions of the screen. Use "
            "--shape calibrate to have each mark labelled with the physical pixel "
            "it should land on, which is how the DPI claim is checked."
        ),
    )
    demo.add_argument("--shape", default="all", choices=DEMO_KINDS, help="which demo to draw")
    demo.add_argument(
        "--screen",
        type=int,
        default=None,
        help="monitor index to draw on (default: the primary one)",
    )
    demo.add_argument(
        "--seconds",
        type=float,
        default=8.0,
        help="how long the annotation stays on screen (default: 8)",
    )
    demo.add_argument(
        "--verify-capture",
        action="store_true",
        help="also screenshot the screen and report whether the overlay leaked into it",
    )

    ask = sub.add_parser(
        "ask",
        parents=[shared],
        help="ask one question about what is on your screen, in text",
        description=(
            "One turn, typed instead of spoken: deskagent looks at your desktop, "
            "answers in the terminal, and draws on screen if the answer points at "
            "something. Add --speak to hear it, or use `deskagent listen` to talk."
        ),
    )
    ask.add_argument(
        "question",
        nargs="+",
        help="what to ask, e.g. deskagent ask what am I looking at",
    )
    ask.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="how long any annotation stays on screen (default: overlay.default_ttl_ms)",
    )
    ask.add_argument("--json", action="store_true", help="emit the answer and its cost as JSON")
    ask.add_argument(
        "--window",
        action="store_true",
        help="also open the transcript window, and keep running until you close it",
    )
    ask.add_argument(
        "--speak",
        action="store_true",
        help="read the answer out loud with the configured voice (speech.tts.backend)",
    )

    listen = sub.add_parser(
        "listen",
        parents=[shared],
        help="run in the tray: say the wake phrase or hold the orb, and be answered out loud",
        description=(
            'The session. Say the wake phrase -- "hey deskagent" unless you have '
            "changed it -- or hold the orb, which sits on top of your other windows. "
            "deskagent looks at your screen, answers out loud and draws on it. "
            "Talking again while it is speaking interrupts the answer. Right-click "
            "the orb or the tray icon to quit."
        ),
    )
    listen.add_argument(
        "--window",
        action="store_true",
        help="also open the transcript window, so answers can be read as well as heard",
    )
    listen.add_argument("--quiet", action="store_true", help="do not echo the turn to the terminal")
    listen.add_argument(
        "--no-wake",
        action="store_true",
        help="do not listen for the wake phrase; the orb is then the only way to start a turn",
    )

    return parser


def _make_output_printable() -> None:
    """Never lose a command to a character the console cannot encode.

    Window titles and model answers are arbitrary Unicode -- a Spotify track name,
    an emoji in a browser tab -- and on Windows a *redirected* stdout uses cp1252,
    where printing one raises ``UnicodeEncodeError``. A replacement character is a
    fair price; a traceback in the middle of ``doctor`` is not.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if args.log_level:
        overrides["logging"] = {"level": args.log_level}
    return overrides


def _cmd_config(args: argparse.Namespace, settings: Settings) -> int:
    data: Any = settings.model_dump(mode="json")
    if args.section:
        if args.section not in data:
            print(
                f"unknown section {args.section!r}. Available: {', '.join(sorted(data))}",
                file=sys.stderr,
            )
            return 2
        data = data[args.section]

    if args.json:
        print(json.dumps(data, indent=2, sort_keys=False))
    else:
        print(yaml.safe_dump(data, sort_keys=False, allow_unicode=True).rstrip())

    key = settings.provider.api_key()
    state = "set" if key else "MISSING"
    print(
        f"\n# {settings.provider.api_key_env}: {state}  (config dir: {paths.config_dir()})",
        file=sys.stderr,
    )
    return 0


def _cmd_doctor(settings: Settings) -> int:
    print(f"deskagent {__version__}")
    print(f"python     {platform.python_version()} ({sys.executable})")
    print(f"platform   {platform.system()} {platform.release()} / {platform.machine()}")
    print(f"config dir {paths.config_dir()}")
    print(f"data dir   {paths.data_dir()}")
    print(f"profile    {settings.profile or '(none)'}")
    print(f"provider   {settings.provider.kind} -> {settings.provider.base_url}")

    key = settings.provider.api_key()
    if key:
        print(f"api key    set via {settings.provider.api_key_env}")
    elif settings.provider.is_local:
        print(f"api key    not set ({settings.provider.api_key_env}) - fine for a local endpoint")
    else:
        print(
            f"api key    MISSING: set {settings.provider.api_key_env} in your environment or .env"
        )

    print("\noptional extras")
    missing: dict[str, list[str]] = {}
    for module, extra, purpose in OPTIONAL_MODULES:
        present = importlib.util.find_spec(module) is not None
        mark = "ok     " if present else "missing"
        print(f"  {mark} {module:<22} [{extra}] {purpose}")
        if not present:
            missing.setdefault(extra, []).append(module)

    if missing:
        extras = ",".join(sorted(missing))
        print(f'\ninstall what you need with:  pip install -e ".[{extras}]"')

    _print_platform_report()

    if sys.platform.startswith("linux") and _is_wayland():
        print(
            "\nwayland detected: overlays cannot stay on top and there is no API for the\n"
            "active window. deskagent degrades to a normal window here; X11 is supported."
        )
    return 0


def _print_platform_report() -> None:
    """What this OS lets deskagent do, and proof that window listing works.

    The window list is the one capability whose failure is silent: an empty list
    is a legitimate answer on Wayland, so without printing it here there is no
    way to tell "this platform will not tell me" apart from a broken backend.
    """
    from dataclasses import fields

    from deskagent.platformx import backend
    from deskagent.platformx.base import CAPABILITY_LABELS

    platform_backend = backend()
    capabilities = platform_backend.capabilities()

    print(f"\nplatform backend: {platform_backend.name}")
    for entry in fields(capabilities):
        label = CAPABILITY_LABELS.get(entry.name)
        if label is None:  # notes, or a capability added without a label
            continue
        mark = "yes" if getattr(capabilities, entry.name) else "no "
        print(f"  {mark} {label}")
    for note in capabilities.notes:
        print(f"  note: {note}")

    windows = platform_backend.list_windows(limit=5)
    print(f"\nopen windows deskagent would tell the model about: {len(windows)}")
    for window in windows:
        marks = "*" if window.is_active else ("-" if window.is_minimised else " ")
        print(f"  {marks} {window.process or '?':<20} {window.title}")
    if windows:
        print("  (* focused, - minimised)")
    else:
        print("  none listed: this platform has no window API, so answers cost a screenshot")


def _is_wayland() -> bool:
    return "wayland" in os.environ.get("XDG_SESSION_TYPE", "").lower() or bool(
        os.environ.get("WAYLAND_DISPLAY")
    )


def _cmd_demo_annotate(args: argparse.Namespace, settings: Settings) -> int:
    """Draw the demo shapes for real, on this desktop, at this scale factor."""
    # Imported here so `config` and `doctor` stay usable without a display.
    from PySide6.QtCore import QTimer

    from deskagent.app import DeskAgentApp, create_qt_app, prepare_process
    from deskagent.overlay.demo import demo_shapes
    from deskagent.overlay.scene import NormResolver, build_scene
    from deskagent.vision.geometry import CaptureGeometry

    prepare_process()
    qt_app = create_qt_app()
    agent = DeskAgentApp(settings, app=qt_app)

    desktop = agent.desktop
    try:
        screen = desktop.primary if args.screen is None else desktop.screen_at(args.screen)
    except (IndexError, KeyError, ValueError) as exc:
        print(f"deskagent: {exc}", file=sys.stderr)
        return 2

    # A 1:1 geometry: the demo's fractions address this screen exactly the way a
    # capture of it would, without a downscale in between to explain away errors.
    source = screen.physical.rounded()
    geometry = CaptureGeometry(
        source=source,
        image_width=int(source.width),
        image_height=int(source.height),
        monitor_index=screen.index,
    )

    ttl_ms = max(250, min(600_000, int(args.seconds * 1000)))
    shapes = demo_shapes(args.shape, geometry=geometry)
    scene = build_scene(
        shapes,
        resolver=NormResolver(geometry),
        desktop=desktop,
        default_ttl_ms=ttl_ms,
    )
    if scene.is_empty:
        print("deskagent: nothing could be resolved, so nothing was drawn", file=sys.stderr)
        return 1

    agent.start()
    agent.show_scene(scene)
    _print_demo_report(agent, screen, scene, args.shape)

    if args.verify_capture:
        QTimer.singleShot(700, lambda: _report_capture_leak(agent, screen, scene))
    QTimer.singleShot(ttl_ms + 600, agent.quit)
    return int(qt_app.exec())


def _print_demo_report(
    agent: DeskAgentApp, screen: ScreenGeometry, scene: Scene, kind: str
) -> None:
    physical = screen.physical
    logical = screen.logical
    print(f"deskagent demo-annotate --shape {kind}")
    print(
        f"screen {screen.index} {screen.name or '(unnamed)'}: "
        f"physical {physical.as_int_tuple()}  logical {logical.as_int_tuple()}  "
        f"scale {screen.device_pixel_ratio:g}x"
    )
    print(f"{scene.item_count} shape(s) across {len(agent.desktop.screens)} overlay window(s)")
    print(
        "overlay is "
        + (
            "hidden from screenshots by the OS"
            if agent.overlay.excluded_from_capture
            else "visible to screenshots, so it hides itself during captures"
        )
    )
    for reason in scene.unresolved:
        print(f"  not drawn: {reason}")
    print("\ncheck, while it is up:")
    print("  - the marks sit on the fractions of the screen they name")
    print("  - clicks go through to the window underneath")
    print("  - a screenshot from another app does not contain the annotations")


def _accent_fraction(image: Image.Image, colours: Sequence[str], *, tolerance: int = 30) -> float:
    """Fraction of pixels within ``tolerance`` of any of deskagent's accent colours.

    Comparing whole screenshots does not work on a live desktop: a blinking cursor
    or a clock ticking over moves that number more than the annotations do. The
    accent colours belong to deskagent alone, so counting them answers the only
    question that matters -- are our own marks in this picture?
    """
    from PIL import Image as PilImage
    from PIL import ImageChops

    rgb = image.convert("RGB")
    total = rgb.width * rgb.height
    if not total:  # pragma: no cover - a zero-sized capture cannot happen
        return 0.0
    hits = 0
    for colour in colours:
        solid = PilImage.new("RGB", rgb.size, colour)
        channels = ImageChops.difference(rgb, solid).split()
        worst = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2])
        hits += worst.point(lambda value: 255 if value <= tolerance else 0).histogram()[255]
    return hits / total


def _report_capture_leak(agent: DeskAgentApp, screen: ScreenGeometry, scene: Scene) -> None:
    """Screenshot the annotated screen and say whether the overlay got into it."""
    palette = agent.theme.palette
    colours = (palette.signal, palette.speak, palette.warn)

    naive = agent.capturer.capture_screen(screen.index, label="overlay showing")
    protected = agent.capture_screen(screen.index, label="deskagent's own capture path")

    agent.clear_overlay()
    agent.app.processEvents()
    time.sleep(0.2)
    baseline = agent.capturer.capture_screen(screen.index, label="overlay cleared")

    floor = _accent_fraction(baseline.image, colours)
    naive_share = _accent_fraction(naive.image, colours)
    protected_share = _accent_fraction(protected.image, colours)

    print("\ncapture check: how much of the screenshot is deskagent's accent colours")
    print(f"  no overlay at all (the floor)  : {floor * 100:.4f}%")
    print(f"  a naive screenshot             : {naive_share * 100:.4f}%")
    print(f"  deskagent's own capture path   : {protected_share * 100:.4f}%")

    margin = 0.0005  # 0.05% of the screen is far less than one annotation
    if protected_share - floor <= margin:
        print("  -> the model never sees deskagent's annotations. This is the one that matters.")
    else:
        print("  -> WARNING: the annotations are leaking into deskagent's own captures.")
    if naive_share - floor <= margin:
        print("  -> other applications cannot screenshot the overlay either (OS exclusion).")
    else:
        print("  -> other applications can screenshot the overlay; only deskagent's path hides it.")

    agent.show_scene(scene)


# ---------------------------------------------------------------------------
# ask and listen
# ---------------------------------------------------------------------------
def _assemble(settings: Settings) -> tuple[DeskAgentApp, Agent, LLMBackend]:
    """The provider, the desktop and the agent that joins them.

    Raises :class:`ConfigError` or :class:`NotImplementedError` for a profile that
    cannot work, and does so *before* Qt exists where it can: a misconfigured
    provider should print one line, not flash a window first.
    """
    from deskagent.app import DeskAgentApp, create_qt_app, prepare_process
    from deskagent.core.agent import Agent
    from deskagent.host import DesktopHost
    from deskagent.llm import backend_for
    from deskagent.platformx import backend

    llm = backend_for(settings)

    prepare_process()
    app = DeskAgentApp(settings, app=create_qt_app())
    platform_backend = backend()
    agent = Agent(
        llm,
        DesktopHost(app, platform_backend),
        settings,
        ui_tree=platform_backend.capabilities().ui_tree,
    )
    return app, agent, llm


def _cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    """One text turn against the real desktop and the configured provider.

    Qt and asyncio both want to own the thread; ``qasync`` gives the Qt event loop
    an asyncio interface, so the agent's ``await`` and the overlay's repaint take
    turns instead of blocking each other. The orb and tray are deliberately not
    shown -- this is a command, not a session -- and the overlay windows show
    themselves when a scene arrives, so nothing else is needed to see the ink.
    """
    import qasync

    from deskagent.core.events import EventBus
    from deskagent.core.session import Session

    question = " ".join(args.question).strip()
    if not question:
        print("deskagent: ask what?", file=sys.stderr)
        return 2

    try:
        app, agent, llm = _assemble(settings)
    except (ConfigError, NotImplementedError) as exc:
        print(f"deskagent: {exc}", file=sys.stderr)
        return 2

    voice = _voice(settings) if args.speak else None
    bus = EventBus()
    session = Session(agent, bus, voice=voice)
    window = _transcript_window(app, bus) if args.window else None
    if not args.json:
        bus.subscribe(_print_event)

    loop = qasync.QEventLoop(app.app)
    asyncio.set_event_loop(loop)
    with loop:
        return loop.run_until_complete(
            _run_one_turn(app, session, llm, question, args=args, window=window, voice=voice)
        )


def _cmd_listen(args: argparse.Namespace, settings: Settings) -> int:
    """The session: orb, tray, microphone, and answers out loud.

    Unlike ``ask`` this keeps running, so everything it opens has to be closed on
    the way out -- the audio device most of all, since a stream left open holds the
    microphone indicator on and can keep other apps off the device.
    """
    import qasync

    from deskagent.core.events import EventBus
    from deskagent.core.session import Session

    if not settings.ui.orb.enabled:
        print(
            "deskagent: ui.orb.enabled is false, so there would be no way to start a\n"
            "question. Enable the orb in your config to use `listen`.",
            file=sys.stderr,
        )
        return 2

    try:
        app, agent, llm = _assemble(settings)
    except (ConfigError, NotImplementedError) as exc:
        print(f"deskagent: {exc}", file=sys.stderr)
        return 2

    voice = _voice(settings)
    bus = EventBus()
    session = Session(agent, bus, voice=voice, barge_in=settings.speech.tts.barge_in)
    app.attach_session(session)
    wake = None if args.no_wake else _wake(settings, session)
    if args.window:
        _transcript_window(app, bus)
    if not args.quiet:
        bus.subscribe(_print_event)

    loop = qasync.QEventLoop(app.app)
    asyncio.set_event_loop(loop)
    with loop:
        try:
            return loop.run_until_complete(_serve(app, session, llm, voice, wake=wake))
        except KeyboardInterrupt:
            # Ctrl-C in the terminal that started it. Qt only notices between
            # events, so this is a courtesy path, not the documented way out.
            print()
            return 130


def _voice(settings: Settings) -> Voice:
    """The configured microphone, transcriber and speaker, as one object.

    Imported here rather than at the top of the module because it pulls in
    PortAudio: ``deskagent config`` must keep working on a machine with no audio
    device and no ``voice`` extra installed.
    """
    from deskagent.speech.voice import Voice

    return Voice.from_settings(settings)


def _wake(settings: Settings, session: Session) -> WakeListener | None:
    """The wake phrase listener, or ``None`` if it is off or cannot work here.

    Says so on the way past rather than failing later: the wake word needs the
    offline model, and a phrase that silently never works is the worst version of
    this feature. Push-to-talk does not need the model, so a missing extra is a
    warning and not an error.
    """
    if not settings.wake.enabled:
        return None
    if importlib.util.find_spec("faster_whisper") is None:
        print(
            "deskagent: the wake phrase needs the offline speech model:\n"
            "    pip install deskagent[wakeword]\n"
            "Holding the orb still works.",
            file=sys.stderr,
        )
        return None

    from deskagent.speech.wake import WakeListener

    # The room is transcribed locally whatever speech.stt.backend says; see
    # deskagent/speech/wake.py. is_speaking is what stops deskagent waking itself.
    return WakeListener.from_settings(settings, is_speaking=lambda: session.is_speaking)


def _woken(session: Session, app: DeskAgentApp) -> Callable[[WakeMatch], Awaitable[None]]:
    """What the phrase does: answer what followed it, or listen for the question.

    "hey deskagent, what does this do?" is one breath, so the second half of it is
    the question and asking for it again would be a worse app. A phrase said on its
    own opens the microphone instead, with the level on the orb standing in for the
    button nobody is holding.
    """

    async def turn(match: WakeMatch) -> None:
        if match.question:
            await session.ask(match.question, from_voice=True)
        else:
            await session.listen(on_level=app.show_level)

    return turn


async def _serve(
    app: DeskAgentApp,
    session: Session,
    llm: LLMBackend,
    voice: Voice,
    *,
    wake: WakeListener | None = None,
) -> int:
    """Show the orb and wait to be quit, then let go of the device."""
    closing = asyncio.Event()
    app.on_quit(closing.set)
    app.start()
    print(f"deskagent is ready: {voice.transcriber} ears, {voice.speaker} voice.")
    if wake is not None:
        print(f"Say {wake.phrases}, or hold the orb and talk.")
    else:
        print("Hold the orb and talk; let go when you are done.")
    print("Right-click the orb to quit.")

    listening = asyncio.ensure_future(wake.run(_woken(session, app))) if wake is not None else None
    try:
        await closing.wait()
        return 0
    finally:
        if wake is not None and listening is not None:
            # Cancelled rather than only asked to stop: it is usually parked on a
            # frame from the device, and quitting should not wait for the room to
            # make a noise. aclose() is what actually hands the microphone back.
            wake.stop()
            listening.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await listening
            await wake.aclose()
        session.interrupt()
        await voice.aclose()
        await llm.aclose()
        app.clear_overlay()


async def _run_one_turn(
    app: DeskAgentApp,
    session: Session,
    llm: LLMBackend,
    question: str,
    *,
    args: argparse.Namespace,
    window: TranscriptWindow | None,
    voice: Voice | None = None,
) -> int:
    """Ask, report, leave the annotation up for a moment, then tidy up."""
    try:
        answer = await session.ask(question)
        if args.json:
            print(json.dumps(_answer_record(question, answer), indent=2))
        if answer is None:
            return 1
        await _linger(app, answer, seconds=args.seconds, window=window)
        return 0
    finally:
        # The overlay outlives the loop otherwise, and on Windows an unclosed
        # httpx client prints a warning from the garbage collector.
        app.clear_overlay()
        if voice is not None:
            await voice.aclose()
        await llm.aclose()


async def _linger(
    app: DeskAgentApp,
    answer: Answer,
    *,
    seconds: float | None,
    window: TranscriptWindow | None,
) -> None:
    """Keep the process alive while the user looks at what was drawn."""
    if window is not None:
        # Polled rather than signalled: QWidget has no "closed" signal, and
        # WA_DeleteOnClose would leave this holding a dangling reference.
        while window.isVisible():
            await asyncio.sleep(0.1)
        return
    if not answer.shapes_drawn:
        return
    default = app.settings.overlay.default_ttl_ms / 1000
    await asyncio.sleep(max(0.0, seconds if seconds is not None else default))


def _transcript_window(app: DeskAgentApp, bus: EventBus) -> TranscriptWindow:
    from deskagent.ui.transcript import TranscriptWindow

    window = TranscriptWindow(theme=app.theme, max_lines=app.settings.ui.transcript.max_lines)
    bus.subscribe(window.listen)
    window.show()
    return window


def _print_event(event: Event) -> None:
    """The CLI's ear on the bus, so it reports through the same path the GUI does."""
    from deskagent.core.events import Answered, Asked, Failed

    if isinstance(event, Asked):
        print(f"you > {event.question}")
    elif isinstance(event, Answered):
        print(f"\n{event.answer.text}\n")
        print(f"  {_cost_line(event.answer)}", file=sys.stderr)
    elif isinstance(event, Failed):
        print(f"deskagent: {event.spoken}", file=sys.stderr)
        if event.detail and event.detail != event.spoken:
            print(f"  ({event.detail})", file=sys.stderr)


def _cost_line(answer: Answer) -> str:
    return (
        f"{answer.captures_used} screenshot(s), {answer.shapes_drawn} mark(s), "
        f"{answer.usage.total} token(s)"
        f"{', tool budget spent' if answer.ran_out_of_tools else ''}"
        f"{f' [{answer.model}]' if answer.model else ''}"
    )


def _answer_record(question: str, answer: Answer | None) -> dict[str, Any]:
    if answer is None:
        return {"question": question, "answered": False}
    return {
        "question": question,
        "answered": True,
        "text": answer.text,
        "toolsCalled": list(answer.tools_called),
        "capturesUsed": answer.captures_used,
        "shapesDrawn": answer.shapes_drawn,
        "ranOutOfTools": answer.ran_out_of_tools,
        "model": answer.model,
        "usage": {
            "inputTokens": answer.usage.input_tokens,
            "outputTokens": answer.usage.output_tokens,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    _make_output_printable()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        settings = load_settings(args.profile, cli_overrides=_cli_overrides(args))
    except ConfigError as exc:
        print(f"deskagent: {exc}", file=sys.stderr)
        return 2

    # `config` writes machine-readable output to stdout, so keep logs off the file.
    setup_logging(settings, to_file=args.command != "config")

    if args.command == "config":
        return _cmd_config(args, settings)
    if args.command == "doctor":
        return _cmd_doctor(settings)
    if args.command == "demo-annotate":
        return _cmd_demo_annotate(args, settings)
    if args.command == "ask":
        return _cmd_ask(args, settings)
    if args.command == "listen":
        return _cmd_listen(args, settings)

    parser.error(f"unknown command {args.command!r}")
    return 2  # pragma: no cover - parser.error exits


if __name__ == "__main__":
    raise SystemExit(main())
