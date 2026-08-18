"""Typed configuration for deskagent.

Layering, lowest priority to highest::

    config/default.yaml  <  profiles/<name>.yaml  <  environment / .env  <  CLI

Two rules are enforced here rather than left to documentation:

* **Secrets never live in YAML.** A profile names an environment variable via
  ``provider.api_key_env``; the value is read from the environment.
* **Unknown keys are errors.** A typo in a profile fails at startup with the
  offending key named, instead of silently doing nothing.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from deskagent import paths
from deskagent.util import deep_merge, expand_env, set_in

__all__ = ["ConfigError", "Settings", "load_settings"]

ENV_PREFIX = "DESKAGENT_"

# Env names that do not follow the DESKAGENT_<SECTION>__<FIELD> pattern.
_ENV_ALIASES: dict[str, tuple[str, ...]] = {
    "BASE_URL": ("provider", "base_url"),
}

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"})


class ConfigError(RuntimeError):
    """Configuration could not be loaded or is invalid."""


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
class ProviderConfig(_Base):
    kind: Literal["openai_compat", "anthropic"] = "openai_compat"
    base_url: str = "https://api.openai.com"
    api_key_env: str = "DESKAGENT_API_KEY"
    headers: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(120.0, gt=0)
    connect_timeout_s: float = Field(10.0, gt=0)
    max_retries: int = Field(2, ge=0, le=10)

    @field_validator("base_url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {value!r}")
        return cleaned

    @property
    def host(self) -> str:
        remainder = self.base_url.split("://", 1)[1]
        authority = remainder.split("/", 1)[0]
        # Strip credentials and port, keeping bracketed IPv6 intact.
        authority = authority.rpartition("@")[2]
        if authority.startswith("["):
            return authority.partition("]")[0] + "]"
        return authority.partition(":")[0]

    @property
    def is_local(self) -> bool:
        return self.host in _LOCAL_HOSTS

    def api_key(self, env: Mapping[str, str] | None = None) -> str | None:
        """Read the key from the environment. Never stored on the model."""
        source = os.environ if env is None else env
        value = source.get(self.api_key_env, "").strip()
        return value or None


class ModelsConfig(_Base):
    vision: str = "gpt-4o"
    chat: str = "gpt-4o-mini"
    stt: str = "whisper-1"
    tts: str = "tts-1"


class AgentConfig(_Base):
    system_prompt_path: str = "config/prompts/system.md"
    max_captures_per_turn: int = Field(2, ge=1, le=8)
    max_tool_iterations: int = Field(6, ge=1, le=24)
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(900, ge=64, le=8192)
    target_answer_words: int = Field(60, ge=10, le=400)
    include_window_list: bool = True
    history_turns: int = Field(6, ge=0, le=50)


class VisionConfig(_Base):
    max_image_long_edge: int = Field(1280, ge=320, le=4096)
    image_format: Literal["png", "jpeg"] = "png"
    jpeg_quality: int = Field(80, ge=30, le=100)
    save_captures: bool = False
    capture_dir: str = "captures"


class GroundingConfig(_Base):
    snap_radius_px: int = Field(48, ge=0, le=400)
    ocr: Literal["auto", "on", "off"] = "auto"
    ui_tree: Literal["auto", "on", "off"] = "auto"
    text_match_min_score: int = Field(70, ge=0, le=100)
    fallback_to_verbal: bool = True


class OverlayConfig(_Base):
    default_ttl_ms: int = Field(9000, ge=250, le=600_000)
    max_shapes: int = Field(24, ge=1, le=200)
    exclude_from_capture: bool = True
    theme: str = "graphite"
    click_through: bool = True


class VadConfig(_Base):
    aggressiveness: int = Field(2, ge=0, le=3)
    start_ms: int = Field(200, ge=0, le=5000)
    silence_ms: int = Field(700, ge=100, le=5000)
    min_utterance_ms: int = Field(350, ge=50, le=10_000)
    max_utterance_ms: int = Field(15_000, ge=1000, le=120_000)

    @model_validator(mode="after")
    def _check_span(self) -> VadConfig:
        if self.min_utterance_ms >= self.max_utterance_ms:
            raise ValueError("speech.vad.min_utterance_ms must be below max_utterance_ms")
        return self


class SttConfig(_Base):
    backend: Literal["cloud", "local"] = "cloud"
    language: str | None = None
    local_model: str = "tiny"
    local_compute_type: str = "int8"


class TtsConfig(_Base):
    backend: Literal["cloud", "edge", "os", "none"] = "cloud"
    voice: str = "alloy"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    sentence_pipeline: bool = True
    barge_in: bool = True


class SpeechConfig(_Base):
    input_device: str | int | None = None
    output_device: str | int | None = None
    sample_rate: int = Field(16_000, ge=8000, le=48_000)
    vad: VadConfig = Field(default_factory=VadConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)


class WakeConfig(_Base):
    enabled: bool = True
    phrases: list[str] = Field(default_factory=lambda: ["hey deskagent"])
    min_score: int = Field(82, ge=50, le=100)
    cooldown_ms: int = Field(1500, ge=0, le=60_000)
    mute_while_speaking: bool = True

    @field_validator("phrases")
    @classmethod
    def _check_phrases(cls, value: list[str]) -> list[str]:
        cleaned = [phrase.strip().lower() for phrase in value if phrase.strip()]
        if not cleaned:
            raise ValueError("wake.phrases must contain at least one non-empty phrase")
        too_short = [p for p in cleaned if len(p) < 4]
        if too_short:
            raise ValueError(
                f"wake phrases must be at least 4 characters to avoid false triggers: {too_short}"
            )
        return cleaned


class HotkeyConfig(_Base):
    push_to_talk: str = "ctrl+alt+space"
    cancel: str = "esc"
    toggle_listening: str = "ctrl+alt+d"


class Rect(_Base):
    x: int
    y: int
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class PrivacyConfig(_Base):
    local_only: bool = False
    capture_indicator: bool = True
    process_blocklist: list[str] = Field(default_factory=list)
    redact_zones: list[Rect] = Field(default_factory=list)

    @field_validator("process_blocklist")
    @classmethod
    def _normalise(cls, value: list[str]) -> list[str]:
        return [item.strip().lower() for item in value if item.strip()]


class ControlConfig(_Base):
    enabled: bool = False
    # Preview-then-confirm is not negotiable; the field exists so the value is
    # visible in dumps, and a validator refuses to let it be turned off.
    require_confirmation: bool = True
    max_actions_per_minute: int = Field(6, ge=1, le=60)
    process_blocklist: list[str] = Field(default_factory=list)

    @field_validator("require_confirmation")
    @classmethod
    def _must_confirm(cls, value: bool) -> bool:
        if not value:
            raise ValueError(
                "control.require_confirmation cannot be disabled: every action is "
                "previewed on screen and confirmed by you before it runs"
            )
        return value

    @field_validator("process_blocklist")
    @classmethod
    def _normalise(cls, value: list[str]) -> list[str]:
        return [item.strip().lower() for item in value if item.strip()]


class OrbConfig(_Base):
    enabled: bool = True
    size_px: int = Field(56, ge=24, le=200)
    opacity: float = Field(0.92, ge=0.2, le=1.0)
    position: tuple[int, int] | None = None


class TranscriptConfig(_Base):
    show_on_answer: bool = True
    max_lines: int = Field(200, ge=10, le=10_000)


class UiConfig(_Base):
    language: str = "auto"
    orb: OrbConfig = Field(default_factory=OrbConfig)
    transcript: TranscriptConfig = Field(default_factory=TranscriptConfig)
    start_minimised: bool = False


class LoggingConfig(_Base):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    dir: str = "logs"
    redact_secrets: bool = True
    jsonl: bool = True

    @field_validator("level", mode="before")
    @classmethod
    def _upper(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value


class Settings(_Base):
    profile: str | None = None
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    grounding: GroundingConfig = Field(default_factory=GroundingConfig)
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)
    speech: SpeechConfig = Field(default_factory=SpeechConfig)
    wake: WakeConfig = Field(default_factory=WakeConfig)
    hotkeys: HotkeyConfig = Field(default_factory=HotkeyConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    control: ControlConfig = Field(default_factory=ControlConfig)
    ui: UiConfig = Field(default_factory=UiConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="after")
    def _check_local_only(self) -> Settings:
        if not self.privacy.local_only:
            return self
        offenders: list[str] = []
        if not self.provider.is_local:
            offenders.append(f"provider.base_url points at {self.provider.host}")
        if self.speech.stt.backend != "local":
            offenders.append(f"speech.stt.backend is {self.speech.stt.backend!r}")
        if self.speech.tts.backend not in ("os", "none"):
            offenders.append(f"speech.tts.backend is {self.speech.tts.backend!r}")
        if offenders:
            raise ValueError(
                "privacy.local_only is on, so nothing may leave this machine, but "
                + "; ".join(offenders)
            )
        return self

    def resolve(self, relative: str, root: Path | None = None) -> Path:
        """Resolve a config-relative path such as ``agent.system_prompt_path``."""
        candidate = Path(relative).expanduser()
        if candidate.is_absolute():
            return candidate
        return (root if root is not None else paths.repo_root()) / candidate


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _unwrap_model(annotation: Any) -> type[BaseModel] | None:
    """Return the BaseModel behind ``X``, ``X | None`` or ``Annotated[X, ...]``.

    Containers are deliberately *not* unwrapped: ``list[Rect]`` is a leaf value
    that must be set as a whole, not a sub-section with its own env vars.
    """
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    origin = get_origin(annotation)
    if origin is Annotated:
        return _unwrap_model(get_args(annotation)[0])
    if origin in (Union, UnionType):
        for arg in get_args(annotation):
            found = _unwrap_model(arg)
            if found is not None:
                return found
    return None


def _env_paths(model: type[BaseModel], prefix: tuple[str, ...] = ()) -> dict[str, tuple[str, ...]]:
    """Map ``SECTION__FIELD`` env suffixes to nested config paths."""
    mapping: dict[str, tuple[str, ...]] = {}
    for name, field in model.model_fields.items():
        path = (*prefix, name)
        nested = _unwrap_model(field.annotation)
        if nested is not None:
            mapping.update(_env_paths(nested, path))
        else:
            mapping["__".join(part.upper() for part in path)] = path
    return mapping


def env_overrides(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Collect ``DESKAGENT_*`` overrides into a nested dict."""
    source = os.environ if env is None else env
    known = {**_env_paths(Settings), **_ENV_ALIASES}

    overrides: dict[str, Any] = {}
    for key, raw in source.items():
        if not key.startswith(ENV_PREFIX):
            continue
        path = known.get(key[len(ENV_PREFIX) :].upper())
        if path is None:
            continue
        # YAML gives us ints, bools, null and lists for free with one parser.
        try:
            value = yaml.safe_load(raw) if raw.strip() else None
        except yaml.YAMLError:
            value = raw
        overrides = set_in(overrides, path, value)
    return overrides


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    return data


def _find_profile(name: str, root: Path | None) -> Path:
    candidate = Path(name).expanduser()
    if candidate.suffix in (".yaml", ".yml"):
        if candidate.is_file():
            return candidate
        raise ConfigError(f"profile file not found: {candidate}")

    searched: list[Path] = []
    for directory in paths.profile_dirs(root):
        for suffix in (".yaml", ".yml"):
            path = directory / f"{name}{suffix}"
            searched.append(path)
            if path.is_file():
                return path
    listing = "\n  ".join(str(p) for p in searched)
    raise ConfigError(f"profile {name!r} not found. Looked for:\n  {listing}")


def load_settings(
    profile: str | None = None,
    *,
    cli_overrides: Mapping[str, Any] | None = None,
    root: Path | None = None,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = True,
) -> Settings:
    """Build :class:`Settings` from every layer, highest priority last."""
    if load_dotenv_file and env is None:
        try:
            from dotenv import load_dotenv

            load_dotenv(override=False)
        except ImportError:  # pragma: no cover - python-dotenv is a hard dep
            pass

    environ: Mapping[str, str] = os.environ if env is None else env

    defaults_path = paths.config_dir(root) / "default.yaml"
    if not defaults_path.is_file():
        raise ConfigError(
            f"default configuration not found at {defaults_path}. "
            "Set DESKAGENT_CONFIG_DIR or run from the project directory."
        )
    data = _read_yaml(defaults_path)

    env_layer = env_overrides(environ)
    cli_layer = dict(cli_overrides or {})

    # An explicit argument wins, then the environment, then default.yaml.
    chosen = profile or cli_layer.get("profile") or env_layer.get("profile") or data.get("profile")
    if chosen:
        data = deep_merge(data, _read_yaml(_find_profile(str(chosen), root)))
        data = deep_merge(data, {"profile": str(chosen)})

    data = deep_merge(data, env_layer)
    data = deep_merge(data, cli_layer)
    data = expand_env(data, environ)

    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration:\n{_format_errors(exc)}") from exc


def _format_errors(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  {location}: {error['msg']}")
    return "\n".join(lines)
