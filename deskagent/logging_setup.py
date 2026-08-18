"""Logging setup with secret redaction.

A screen assistant logs prompts, window titles and HTTP calls, so the log is
exactly the file most likely to leak an API key. Redaction happens in a filter
rather than at each call site, because the call site that forgets is the one
that matters.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from deskagent import paths
from deskagent.config import Settings

__all__ = ["SecretRedactor", "setup_logging"]

REDACTED = "***"

# Values shorter than this are not treated as secrets: redacting a 3-character
# string would blank out ordinary words in every log line, and no real API key
# is that short.
MIN_SECRET_LEN = 8

# Bearer tokens and the common provider key shapes, as a backstop for values
# that never passed through the environment.
_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(bearer|token|api[-_]?key)\b(\s*[:=]\s*|\s+)(\S{8,})"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"\bsk_(live|test)_[A-Za-z0-9]{8,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
)

# Env vars whose *values* must never reach a log line.
_SECRET_HINTS = ("API_KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def _secret_values(env: Mapping[str, str], extra_names: Iterable[str] = ()) -> tuple[str, ...]:
    names = {name.upper() for name in extra_names}
    values: set[str] = set()
    for key, value in env.items():
        upper = key.upper()
        if upper in names or any(hint in upper for hint in _SECRET_HINTS):
            values.add(value.strip())
    return tuple(sorted(values, key=len, reverse=True))


class SecretRedactor(logging.Filter):
    """Replaces known secret values and token-shaped strings with ``***``.

    Values shorter than :data:`MIN_SECRET_LEN` are dropped here rather than only
    where they are collected, so a caller that passes a short string cannot turn
    every log line into asterisks.
    """

    def __init__(self, secrets: Iterable[str] = (), enabled: bool = True) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s and len(s) >= MIN_SECRET_LEN)
        self._enabled = enabled

    def scrub(self, text: str) -> str:
        if not self._enabled:
            return text
        for secret in self._secrets:
            if secret in text:
                text = text.replace(secret, REDACTED)
        for pattern in _PATTERNS:
            if pattern.groups >= 3:
                text = pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
            else:
                text = pattern.sub(REDACTED, text)
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._enabled:
            return True
        # Render once here so args cannot smuggle a secret past the scrub.
        record.msg = self.scrub(record.getMessage())
        record.args = ()
        return True


class _ConsoleFormatter(logging.Formatter):
    default_time_format = "%H:%M:%S"

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)-7s %(name)-22s %(message)s")


def setup_logging(
    settings: Settings,
    *,
    root: Path | None = None,
    env: Mapping[str, str] | None = None,
    to_file: bool = True,
) -> Path | None:
    """Configure the root logger. Returns the log file path, if any."""
    environ = os.environ if env is None else env
    redactor = SecretRedactor(
        _secret_values(environ, (settings.provider.api_key_env,)),
        enabled=settings.logging.redact_secrets,
    )

    logger = logging.getLogger()
    logger.setLevel(settings.logging.level)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(_ConsoleFormatter())
    console.addFilter(redactor)
    logger.addHandler(console)

    if not to_file:
        return None

    log_dir = paths.data_dir(root) / settings.logging.dir
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "deskagent.log"
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
    except OSError as exc:
        logger.warning("logging to file disabled: %s", exc)
        return None

    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s %(message)s"))
    file_handler.addFilter(redactor)
    logger.addHandler(file_handler)

    # Third-party libraries are chatty at DEBUG and httpx logs full URLs.
    for noisy in ("httpx", "httpcore", "PIL", "urllib3"):
        logging.getLogger(noisy).setLevel(max(logging.INFO, logger.level))

    return log_path
