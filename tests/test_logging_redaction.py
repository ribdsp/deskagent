"""Logs must never carry a key, however the key reached the log call."""

from __future__ import annotations

import logging

from deskagent.config import Settings
from deskagent.logging_setup import MIN_SECRET_LEN, REDACTED, SecretRedactor, setup_logging

SECRET = "sk-live-1234567890abcdef"


def _record(message: str, *args: object) -> logging.LogRecord:
    return logging.LogRecord("test", logging.INFO, __file__, 1, message, args, None)


def test_a_key_from_the_environment_is_scrubbed():
    redactor = SecretRedactor([SECRET])

    assert redactor.scrub(f"calling with {SECRET}") == f"calling with {REDACTED}"


def test_a_key_passed_as_a_lazy_format_argument_is_still_scrubbed():
    redactor = SecretRedactor([SECRET])
    record = _record("auth=%s", SECRET)

    redactor.filter(record)

    assert SECRET not in record.getMessage()
    assert REDACTED in record.getMessage()


def test_authorization_headers_are_scrubbed_without_a_known_value():
    redactor = SecretRedactor([])

    scrubbed = redactor.scrub("Authorization: Bearer abcdefghijklmnop")

    assert "abcdefghijklmnop" not in scrubbed
    assert "Bearer" in scrubbed


def test_token_shaped_strings_are_scrubbed_even_if_unknown():
    redactor = SecretRedactor([])

    assert "sk-abcdefghijklmnop" not in redactor.scrub("key sk-abcdefghijklmnop leaked")


def test_short_environment_values_do_not_cause_over_redaction():
    """A key env var set to something tiny must not blank out ordinary words."""
    redactor = SecretRedactor(["ok"])

    assert redactor.scrub("everything is ok") == "everything is ok"


def test_a_secret_at_the_minimum_length_is_still_redacted():
    secret = "a" * MIN_SECRET_LEN
    redactor = SecretRedactor([secret])

    assert redactor.scrub(f"key={secret}") == f"key={REDACTED}"


def test_redaction_can_be_turned_off_for_debugging():
    redactor = SecretRedactor([SECRET], enabled=False)

    assert redactor.scrub(SECRET) == SECRET


def test_setup_logging_writes_a_file_and_the_key_never_reaches_it(tmp_path, monkeypatch):
    monkeypatch.setenv("DESKAGENT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MY_PROVIDER_KEY", SECRET)
    settings = Settings(provider={"api_key_env": "MY_PROVIDER_KEY"}, logging={"level": "DEBUG"})

    log_path = setup_logging(settings, root=tmp_path)
    assert log_path is not None
    logging.getLogger("deskagent.test").info("using key %s for request", SECRET)
    logging.shutdown()

    written = log_path.read_text(encoding="utf-8")
    assert SECRET not in written
    assert REDACTED in written


def test_level_is_accepted_case_insensitively():
    assert Settings(logging={"level": "debug"}).logging.level == "DEBUG"
