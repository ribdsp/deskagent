"""The HTTP conversation deskagent has with a provider, shared by every endpoint.

Chat, transcription and speech synthesis are three paths on one service. They take
the same base URL -- given both with and without ``/v1``, because that is how the
two halves of the ecosystem document it -- carry the same key, and fail in exactly
the same ways: 401 for a bad key, 429 with a ``Retry-After`` that may be a date, a
gateway answering a wrong path with an HTML page instead of JSON. Written once per
endpoint, that agreement would drift three ways, and the drift would show up as
"voice works but transcription says nothing", which is the kind of bug nobody can
report usefully.

Two decisions here are worth stating.

*Retries are for the provider's problems only.* A 429 or a 503 is worth trying
again; a 400 never is -- it means deskagent built a bad request, and sending it
three times only makes the log confusing.

*The failure vocabulary is* :mod:`deskagent.llm.base`\\ *'s, not a second one per
endpoint.* A rate limit on ``/v1/audio/transcriptions`` is the same rate limit as
one on ``/v1/chat/completions``: same cause, same wait, same sentence to say out
loud. A parallel ``SttError`` hierarchy would mean two ``except`` clauses at every
call site for one condition, and one of them would eventually be forgotten.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Final

import httpx

from deskagent import __version__
from deskagent.config import ProviderConfig
from deskagent.llm.base import (
    AuthError,
    BadRequest,
    LLMError,
    MalformedResponse,
    ProviderUnavailable,
    RateLimited,
)

__all__ = [
    "MAX_ERROR_BODY_CHARS",
    "MAX_HONOURED_RETRY_AFTER_S",
    "RETRY_BASE_S",
    "RETRY_CAP_S",
    "Sleeper",
    "decode_json",
    "endpoint_url",
    "error_for",
    "excerpt",
    "request_headers",
    "require_key",
    "retry_delay",
    "send",
]

log = logging.getLogger(__name__)

# Backoff between retries. Short, because a person is waiting for an answer out
# loud: two retries at these delays add under a second before giving up.
RETRY_BASE_S: Final = 0.4
RETRY_CAP_S: Final = 8.0
# A provider that asks for a longer wait than this is telling us to give up
# rather than to hold the microphone open.
MAX_HONOURED_RETRY_AFTER_S: Final = 20.0
# Error bodies go in the log; a whole HTML error page does not.
MAX_ERROR_BODY_CHARS: Final = 300

Sleeper = Callable[[float], Awaitable[None]]


def endpoint_url(base_url: str, path: str) -> str:
    """The URL for ``path`` under a base URL given either way.

    ``https://api.example.com`` and ``http://localhost:1234/v1`` are both things
    users paste into a config file. Appending ``/v1/...`` to the second gives
    ``/v1/v1/...`` and a 404 that reads like a broken key.
    """
    trimmed = base_url.rstrip("/")
    tail = path.strip("/")
    if trimmed.endswith("/v1"):
        return f"{trimmed}/{tail}"
    return f"{trimmed}/v1/{tail}"


def require_key(provider: ProviderConfig, api_key: str) -> None:
    """Fail before the request when there is no key and the provider needs one."""
    if api_key or provider.is_local:
        return
    raise AuthError(
        f"no API key: set {provider.api_key_env} in your environment or .env",
        advice=f"no API key yet; set {provider.api_key_env} and try again",
    )


def request_headers(
    *,
    api_key: str = "",
    extra: Mapping[str, str] | None = None,
    content_type: str | None = "application/json",
    accept: str = "application/json",
) -> dict[str, str]:
    """The headers every request carries, with the provider's extras winning.

    ``content_type`` is ``None`` for a multipart upload: httpx has to write that
    header itself, because only it knows the boundary it generated.
    """
    headers = {"accept": accept, "user-agent": f"deskagent/{__version__}"}
    if content_type is not None:
        headers["content-type"] = content_type
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    # Provider-specific extras last: a gateway may need its own header, and a
    # user who sets one deliberately should win.
    headers.update(extra or {})
    return headers


async def send(
    attempt: Callable[[], Awaitable[httpx.Response]],
    *,
    attempts: int,
    host: str,
    sleep: Sleeper,
    endpoint: str,
) -> httpx.Response:
    """Make the request until it works, is refused, or runs out of attempts.

    ``attempt`` is a callable rather than a prepared request because a multipart
    body is consumed by sending it; the second try has to build its own.
    """
    last: LLMError | None = None
    for index in range(attempts):
        try:
            response = await attempt()
        except httpx.HTTPError as exc:
            last = ProviderUnavailable(f"cannot reach {host}: {exc}")
        else:
            if response.status_code < 400:
                return response
            last = error_for(response, endpoint=endpoint)

        if not last.retryable or index == attempts - 1:
            raise last
        delay = retry_delay(index, last)
        log.info("%s: retrying in %.1fs (attempt %d of %d)", last, delay, index + 2, attempts)
        await sleep(delay)

    raise last if last is not None else MalformedResponse("no attempt was made")


# ---------------------------------------------------------------------------
# Reading what came back
# ---------------------------------------------------------------------------
def decode_json(response: httpx.Response) -> dict[str, Any]:
    """The JSON object the provider sent, or a readable complaint about it."""
    try:
        data = response.json()
    except ValueError as exc:
        raise MalformedResponse(
            f"provider returned {response.status_code} with a body that is not JSON: "
            f"{excerpt(response.text)}"
        ) from exc
    if not isinstance(data, dict):
        raise MalformedResponse(f"expected a JSON object, got {type(data).__name__}")
    return data


def error_for(response: httpx.Response, *, endpoint: str = "request") -> LLMError:
    """Classify a failed response, keeping whatever the provider said about it."""
    status = response.status_code
    detail = _provider_message(response) or excerpt(response.text) or response.reason_phrase

    if status in (401, 403):
        return AuthError(f"provider rejected the key ({status}): {detail}", status=status)
    if status == 429:
        return RateLimited(
            f"rate limited by {response.request.url.host}: {detail}",
            retry_after_s=_retry_after(response),
            status=status,
        )
    if status == 404:
        # The most common cause is a base_url without the path the provider
        # actually serves, which reads like a dead endpoint rather than a typo.
        return BadRequest(
            f"no {endpoint} endpoint at {response.request.url} ({detail}); check base_url",
            advice="the provider URL looks wrong; check base_url in your profile",
            status=status,
        )
    if status >= 500:
        return ProviderUnavailable(f"provider error {status}: {detail}", status=status)
    return BadRequest(f"provider refused the request ({status}): {detail}", status=status)


def _provider_message(response: httpx.Response) -> str:
    """The human part of an error body, in either shape providers use."""
    try:
        body = response.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    error = body.get("error")
    if isinstance(error, dict):
        return excerpt(str(error.get("message") or error.get("type") or ""))
    if isinstance(error, str):
        return excerpt(error)
    return excerpt(str(body.get("message") or ""))


def _retry_after(response: httpx.Response) -> float | None:
    """``Retry-After`` in seconds, ignoring the HTTP-date form."""
    header = response.headers.get("retry-after", "").strip()
    if not header:
        return None
    try:
        seconds = float(header)
    except ValueError:
        return None
    if seconds < 0 or seconds > MAX_HONOURED_RETRY_AFTER_S:
        return None
    return seconds


def retry_delay(attempt: int, error: LLMError) -> float:
    """Honour ``Retry-After`` when given, otherwise back off with jitter."""
    if isinstance(error, RateLimited) and error.retry_after_s is not None:
        return error.retry_after_s
    backoff = min(RETRY_CAP_S, RETRY_BASE_S * (2**attempt))
    # Jitter so two deskagent instances that hit the same limit do not retry in
    # lockstep for the rest of the minute. Not a security choice, so ``random`` is
    # the right module.
    return backoff * random.uniform(0.8, 1.3)


def excerpt(text: str) -> str:
    """One line of a body, short enough to log and to say out loud."""
    flat = " ".join(text.split())
    if len(flat) <= MAX_ERROR_BODY_CHARS:
        return flat
    return flat[:MAX_ERROR_BODY_CHARS] + "..."
