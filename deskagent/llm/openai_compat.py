"""The OpenAI-compatible backend: ``POST /v1/chat/completions``.

This one protocol covers every provider deskagent cares about first -- hosted
OpenAI, an OpenAI-compatible gateway, LM Studio or llama.cpp on localhost --
because chat, vision and tool calling all arrive through the same endpoint. That
was verified against a real gateway before this was written: an ``image_url``
part with a base64 data URL came back with ``finish_reason: "tool_calls"`` and the
right tool selected, in one request.

Three provider realities are handled here rather than upstream:

*Base URLs come both ways.* Hosted providers are configured as
``https://api.example.com`` while LM Studio documents
``http://localhost:1234/v1``. Appending ``/v1/chat/completions`` to the second
gives ``/v1/v1/chat/completions`` and a 404 that looks like a broken key.

*Tool results cannot carry images.* The OpenAI schema says a ``tool`` message's
content is a string, so the screenshot that ``capture_screen`` produces is sent
as the user message immediately after it. The model sees the picture in the right
place in the conversation, which is all that matters.

*A knob the model refuses costs one request, not the turn.* Some models answer
``temperature`` with a flat 400, and the setting was deskagent's default rather
than something the user asked for.

URLs, headers, retries and the vocabulary of failures are
:mod:`deskagent.provider`'s: transcription and speech synthesis are the same
service, and they fail identically.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx

from deskagent.config import ProviderConfig, Settings
from deskagent.llm.base import (
    BadRequest,
    Completion,
    ImagePart,
    MalformedResponse,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)
from deskagent.provider import (
    Sleeper,
    decode_json,
    endpoint_url,
    excerpt,
    request_headers,
    require_key,
    send,
)

__all__ = ["OpenAICompatBackend", "chat_url"]

log = logging.getLogger(__name__)


def chat_url(base_url: str) -> str:
    """The completions endpoint for a base URL given either way."""
    return endpoint_url(base_url, "chat/completions")


class OpenAICompatBackend:
    """Talks to any endpoint that implements OpenAI's chat completions API."""

    name = "openai_compat"

    def __init__(
        self,
        provider: ProviderConfig,
        *,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        sleep: Sleeper | None = None,
    ) -> None:
        self.provider = provider
        self._api_key = (api_key or "").strip()
        self._client = client if client is not None else self._build_client(provider)
        self._owns_client = client is None
        self._sleep: Sleeper = sleep if sleep is not None else asyncio.sleep
        # model -> knobs it has already refused once. A turn is four or five
        # requests, and paying for the same 400 each time is seconds of silence
        # while somebody waits to be answered out loud.
        self._refused: dict[str, set[str]] = {}

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Sleeper | None = None,
    ) -> OpenAICompatBackend:
        return cls(
            settings.provider,
            api_key=settings.provider.api_key(),
            client=client,
            sleep=sleep,
        )

    @staticmethod
    def _build_client(provider: ProviderConfig) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(provider.timeout_s, connect=provider.connect_timeout_s),
        )

    async def aclose(self) -> None:
        """Close the HTTP client, if this backend is the one that made it."""
        if self._owns_client:
            await self._client.aclose()

    # -- request ------------------------------------------------------------
    async def complete(
        self,
        messages: tuple[Message, ...],
        *,
        model: str,
        tools: tuple[ToolSpec, ...] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        require_key(self.provider, self._api_key)

        payload: dict[str, Any] = {
            "model": model,
            "messages": to_payload_messages(messages),
        }
        if tools:
            payload["tools"] = [_tool_payload(tool) for tool in tools]
            payload["tool_choice"] = "auto"
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        for knob in self._refused.get(model, ()):
            payload.pop(knob, None)

        data = await self._post_forgiving(payload)
        return _parse_completion(data)

    async def _post_forgiving(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST, dropping any optional knob the model says it does not accept.

        Several current models answer ``temperature`` with a flat 400 rather than
        ignoring it, and gateways pass that straight through. Losing the whole
        turn -- the user is waiting -- over a setting they never asked for is the
        wrong trade, so the knob goes and the question is asked again. The
        refusal is remembered per model, so it costs one 400 per session rather
        than one per request.
        """
        model = str(payload.get("model", ""))
        while True:
            try:
                return await self._post(payload)
            except BadRequest as exc:
                knob = _unsupported_knob(payload, exc)
                if knob is None:
                    raise
                payload.pop(knob)
                self._refused.setdefault(model, set()).add(knob)
                log.info("%s rejected %r, so it is not sent again this session", model, knob)

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = chat_url(self.provider.base_url)
        headers = self._headers()
        response = await send(
            lambda: self._client.post(url, json=payload, headers=headers),
            attempts=self.provider.max_retries + 1,
            host=self.provider.host,
            sleep=self._sleep,
            endpoint="completions",
        )
        return decode_json(response)

    def _headers(self) -> dict[str, str]:
        return request_headers(api_key=self._api_key, extra=self.provider.headers)


# ---------------------------------------------------------------------------
# Request shaping
# ---------------------------------------------------------------------------
def to_payload_messages(messages: tuple[Message, ...]) -> list[dict[str, Any]]:
    """Translate deskagent messages into OpenAI's wire format.

    A tool result that carries images becomes two entries: the text as the tool
    message the API expects, then a user message holding the pictures.
    """
    payload: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            payload.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": message.text or "(no output)",
                }
            )
            if message.images:
                payload.append(
                    {
                        "role": "user",
                        "content": [
                            _text_content(f"Result of {message.name or 'the tool'}:"),
                            *(_image_content(image) for image in message.images),
                        ],
                    }
                )
            continue

        entry: dict[str, Any] = {"role": message.role, "content": _content(message)}
        if message.tool_calls:
            entry["tool_calls"] = [_call_payload(call) for call in message.tool_calls]
            # An assistant turn that only calls tools has no text; the field is
            # still required by some servers, so it is sent as null, not "".
            entry["content"] = entry["content"] or None
        payload.append(entry)
    return payload


def _content(message: Message) -> Any:
    """A plain string when there is no image, which every server accepts."""
    if not message.images:
        return message.text
    parts: list[dict[str, Any]] = []
    if message.text:
        parts.append(_text_content(message.text))
    parts.extend(_image_content(image) for image in message.images)
    return parts


def _text_content(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _image_content(image: ImagePart) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": image.data_url}}


def _call_payload(call: ToolCall) -> dict[str, Any]:
    # ``raw_arguments`` first: replaying what the model actually said keeps the
    # history it sees identical to the history it produced, even when its JSON
    # was broken and we complained about it.
    arguments = call.raw_arguments or json.dumps(call.arguments)
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": arguments},
    }


def _tool_payload(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


# ---------------------------------------------------------------------------
# Response reading
# ---------------------------------------------------------------------------
def _parse_completion(data: dict[str, Any]) -> Completion:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        # Providers report a refusal or a filtered prompt this way, with a
        # top-level error and no choices at all.
        raise MalformedResponse(f"no choices in the reply: {excerpt(json.dumps(data))}")

    choice = _object(choices[0])
    message = _object(choice.get("message"))
    return Completion(
        text=_reply_text(message),
        tool_calls=_parse_tool_calls(message.get("tool_calls")),
        finish_reason=str(choice.get("finish_reason") or ""),
        usage=_parse_usage(data.get("usage")),
        model=str(data.get("model") or ""),
    )


def _object(value: Any) -> dict[str, Any]:
    """The value when the provider sent a JSON object, an empty one otherwise."""
    return value if isinstance(value, dict) else {}


def _reply_text(message: dict[str, Any]) -> str:
    """The assistant's text, whether the server sent a string or content parts."""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        pieces = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") in {"text", "output_text"}
        ]
        return "\n".join(piece for piece in pieces if piece).strip()
    return ""


def _parse_tool_calls(raw: Any) -> tuple[ToolCall, ...]:
    if not isinstance(raw, list):
        return ()
    calls: list[ToolCall] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        function = _object(item.get("function"))
        name = str(function.get("name") or "")
        if not name:
            continue
        # Some servers omit the id when only one call is made, but a tool result
        # is addressed by id, so one is invented rather than left blank.
        call_id = str(item.get("id") or f"call_{index}")
        calls.append(_tool_call(call_id, name, function.get("arguments")))
    return tuple(calls)


def _tool_call(call_id: str, name: str, arguments: Any) -> ToolCall:
    """Parse a tool call's arguments, keeping the failure instead of raising."""
    if isinstance(arguments, dict):  # a few servers send the object directly
        return ToolCall(call_id, name, arguments, raw_arguments=json.dumps(arguments))

    raw = "" if arguments is None else str(arguments)
    if not raw.strip():  # a no-argument tool, sent as "" or "{}"
        return ToolCall(call_id, name, {}, raw_arguments=raw)
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        return ToolCall(
            call_id,
            name,
            raw_arguments=raw,
            error=f"your arguments for {name} were not valid JSON ({exc}); send them again",
        )
    if not isinstance(parsed, dict):
        return ToolCall(
            call_id,
            name,
            raw_arguments=raw,
            error=f"arguments for {name} must be a JSON object, got {type(parsed).__name__}",
        )
    return ToolCall(call_id, name, parsed, raw_arguments=raw)


def _parse_usage(raw: Any) -> Usage:
    if not isinstance(raw, dict):
        return Usage()
    return Usage(
        input_tokens=_as_int(raw.get("prompt_tokens")),
        output_tokens=_as_int(raw.get("completion_tokens")),
    )


def _as_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------
# Sent for a better answer, not needed for an answer at all. Anything outside
# this tuple is deskagent's own doing and must keep failing loudly.
_OPTIONAL_KNOBS = ("temperature", "max_tokens")


def _unsupported_knob(payload: dict[str, Any], error: BadRequest) -> str | None:
    """The optional field this 400 is complaining about, if it is one of ours.

    Providers word it differently -- "deprecated for this model", "unsupported
    parameter", "not supported with" -- but every one of them names the field, so
    the field name is what is matched rather than the sentence around it.
    """
    complaint = str(error).lower()
    return next((knob for knob in _OPTIONAL_KNOBS if knob in payload and knob in complaint), None)
