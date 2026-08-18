"""What deskagent needs from a language model, and nothing more.

Two providers have to fit through this door: an OpenAI-compatible endpoint (the
primary path) and Anthropic's Messages API. Their wire formats disagree about
almost everything -- where the system prompt goes, how images are attached, what
a tool result looks like -- so the shapes here are deskagent's own, and each
backend translates. Nothing above this module knows which provider is in use.

Three decisions are worth stating, because they are the ones that came from
watching real responses rather than reading documentation:

*Images travel as base64 plus a media type*, not as a data URL. One provider
wants ``data:image/png;base64,...`` in a string, the other wants the two apart;
splitting a joined string back up is a parse that can fail, so the pieces are
kept separate and joined by whichever backend needs it joined.

*A tool call with unparseable arguments is data, not an exception.* Models do
emit ``{"target": {"x": 0.4,}`` sometimes. Raising would end the turn; carrying
the complaint in :attr:`ToolCall.error` lets the agent hand it back and get a
corrected call, which is the same bargain :mod:`deskagent.overlay.shapes` makes.

*A tool result may carry an image.* Anthropic accepts that natively; the
OpenAI-compatible path does not, and has to follow the tool message with a user
message holding the picture. That is a provider quirk, so it lives in the
provider's adapter rather than in the agent loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "AuthError",
    "BadRequest",
    "Completion",
    "ImagePart",
    "LLMBackend",
    "LLMError",
    "MalformedResponse",
    "Message",
    "Part",
    "ProviderUnavailable",
    "RateLimited",
    "Role",
    "TextPart",
    "ToolCall",
    "ToolSpec",
    "Usage",
]

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True, slots=True)
class TextPart:
    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    """One screenshot, already encoded and downscaled by the capture layer."""

    base64_data: str
    media_type: str = "image/png"

    @property
    def data_url(self) -> str:
        return f"data:{self.media_type};base64,{self.base64_data}"


Part = TextPart | ImagePart


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool the model wants run.

    ``arguments`` is the parsed object. When the model's JSON could not be parsed,
    ``error`` explains why and ``arguments`` is empty: the agent is expected to
    return that explanation as the tool's result so the model can try again.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    error: str = ""

    @property
    def is_valid(self) -> bool:
        return not self.error


@dataclass(frozen=True, slots=True)
class Message:
    """One entry in the conversation, in deskagent's own shape."""

    role: Role
    parts: tuple[Part, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    # Set on ``role="tool"``: which call this answers, and which tool ran.
    tool_call_id: str = ""
    name: str = ""

    @classmethod
    def system(cls, text: str) -> Message:
        return cls("system", (TextPart(text),))

    @classmethod
    def user(cls, text: str = "", *, images: tuple[ImagePart, ...] = ()) -> Message:
        parts: tuple[Part, ...] = (TextPart(text),) if text else ()
        return cls("user", parts + images)

    @classmethod
    def assistant(cls, text: str = "", *, tool_calls: tuple[ToolCall, ...] = ()) -> Message:
        parts: tuple[Part, ...] = (TextPart(text),) if text else ()
        return cls("assistant", parts, tool_calls)

    @classmethod
    def tool_result(
        cls,
        call_id: str,
        text: str,
        *,
        name: str = "",
        images: tuple[ImagePart, ...] = (),
    ) -> Message:
        parts: tuple[Part, ...] = (TextPart(text),) if text else ()
        return cls("tool", parts + images, tool_call_id=call_id, name=name)

    @property
    def text(self) -> str:
        return "\n".join(part.text for part in self.parts if isinstance(part, TextPart))

    @property
    def images(self) -> tuple[ImagePart, ...]:
        return tuple(part for part in self.parts if isinstance(part, ImagePart))


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool as the model is told about it. ``parameters`` is JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Usage:
    """Tokens spent. Zero means the provider did not say."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class Completion:
    """One reply: some text, some tool calls, or both."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = ""
    usage: Usage = Usage()
    model: str = ""

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)

    def as_message(self) -> Message:
        """The assistant turn to append to history before running the tools."""
        return Message.assistant(self.text, tool_calls=self.tool_calls)


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------
class LLMError(RuntimeError):
    """A request to the model did not produce a usable answer.

    ``advice`` is written for the user, not the log: deskagent answers by voice,
    so a failure has to be sayable in one sentence. ``retryable`` says whether
    trying the same request again could plausibly work.
    """

    retryable = False
    advice = ""

    def __init__(self, message: str, *, advice: str = "", status: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        if advice:
            self.advice = advice

    def spoken(self) -> str:
        return self.advice or str(self)


class AuthError(LLMError):
    advice = "the provider rejected the API key; check your key and profile"


class RateLimited(LLMError):
    retryable = True
    advice = "the provider is rate limiting; try again in a moment"

    def __init__(
        self,
        message: str,
        *,
        retry_after_s: float | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message, status=status)
        self.retry_after_s = retry_after_s


class ProviderUnavailable(LLMError):
    retryable = True
    advice = "the provider is not reachable right now"


class BadRequest(LLMError):
    """deskagent sent something the provider refused. Not worth retrying."""

    advice = "the request was rejected; this is a deskagent bug, see the log"


class MalformedResponse(LLMError):
    advice = "the provider sent a reply deskagent could not read"


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------
@runtime_checkable
class LLMBackend(Protocol):
    """One request, one reply. Streaming belongs with speech, not here.

    The primary provider does not expose streaming at all, and the latency that
    streaming would hide is spent inside text-to-speech, which is where the
    sentence pipeline attacks it instead.
    """

    name: str

    async def complete(
        self,
        messages: tuple[Message, ...],
        *,
        model: str,
        tools: tuple[ToolSpec, ...] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion: ...

    async def aclose(self) -> None: ...
