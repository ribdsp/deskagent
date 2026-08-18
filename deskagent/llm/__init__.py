"""Model backends, chosen by configuration rather than by import.

Everything above this package works with :class:`~deskagent.llm.base.LLMBackend`
and the message types beside it, so switching provider is a config change. The
factory lives here because it is the only place that needs to know which concrete
backend exists.
"""

from __future__ import annotations

import httpx

from deskagent.config import Settings
from deskagent.llm.base import LLMBackend
from deskagent.llm.openai_compat import OpenAICompatBackend

__all__ = ["LLMBackend", "backend_for"]


def backend_for(settings: Settings, *, client: httpx.AsyncClient | None = None) -> LLMBackend:
    """The backend named by ``provider.kind``.

    ``anthropic`` is a valid configuration value that no backend implements yet;
    saying so plainly at startup beats an ImportError from inside a turn.
    """
    if settings.provider.kind == "openai_compat":
        return OpenAICompatBackend.from_settings(settings, client=client)
    raise NotImplementedError(
        f"provider.kind {settings.provider.kind!r} is not implemented yet; "
        "use openai_compat, which most providers speak"
    )
