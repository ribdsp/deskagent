"""One turn: a question in, a spoken answer out, tools in between.

The loop itself is small. What is worth reading is why the four decisions below
are made here rather than left to the model's judgement.

*History keeps words, not pictures.* Only the question and the answer of each
past turn survive. Tool traffic and screenshots are scratch: a screenshot is
~1,200 tokens and a stale one is worse than none, because the model will answer
from a screen the user has since changed. So each turn looks at the desktop fresh
and pays for it once.

*The cheap model runs until a picture arrives.* Most turns need no image at all,
and the vision model costs several times more per token. The chat model gets the
question and the window list; the moment a capture enters the conversation, every
later request in that turn goes to the vision model, because it is the one that
can see.

*The window list is given, not asked for.* ``list_windows`` is free but a round
trip is not: asking costs a request, a reply, and a second's silence with someone
waiting out loud. The list is small, so it rides along with the question.

*Running out of tool iterations still produces an answer.* When the budget is
spent the model is asked once more with no tools at all. A turn that ends in
silence is the one failure the user cannot work with.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from deskagent.config import ConfigError, Settings
from deskagent.core.tools import Host, ToolRunner, window_listing
from deskagent.llm.base import Completion, ImagePart, LLMBackend, Message, ToolSpec, Usage
from deskagent.platformx.base import WindowInfo

__all__ = [
    "Agent",
    "Answer",
    "load_system_prompt",
    "render_system_prompt",
]

log = logging.getLogger(__name__)

_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")

# Said when the model returns neither text nor a tool call. Rare, and always the
# provider's doing, but the user is waiting for a voice either way.
NOTHING_SAID = "Sorry, I did not get an answer that time. Ask me again?"

# The nudge sent after the tool budget is spent. Deliberately not an apology: the
# model should answer from what it has, not explain that it ran out of tools.
FINAL_NUDGE = "Answer now, in words, from what you have already seen. No more tools are available."


@dataclass(frozen=True, slots=True)
class Answer:
    """The result of one turn, with what it cost."""

    text: str
    tools_called: tuple[str, ...] = ()
    captures_used: int = 0
    shapes_drawn: int = 0
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    # True when the model was still calling tools when its budget ran out, so the
    # answer came from a forced final request.
    ran_out_of_tools: bool = False


def render_system_prompt(template: str, *, target_words: int, max_captures: int) -> str:
    """Fill the prompt's ``{{PLACEHOLDERS}}``, refusing any it does not know.

    An unfilled placeholder reaches the model as literal braces, which it will
    either ignore or repeat aloud. Failing here means a new placeholder is caught
    the first time deskagent starts rather than the first time it speaks.
    """
    values = {"TARGET_WORDS": str(target_words), "MAX_CAPTURES": str(max_captures)}

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise ConfigError(
                f"the system prompt uses {{{{{key}}}}}, which nothing fills. "
                f"Known placeholders: {', '.join(sorted(values))}"
            )
        return values[key]

    return _PLACEHOLDER.sub(replace, template)


def load_system_prompt(settings: Settings, *, root: Path | None = None) -> str:
    """Read and render the system prompt named by ``agent.system_prompt_path``."""
    path = settings.resolve(settings.agent.system_prompt_path, root)
    try:
        template = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read the system prompt at {path}: {exc}") from exc
    return render_system_prompt(
        template,
        target_words=settings.agent.target_answer_words,
        max_captures=settings.agent.max_captures_per_turn,
    )


class Agent:
    """Turns a question into a spoken answer, drawing on the screen on the way.

    Errors from the provider are *not* swallowed: :class:`LLMError` carries a
    one-sentence ``spoken()`` form, and whether that gets said out loud or shown
    in the transcript is the session's decision, not this class's.
    """

    def __init__(
        self,
        backend: LLMBackend,
        host: Host,
        settings: Settings,
        *,
        system_prompt: str | None = None,
        ui_tree: bool = True,
    ) -> None:
        self.backend = backend
        self.host = host
        self.settings = settings
        self.ui_tree = ui_tree
        self.system_prompt = (
            system_prompt if system_prompt is not None else load_system_prompt(settings)
        )
        self.history: tuple[Message, ...] = ()

    def clear_history(self) -> None:
        self.history = ()

    async def ask(self, question: str, *, images: tuple[ImagePart, ...] = ()) -> Answer:
        """Answer one question, using tools as needed."""
        config = self.settings.agent
        runner = ToolRunner(
            self.host,
            max_captures=config.max_captures_per_turn,
            max_shapes=self.settings.overlay.max_shapes,
            ui_tree=self.ui_tree,
        )
        turn = self._opening_turn(question, images=images)
        messages: list[Message] = [
            Message.system(self.system_prompt),
            *self.history,
            turn,
        ]

        usage = Usage()
        model = ""
        ran_out = True
        text = ""
        for _round in range(config.max_tool_iterations):
            completion = await self._complete(messages, tools=runner.specs)
            usage = _add(usage, completion.usage)
            model = completion.model or model
            if not completion.wants_tools:
                text = completion.text
                ran_out = False
                break

            messages.append(completion.as_message())
            for call in completion.tool_calls:
                result = await runner.run(call)
                log.info(
                    "turn tool %s -> %s%s",
                    call.name,
                    "error" if result.is_error else "ok",
                    f" (+{len(result.images)} image)" if result.images else "",
                )
                messages.append(
                    Message.tool_result(call.id, result.text, name=call.name, images=result.images)
                )
        else:
            log.info(
                "tool budget spent after %d rounds; asking for the answer",
                config.max_tool_iterations,
            )
            messages.append(Message.user(FINAL_NUDGE))
            completion = await self._complete(messages, tools=())
            usage = _add(usage, completion.usage)
            model = completion.model or model
            text = completion.text

        answer = text.strip()
        self._remember(question, answer)
        return Answer(
            text=answer or NOTHING_SAID,
            tools_called=tuple(runner.calls_made),
            captures_used=runner.captures_used,
            shapes_drawn=runner.shapes_drawn,
            usage=usage,
            model=model,
            ran_out_of_tools=ran_out,
        )

    # -- the pieces ---------------------------------------------------------
    async def _complete(
        self, messages: list[Message], *, tools: tuple[ToolSpec, ...]
    ) -> Completion:
        """One request, with the model chosen by whether a picture is in play."""
        config = self.settings.agent
        return await self.backend.complete(
            tuple(messages),
            model=self._model_for(messages),
            tools=tools,
            temperature=config.temperature,
            max_tokens=config.max_output_tokens,
        )

    def _model_for(self, messages: list[Message]) -> str:
        """The vision model once an image is in the conversation, else the cheap one."""
        if any(message.images for message in messages):
            return self.settings.models.vision
        return self.settings.models.chat

    def _opening_turn(self, question: str, *, images: tuple[ImagePart, ...]) -> Message:
        """The user's turn, with the window list attached when there is one."""
        windows = self._windows()
        if not windows:
            return Message.user(question, images=images)
        return Message.user(
            f"{window_listing(windows)}\n\n{question}",
            images=images,
        )

    def _windows(self) -> tuple[WindowInfo, ...]:
        if not self.settings.agent.include_window_list:
            return ()
        try:
            return self.host.list_windows()
        except Exception as exc:
            # A question can still be answered without knowing what is open.
            log.warning("cannot list windows: %s", exc, exc_info=True)
            return ()

    def _remember(self, question: str, answer: str) -> None:
        """Keep the words of this turn, and only the last few turns of them.

        The question is stored as the user asked it, without the window list that
        was attached to it: that list describes a desktop that has already moved
        on, and a model reading it next turn would answer about the wrong window.
        """
        keep = 2 * self.settings.agent.history_turns
        if not keep:
            self.history = ()
            return
        turns = (*self.history, Message.user(question), Message.assistant(answer))
        self.history = turns[-keep:]


def _add(total: Usage, more: Usage) -> Usage:
    return Usage(
        input_tokens=total.input_tokens + more.input_tokens,
        output_tokens=total.output_tokens + more.output_tokens,
    )
