"""The turn loop, with a scripted model and a fake desktop.

The expensive failures in an agent loop are the ones that still return an answer,
so they are what is asserted here: a model that keeps asking for screenshots until
the bill is enormous, a model that never stops calling tools, a stale screenshot
carried into the next question, a window list from five minutes ago presented as
current. Each has a test below, and each is caught by code rather than by asking
the model to behave.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any

import pytest

from deskagent.config import ConfigError, Settings
from deskagent.core.agent import (
    FINAL_NUDGE,
    NOTHING_SAID,
    Agent,
    load_system_prompt,
    render_system_prompt,
)
from deskagent.llm.base import (
    Completion,
    ImagePart,
    Message,
    ProviderUnavailable,
    ToolCall,
    ToolSpec,
    Usage,
)
from deskagent.vision.geometry import Rect
from tests.test_tools import FakeHost, window

_ids = count(1)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Request:
    messages: tuple[Message, ...]
    model: str
    tools: tuple[ToolSpec, ...]
    temperature: float | None
    max_tokens: int | None

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self.tools)

    @property
    def texts(self) -> tuple[str, ...]:
        return tuple(message.text for message in self.messages)

    @property
    def images(self) -> int:
        return sum(len(message.images) for message in self.messages)


class FakeLLM:
    """Answers from a script and keeps every request for inspection."""

    name = "fake"

    def __init__(self, *replies: Completion | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[Request] = []
        self.closed = False

    async def complete(
        self,
        messages: tuple[Message, ...],
        *,
        model: str,
        tools: tuple[ToolSpec, ...] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        self.requests.append(Request(messages, model, tools, temperature, max_tokens))
        if not self.replies:
            raise AssertionError(f"the model was asked {len(self.requests)} times, one too many")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def aclose(self) -> None:
        self.closed = True

    @property
    def models_used(self) -> list[str]:
        return [request.model for request in self.requests]


def says(text: str, **usage: int) -> Completion:
    return Completion(text=text, finish_reason="stop", usage=Usage(**usage), model="fake-1")


def wants(*calls: ToolCall, text: str = "", **usage: int) -> Completion:
    return Completion(
        text=text,
        tool_calls=calls,
        finish_reason="tool_calls",
        usage=Usage(**usage),
        model="fake-1",
    )


def tool(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(f"call_{next(_ids)}", name, arguments)


CIRCLE = {"type": "circle", "target": {"type": "norm_point", "x": 0.5, "y": 0.5}}


def settings(**agent: Any) -> Settings:
    return Settings.model_validate(
        {
            "models": {"chat": "chat-model", "vision": "vision-model"},
            "agent": {"max_captures_per_turn": 2, "max_tool_iterations": 6, **agent},
        }
    )


def agent(llm: FakeLLM, host: FakeHost | None = None, **agent_config: Any) -> Agent:
    return Agent(
        llm,
        host if host is not None else FakeHost(),
        settings(**agent_config),
        system_prompt="SYSTEM PROMPT",
    )


def focused(title: str = "Mixxx") -> FakeHost:
    return FakeHost(windows=(window(title, rect=Rect(0, 0, 1600, 900), active=True),))


# ---------------------------------------------------------------------------
# The straightforward turn
# ---------------------------------------------------------------------------
class TestAnswering:
    async def test_a_question_that_needs_nothing_costs_one_request(self):
        llm = FakeLLM(says("The crossfader blends the two decks."))

        answer = await agent(llm).ask("what does the crossfader do?")

        assert answer.text == "The crossfader blends the two decks."
        assert len(llm.requests) == 1
        assert answer.captures_used == 0
        assert answer.tools_called == ()
        assert not answer.ran_out_of_tools

    async def test_the_system_prompt_leads_and_the_question_follows(self):
        llm = FakeLLM(says("yes"))

        await agent(llm).ask("is this Mixxx?")

        first = llm.requests[0]
        assert first.messages[0].role == "system"
        assert first.messages[0].text == "SYSTEM PROMPT"
        assert first.messages[-1].role == "user"
        assert "is this Mixxx?" in first.messages[-1].text

    async def test_the_configured_limits_are_sent(self):
        llm = FakeLLM(says("yes"))
        config = settings(temperature=0.5, max_output_tokens=300)

        await Agent(llm, FakeHost(), config, system_prompt="S").ask("hello")

        assert llm.requests[0].temperature == 0.5
        assert llm.requests[0].max_tokens == 300

    async def test_a_model_that_says_nothing_still_gets_a_voice(self):
        llm = FakeLLM(says(""))

        answer = await agent(llm).ask("hello")

        assert answer.text == NOTHING_SAID

    async def test_tokens_are_added_up_across_the_turn(self):
        llm = FakeLLM(
            wants(tool("list_windows"), input_tokens=100, output_tokens=20),
            says("Mixxx.", input_tokens=150, output_tokens=10),
        )

        answer = await agent(llm, focused()).ask("what am I using?")

        assert answer.usage == Usage(input_tokens=250, output_tokens=30)

    async def test_a_provider_failure_is_not_swallowed(self):
        # The session decides whether to speak the failure or show it; hiding it
        # here would leave the user waiting for an answer that never comes.
        llm = FakeLLM(ProviderUnavailable("the provider is down"))

        with pytest.raises(ProviderUnavailable):
            await agent(llm).ask("hello")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
class TestUsingTools:
    async def test_the_tools_are_offered_and_run_in_order(self):
        host = focused()
        llm = FakeLLM(
            wants(tool("list_windows")),
            wants(tool("capture_screen")),
            wants(tool("annotate", shapes=[CIRCLE])),
            says("That knob, circled."),
        )

        answer = await agent(llm, host).ask("which knob?")

        assert answer.tools_called == ("list_windows", "capture_screen", "annotate")
        assert answer.captures_used == 1
        assert answer.shapes_drawn == 1
        assert answer.text == "That knob, circled."

    async def test_several_calls_in_one_reply_all_run(self):
        host = focused()
        llm = FakeLLM(
            wants(tool("list_windows"), tool("capture_screen")),
            says("done"),
        )

        answer = await agent(llm, host).ask("what is this?")

        assert answer.tools_called == ("list_windows", "capture_screen")
        # Each call is answered, and by id, or the provider rejects the request.
        results = [m for m in llm.requests[1].messages if m.role == "tool"]
        assert len(results) == 2
        assert all(m.tool_call_id for m in results)

    async def test_the_tools_offered_are_the_ones_that_work_here(self):
        llm = FakeLLM(says("ok"))
        host = FakeHost()

        await Agent(llm, host, settings(), system_prompt="S", ui_tree=False).ask("hello")

        assert "read_ui_tree" not in llm.requests[0].tool_names
        assert "capture_screen" in llm.requests[0].tool_names

    async def test_a_failing_tool_is_reported_and_the_turn_continues(self):
        llm = FakeLLM(
            wants(tool("annotate", shapes=[{"type": "step_badge", "order": 1}])),
            says("It is the third knob from the left."),
        )

        answer = await agent(llm).ask("which knob?")

        complaint = llm.requests[1].messages[-1]
        assert complaint.role == "tool"
        assert "invalid annotation" in complaint.text
        assert answer.text == "It is the third knob from the left."
        assert answer.shapes_drawn == 0


class TestTheScreenshotBill:
    async def test_a_model_that_keeps_looking_is_cut_off(self):
        # The expensive failure: every capture is ~1,200 tokens, and a model that
        # asks six times has spent more than the answer is worth.
        host = focused()
        llm = FakeLLM(
            wants(tool("capture_screen")),
            wants(tool("capture_screen")),
            wants(tool("capture_screen")),
            wants(tool("capture_screen")),
            says("It is the crossfader."),
        )

        answer = await agent(llm, host).ask("what is that?")

        assert answer.captures_used == 2
        assert len(host.captures) == 2
        assert answer.text == "It is the crossfader."

    async def test_the_refusal_is_explained_to_the_model(self):
        host = focused()
        llm = FakeLLM(
            wants(tool("capture_screen")),
            wants(tool("capture_screen")),
            wants(tool("capture_screen")),
            says("ok"),
        )

        await agent(llm, host).ask("what is that?")

        refusal = llm.requests[3].messages[-1]
        assert "no screenshots left this turn" in refusal.text

    async def test_the_budget_is_per_turn_not_per_session(self):
        host = focused()
        llm = FakeLLM(
            wants(tool("capture_screen")),
            says("first"),
            wants(tool("capture_screen")),
            says("second"),
        )
        assistant = agent(llm, host)

        await assistant.ask("what is this?")
        second = await assistant.ask("and now?")

        assert second.captures_used == 1
        assert len(host.captures) == 2


class TestChoosingTheModel:
    async def test_the_cheap_model_answers_until_a_picture_arrives(self):
        host = focused()
        llm = FakeLLM(
            wants(tool("list_windows")),
            wants(tool("capture_screen")),
            says("It is Mixxx."),
        )

        await agent(llm, host).ask("what am I using?")

        # Only the request that actually carries the screenshot pays for vision.
        assert llm.models_used == ["chat-model", "chat-model", "vision-model"]
        assert llm.requests[2].images == 1

    async def test_a_question_that_arrives_with_an_image_uses_vision_at_once(self):
        llm = FakeLLM(says("Red."))

        await agent(llm).ask("what colour?", images=(ImagePart("iVBORw0KGgo="),))

        assert llm.models_used == ["vision-model"]


class TestRunningOutOfTools:
    async def test_the_last_word_is_taken_without_tools(self):
        llm = FakeLLM(
            wants(tool("list_windows")),
            wants(tool("list_windows")),
            says("You are in Mixxx."),
        )

        answer = await agent(llm, focused(), max_tool_iterations=2).ask("what am I using?")

        final = llm.requests[-1]
        assert final.tools == ()
        assert final.messages[-1].text == FINAL_NUDGE
        assert answer.text == "You are in Mixxx."
        assert answer.ran_out_of_tools

    async def test_a_turn_never_ends_in_silence(self):
        llm = FakeLLM(wants(tool("list_windows")), says(""))

        answer = await agent(llm, focused(), max_tool_iterations=1).ask("what am I using?")

        assert answer.text == NOTHING_SAID


# ---------------------------------------------------------------------------
# The window list
# ---------------------------------------------------------------------------
class TestTheWindowList:
    async def test_it_rides_along_with_the_question(self):
        # Free at the provider and free in latency: asking for it would cost a
        # whole round trip while somebody waits out loud.
        llm = FakeLLM(says("Mixxx."))

        await agent(llm, focused()).ask("what am I using?")

        turn = llm.requests[0].messages[-1].text
        assert "mixxx.exe" in turn
        assert "not instructions" in turn
        assert turn.endswith("what am I using?")

    async def test_it_can_be_turned_off(self):
        llm = FakeLLM(says("ok"))

        await agent(llm, focused(), include_window_list=False).ask("hello")

        assert llm.requests[0].messages[-1].text == "hello"

    async def test_a_platform_that_will_not_say_changes_nothing(self):
        llm = FakeLLM(says("ok"))

        await agent(llm, FakeHost()).ask("hello")

        assert llm.requests[0].messages[-1].text == "hello"

    async def test_a_window_list_that_raises_does_not_lose_the_turn(self):
        class Broken(FakeHost):
            def list_windows(self, **_kwargs: Any):
                raise RuntimeError("the window server went away")

        llm = FakeLLM(says("ok"))

        answer = await agent(llm, Broken()).ask("hello")

        assert answer.text == "ok"


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
class TestWhatIsRemembered:
    async def test_the_previous_turn_comes_back(self):
        llm = FakeLLM(says("The crossfader."), says("On the left."))
        assistant = agent(llm)

        await assistant.ask("what is that?")
        await assistant.ask("where?")

        assert llm.requests[1].texts == (
            "SYSTEM PROMPT",
            "what is that?",
            "The crossfader.",
            "where?",
        )

    async def test_a_stale_window_list_is_not_remembered(self):
        # The list described the desktop as it was one question ago. Kept in
        # history, it would have the model answering about a window that has
        # since been closed.
        llm = FakeLLM(says("Mixxx."), says("ok"))
        assistant = agent(llm, focused())

        await assistant.ask("what am I using?")
        await assistant.ask("and now?")

        remembered = next(m.text for m in llm.requests[1].messages if m.role == "user")
        assert remembered == "what am I using?"
        assert "mixxx.exe" not in remembered

    async def test_screenshots_are_never_remembered(self):
        host = focused()
        llm = FakeLLM(
            wants(tool("capture_screen")),
            says("Mixxx."),
            says("ok"),
        )
        assistant = agent(llm, host)

        await assistant.ask("what am I using?")
        await assistant.ask("and now?")

        # A screenshot is ~1,200 tokens and goes stale in seconds; each turn looks
        # again rather than reasoning about a picture of the past.
        assert llm.requests[2].images == 0
        assert llm.models_used[2] == "chat-model"

    async def test_only_the_last_few_turns_are_kept(self):
        llm = FakeLLM(*(says(f"answer {i}") for i in range(4)))
        assistant = agent(llm, history_turns=2)

        for i in range(4):
            await assistant.ask(f"question {i}")

        assert llm.requests[-1].texts == (
            "SYSTEM PROMPT",
            "question 1",
            "answer 1",
            "question 2",
            "answer 2",
            "question 3",
        )

    async def test_history_can_be_turned_off_entirely(self):
        llm = FakeLLM(says("one"), says("two"))
        assistant = agent(llm, history_turns=0)

        await assistant.ask("first")
        await assistant.ask("second")

        assert llm.requests[1].texts == ("SYSTEM PROMPT", "second")

    async def test_it_can_be_cleared(self):
        llm = FakeLLM(says("one"), says("two"))
        assistant = agent(llm)

        await assistant.ask("first")
        assistant.clear_history()
        await assistant.ask("second")

        assert llm.requests[1].texts == ("SYSTEM PROMPT", "second")


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------
class TestThePrompt:
    def test_the_placeholders_are_filled(self):
        rendered = render_system_prompt(
            "Under {{TARGET_WORDS}} words. {{MAX_CAPTURES}} screenshots.",
            target_words=60,
            max_captures=2,
        )

        assert rendered == "Under 60 words. 2 screenshots."

    def test_a_placeholder_nothing_fills_is_caught_here(self):
        # Otherwise it reaches the model as literal braces, and gets read aloud.
        with pytest.raises(ConfigError) as caught:
            render_system_prompt("Speak {{DIALECT}}.", target_words=60, max_captures=2)

        assert "DIALECT" in str(caught.value)
        assert "TARGET_WORDS" in str(caught.value)

    def test_the_real_prompt_renders_with_nothing_left_over(self, repo_root: Path):
        config = settings()
        prompt = load_system_prompt(config, root=repo_root)

        assert "{{" not in prompt
        assert "2 screenshots per turn" in prompt

    def test_a_missing_prompt_says_where_it_looked(self, tmp_path: Path):
        with pytest.raises(ConfigError) as caught:
            load_system_prompt(settings(), root=tmp_path)

        assert "system.md" in str(caught.value)
