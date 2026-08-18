"""The system prompt and the schema must describe the same tool.

``config/prompts/system.md`` is the only place the model is told what it may
send, and :mod:`deskagent.overlay.shapes` is the only place that decides what is
accepted -- with ``extra="forbid"``, so a field the prompt invents is not merely
ignored, it fails the whole annotation. Nothing else compares the two.

That drift is real and has happened: the prompt asked for ``step_badge`` with
``order`` 1, 2, 3 while the schema has ``number``, so every numbered step the
model produced would have been rejected -- in production, on the user's screen,
with no local test able to notice.

The check is deliberately vocabulary-based rather than a fixed list of strings.
Anything the prompt writes in backticks is a name the model will try to use, so
every such name has to exist somewhere real.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from deskagent.core.tools import DRAWABLE_TARGETS, TOOL_NAMES
from deskagent.overlay.shapes import Shape, Target

# Substituted by the agent before the prompt is sent. A new placeholder that
# nothing fills reaches the model as literal braces.
PLACEHOLDERS = frozenset({"TARGET_WORDS", "MAX_CAPTURES"})

_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")


def _models(union: Any) -> tuple[Any, ...]:
    """The concrete classes behind an ``Annotated[A | B, Field(discriminator=...)]``."""
    return get_args(get_args(union)[0])


def _tags(union: Any) -> set[str]:
    return {model.model_fields["type"].default for model in _models(union)}


def _field_names(union: Any) -> set[str]:
    return {name for model in _models(union) for name in model.model_fields}


@pytest.fixture
def prompt(repo_root: Path) -> str:
    return (repo_root / "config" / "prompts" / "system.md").read_text(encoding="utf-8")


@pytest.fixture
def code_spans(prompt: str) -> list[str]:
    return _INLINE_CODE.findall(prompt)


def test_every_name_the_prompt_uses_exists_in_the_schema(code_spans):
    known = (
        set(TOOL_NAMES)
        | _tags(Shape)
        | _tags(Target)
        | _field_names(Shape)
        | _field_names(Target)
        # Shapes carry these from the base class, which is not in either union.
        | {"label", "tone", "ttl_ms", "shapes"}
    )
    used = {span for span in code_spans if _IDENTIFIER.match(span)}

    assert used, "no names found in the prompt; the extraction regex is wrong"
    unknown = sorted(used - known)
    assert unknown == [], f"the prompt names things the schema does not have: {unknown}"


def test_every_tool_the_app_offers_is_explained_to_the_model(code_spans):
    # A tool the model is handed but never told about is one it will not reach
    # for, or will reach for wrongly. ``TOOL_NAMES`` is the dispatch table.
    unmentioned = sorted(set(TOOL_NAMES) - set(code_spans))

    assert unmentioned == [], f"the prompt never mentions: {unmentioned}"


def test_every_shape_the_app_can_draw_is_offered_to_the_model(code_spans):
    # The other direction: a shape added to the schema that the prompt never
    # mentions is a feature the model will never use.
    assert _tags(Shape) <= set(code_spans)


def test_every_way_of_naming_a_target_is_offered_to_the_model(code_spans):
    # The prompt shows target types only inside example payloads, so what the
    # examples demonstrate *is* what the model will use. It must match the schema's
    # own list rather than everything the validator accepts: ``ui_id`` and ``text``
    # parse fine and resolve to nothing, and a prompt that teaches them costs a
    # round trip per pointing turn. Widening DRAWABLE_TARGETS fails this until the
    # prompt demonstrates the new kind too.
    demonstrated = {json.loads(span)["type"] for span in code_spans if span.startswith("{")}

    assert demonstrated == set(DRAWABLE_TARGETS)


def test_the_targets_the_prompt_demonstrates_are_valid(code_spans):
    adapter = TypeAdapter(Target)
    examples = [span for span in code_spans if span.startswith("{")]

    assert examples, "the prompt should show the model what a target looks like"
    for example in examples:
        payload = json.loads(example)  # a broken example teaches broken JSON
        try:
            adapter.validate_python(payload)
        except ValidationError as exc:
            pytest.fail(f"the prompt's own example is rejected: {example}\n{exc}")


def test_the_prompt_uses_only_placeholders_the_agent_fills(prompt):
    found = set(re.findall(r"\{\{(\w+)\}\}", prompt))

    assert found == PLACEHOLDERS
