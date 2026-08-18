"""The annotation contract: what the model may say, and what it may not.

These tests exist because the shapes come from a language model, which means the
payload is untrusted input in the ordinary security sense *and* wrong in
predictable ways -- most of all, emitting pixel coordinates where a fraction was
asked for. Every rejection here has to arrive as a message the model can act on,
not a stack trace.
"""

from __future__ import annotations

import pytest

from deskagent.overlay.shapes import (
    MAX_CALLOUT_CHARS,
    NORM_TOLERANCE,
    Arrow,
    Circle,
    ShapeError,
    parse_shapes,
)


def circle(x: float = 0.5, y: float = 0.5, **extra: object) -> dict[str, object]:
    return {"type": "circle", "target": {"type": "norm_point", "x": x, "y": y}, **extra}


def norm_rect(x: float, y: float, w: float, h: float) -> dict[str, object]:
    return {"type": "norm_rect", "x": x, "y": y, "w": w, "h": h}


class TestAccepted:
    def test_a_bare_list_of_shapes(self) -> None:
        payload = [circle(), {"type": "box", "target": {"type": "text", "query": "CUE"}}]
        assert [shape.type for shape in parse_shapes(payload)] == ["circle", "box"]

    def test_a_batch_object(self) -> None:
        shapes = parse_shapes({"shapes": [circle()], "ttl_ms": 4000})
        assert shapes[0].ttl_ms == 4000

    def test_a_shapes_own_ttl_wins_over_the_batch(self) -> None:
        shapes = parse_shapes({"shapes": [circle(ttl_ms=1000)], "ttl_ms": 4000})
        assert shapes[0].ttl_ms == 1000

    def test_every_shape_type_round_trips(self) -> None:
        payload = [
            circle(),
            {"type": "box", "target": norm_rect(0.1, 0.1, 0.2, 0.1)},
            {"type": "underline", "target": {"type": "ui_id", "id": "e42"}},
            {
                "type": "arrow",
                "start": {"type": "norm_point", "x": 0.1, "y": 0.1},
                "end": {"type": "norm_point", "x": 0.4, "y": 0.4},
            },
            {"type": "callout", "target": {"type": "text", "query": "PLAY"}, "text": "press this"},
            {"type": "spotlight", "target": norm_rect(0.2, 0.2, 0.3, 0.3)},
            {"type": "step_badge", "target": {"type": "text", "query": "LOAD"}, "number": 2},
        ]
        assert len(parse_shapes(payload)) == len(payload)

    def test_a_hair_outside_the_unit_square_is_clamped(self) -> None:
        # Models overshoot by a rounding error; refusing 1.002 would throw away a
        # perfectly good annotation.
        shapes = parse_shapes([circle(x=1.0 + NORM_TOLERANCE / 2, y=-NORM_TOLERANCE / 2)])
        target = shapes[0].target
        assert (target.x, target.y) == (1.0, 0.0)

    def test_targets_are_reported_for_layout(self) -> None:
        arrow = Arrow.model_validate(
            {
                "type": "arrow",
                "start": {"type": "norm_point", "x": 0.1, "y": 0.2},
                "end": {"type": "norm_point", "x": 0.3, "y": 0.4},
            }
        )
        assert len(arrow.targets()) == 2
        assert len(Circle.model_validate(circle()).targets()) == 1

    def test_whitespace_in_text_is_collapsed(self) -> None:
        shapes = parse_shapes(
            [{"type": "callout", "target": {"type": "text", "query": "  CUE  "}, "text": "a\n  b"}]
        )
        assert shapes[0].text == "a b"
        assert shapes[0].target.query == "CUE"


class TestRejected:
    def test_pixel_coordinates_say_so(self) -> None:
        # The failure this project was built around: the model answers in pixels.
        # Clamping 880 to 1.0 would put the circle in the corner and look deliberate.
        with pytest.raises(ShapeError) as excinfo:
            parse_shapes([circle(x=880, y=540)])
        message = str(excinfo.value)
        assert "0-1" in message
        assert "never pixels" in message

    def test_an_unknown_shape_lists_the_known_ones(self) -> None:
        with pytest.raises(ShapeError) as excinfo:
            parse_shapes([{"type": "laser", "target": {"type": "norm_point", "x": 0.5, "y": 0.5}}])
        message = str(excinfo.value)
        assert "laser" in message
        # Naming the alternatives is what turns a rejection into a retry.
        assert "circle" in message
        assert "step_badge" in message

    def test_an_unknown_target_type(self) -> None:
        with pytest.raises(ShapeError) as excinfo:
            parse_shapes([{"type": "circle", "target": {"type": "xpath", "q": "//button"}}])
        assert "norm_point" in str(excinfo.value)

    def test_a_missing_target(self) -> None:
        with pytest.raises(ShapeError):
            parse_shapes([{"type": "circle"}])

    def test_an_empty_list(self) -> None:
        with pytest.raises(ShapeError):
            parse_shapes([])

    def test_not_a_list_at_all(self) -> None:
        with pytest.raises(ShapeError):
            parse_shapes("draw a circle on the play button")

    def test_extra_keys_are_not_silently_ignored(self) -> None:
        # An invented key means the model is working from a different contract
        # than the one it was given; saying so is more useful than dropping it.
        with pytest.raises(ShapeError):
            parse_shapes([circle(colour="red")])

    def test_too_many_shapes(self) -> None:
        with pytest.raises(ShapeError) as excinfo:
            parse_shapes([circle() for _ in range(9)], max_shapes=8)
        assert "8" in str(excinfo.value)

    def test_a_zero_sized_rect(self) -> None:
        with pytest.raises(ShapeError):
            parse_shapes([{"type": "box", "target": norm_rect(0.1, 0.1, 0.0, 0.2)}])

    def test_an_overlong_callout(self) -> None:
        with pytest.raises(ShapeError):
            parse_shapes(
                [
                    {
                        "type": "callout",
                        "target": {"type": "text", "query": "CUE"},
                        "text": "x" * (MAX_CALLOUT_CHARS + 1),
                    }
                ]
            )

    def test_a_ttl_shorter_than_a_blink(self) -> None:
        with pytest.raises(ShapeError):
            parse_shapes([circle(ttl_ms=10)])

    def test_an_arrow_missing_its_end(self) -> None:
        with pytest.raises(ShapeError):
            parse_shapes([{"type": "arrow", "start": {"type": "norm_point", "x": 0.1, "y": 0.1}}])

    def test_the_message_names_the_offending_field(self) -> None:
        with pytest.raises(ShapeError) as excinfo:
            parse_shapes([{"type": "step_badge", "target": {"type": "ui_id", "id": "e1"}}])
        assert "number" in str(excinfo.value)

    def test_the_error_path_is_the_models_own_json(self) -> None:
        # A model can only fix what it can locate. The path has to read back as
        # the payload it sent, key by key, so "which x?" is never a question.
        with pytest.raises(ShapeError) as excinfo:
            parse_shapes([circle(x=2.0)])
        assert "shapes.0.circle.target.norm_point.x" in str(excinfo.value)
