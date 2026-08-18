"""The event bus, and the promise that a broken listener cannot lose a turn.

The interesting case is not fan-out -- that is four lines of code -- but what
happens when a subscriber misbehaves: a transcript window closed by the user, a
speaker with no audio device, a listener that unsubscribes itself while being
notified. Each of those raising or resizing the list mid-loop would cost the user
the answer they are waiting for, so each has a test.
"""

from __future__ import annotations

import logging

import pytest

from deskagent.core.agent import Answer
from deskagent.core.events import (
    Answered,
    Asked,
    Event,
    EventBus,
    Failed,
    SessionState,
    StateChanged,
)
from deskagent.llm.base import Usage
from deskagent.ui.orb import OrbState


class TestFanOut:
    def test_every_listener_hears_every_event(self):
        bus = EventBus()
        first: list[Event] = []
        second: list[Event] = []
        bus.subscribe(first.append)
        bus.subscribe(second.append)

        bus.emit(Asked("what is this?"))

        assert first == second == [Asked("what is this?")]

    def test_listeners_are_called_in_the_order_they_subscribed(self):
        # The orb should change before the transcript writes: the user is looking
        # at the orb, and it is what tells them the question was heard at all.
        bus = EventBus()
        order: list[str] = []
        bus.subscribe(lambda _e: order.append("orb"))
        bus.subscribe(lambda _e: order.append("transcript"))

        bus.emit(Asked("hello"))

        assert order == ["orb", "transcript"]

    def test_emitting_with_nobody_listening_is_fine(self):
        # The `ask` command runs with no UI subscribed at all.
        EventBus().emit(Asked("hello"))

    def test_unsubscribing_stops_the_events(self):
        bus = EventBus()
        seen: list[Event] = []
        unsubscribe = bus.subscribe(seen.append)

        bus.emit(Asked("first"))
        unsubscribe()
        bus.emit(Asked("second"))

        assert seen == [Asked("first")]

    def test_unsubscribing_twice_is_not_an_error(self):
        bus = EventBus()
        unsubscribe = bus.subscribe(lambda _e: None)

        unsubscribe()
        unsubscribe()

        assert bus.listeners == []


class TestABrokenListener:
    def test_one_that_raises_does_not_stop_the_others(self, caplog):
        # A closed transcript window must not cost the user the spoken answer.
        bus = EventBus()
        seen: list[Event] = []

        def broken(_event: Event) -> None:
            raise RuntimeError("the window was deleted")

        bus.subscribe(broken)
        bus.subscribe(seen.append)

        with caplog.at_level(logging.WARNING):
            bus.emit(Asked("hello"))

        assert seen == [Asked("hello")]
        assert "event listener failed" in caplog.text

    def test_one_that_raises_stays_subscribed(self):
        # Dropping it would silently disable the orb after one bad repaint.
        bus = EventBus()
        calls: list[int] = []

        def flaky(_event: Event) -> None:
            calls.append(1)
            raise RuntimeError("not today")

        bus.subscribe(flaky)

        bus.emit(Asked("first"))
        bus.emit(Asked("second"))

        assert len(calls) == 2

    def test_one_that_unsubscribes_itself_does_not_skip_the_next(self):
        # Iterating the live list would shorten it under the loop and the
        # listener after it would never be called.
        bus = EventBus()
        seen: list[Event] = []

        def once(event: Event) -> None:
            seen.append(event)
            unsubscribe()

        unsubscribe = bus.subscribe(once)
        bus.subscribe(seen.append)

        bus.emit(Asked("hello"))

        assert len(seen) == 2
        assert len(bus.listeners) == 1


class TestTheEvents:
    def test_an_answer_can_be_read_without_unpacking_it(self):
        answered = Answered(Answer(text="The crossfader.", usage=Usage(input_tokens=10)))

        assert answered.text == "The crossfader."

    def test_a_failure_says_one_thing_out_loud_and_another_to_the_log(self):
        # "HTTP 401 from api.example.com" is useless to somebody holding a mouse.
        failed = Failed("I could not reach the model.", detail="AuthError: HTTP 401")

        assert failed.spoken == "I could not reach the model."
        assert failed.text == "AuthError: HTTP 401"

    def test_a_failure_with_no_detail_falls_back_to_what_was_spoken(self):
        failed = Failed("Still working on the last question.")

        assert failed.text == "Still working on the last question."

    def test_a_state_change_carries_what_it_came_from(self):
        # The orb animates between states, so it needs the one it is leaving.
        change = StateChanged(SessionState.THINKING, SessionState.IDLE)

        assert change.state is SessionState.THINKING
        assert change.previous is SessionState.IDLE

    def test_events_are_frozen(self):
        # A listener that mutated the event would change what later listeners see.
        with pytest.raises((AttributeError, TypeError)):
            Asked("hello").question = "something else"  # type: ignore[misc]

    def test_every_session_state_is_one_the_orb_can_draw(self):
        # A state the orb cannot show is a state the user cannot be told about.
        drawable = {state.value for state in OrbState}

        assert {state.value for state in SessionState} <= drawable
