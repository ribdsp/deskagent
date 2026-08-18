"""What deskagent sends to an OpenAI-compatible provider, and what it accepts back.

No network here: every test drives a fake transport, so the assertions are about
the two things that actually break in the field -- the exact JSON put on the wire,
and how a provider's bad day is turned into something sayable out loud.

The cases come from real behaviour rather than from the spec. A gateway answered a
tool call with no ``id``. LM Studio's documented base URL already ends in ``/v1``.
Models do emit truncated argument JSON. Each of those would be a broken turn with
a confusing error, so each has a test.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from deskagent.config import ProviderConfig, Settings
from deskagent.llm import backend_for
from deskagent.llm.base import (
    AuthError,
    BadRequest,
    ImagePart,
    LLMError,
    MalformedResponse,
    Message,
    ProviderUnavailable,
    RateLimited,
    ToolCall,
    ToolSpec,
)
from deskagent.llm.openai_compat import (
    OpenAICompatBackend,
    chat_url,
    to_payload_messages,
)
from deskagent.provider import RETRY_BASE_S

PIXEL = "iVBORw0KGgo="  # not a real PNG; nothing here decodes it


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
def ok(message: dict[str, Any] | None = None, **extra: Any) -> httpx.Response:
    """A 200 in the shape every compatible server uses."""
    if message is None:
        message = {"role": "assistant", "content": "hi"}
    body: dict[str, Any] = {
        "id": "chatcmpl-1",
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }
    body.update(extra)
    return httpx.Response(200, json=body)


def fail(status: int, body: Any = None, **headers: str) -> httpx.Response:
    if body is None:
        body = {"error": {"message": "something went wrong", "type": "server_error"}}
    return httpx.Response(status, json=body, headers=headers)


class Provider:
    """Answers from a script, remembers the questions, and never really sleeps.

    The last scripted answer repeats, so a retry test says "always 500" by
    passing one response rather than counting them.
    """

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses) or [ok()]
        self.requests: list[httpx.Request] = []
        self.slept: list[float] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.responses[min(len(self.requests), len(self.responses)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def sleep(self, delay: float) -> None:
        self.slept.append(delay)

    @property
    def payload(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)

    @property
    def headers(self) -> httpx.Headers:
        return self.requests[-1].headers


@asynccontextmanager
async def backend(
    provider: Provider,
    *,
    base_url: str = "https://api.example.com",
    api_key: str | None = "sk-test",
    **provider_kwargs: Any,
) -> Any:
    config = ProviderConfig(base_url=base_url, **provider_kwargs)
    transport = httpx.MockTransport(provider.handle)
    async with httpx.AsyncClient(transport=transport) as client:
        yield OpenAICompatBackend(
            config,
            api_key=api_key,
            client=client,
            sleep=provider.sleep,
        )


async def ask(llm: OpenAICompatBackend, *messages: Message, **kwargs: Any) -> Any:
    return await llm.complete(messages or (Message.user("hello"),), model="test-model", **kwargs)


# ---------------------------------------------------------------------------
# The endpoint
# ---------------------------------------------------------------------------
class TestTheEndpointUrl:
    def test_a_hosted_base_url_gets_the_full_path(self) -> None:
        assert chat_url("https://api.example.com") == "https://api.example.com/v1/chat/completions"

    def test_a_base_url_that_already_ends_in_v1_is_not_doubled(self) -> None:
        # LM Studio and llama.cpp both document the /v1 form; /v1/v1/... is a 404
        # that reads exactly like a rejected key.
        assert chat_url("http://localhost:1234/v1") == "http://localhost:1234/v1/chat/completions"

    def test_a_trailing_slash_is_not_a_configuration_error(self) -> None:
        assert chat_url("https://api.example.com/") == "https://api.example.com/v1/chat/completions"
        assert chat_url("http://localhost:1234/v1/") == "http://localhost:1234/v1/chat/completions"

    async def test_the_request_goes_where_the_url_says(self) -> None:
        provider = Provider()
        async with backend(provider, base_url="http://localhost:1234/v1") as llm:
            await ask(llm)
        assert str(provider.requests[0].url) == "http://localhost:1234/v1/chat/completions"


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
class TestWhatIsSent:
    def test_a_message_without_an_image_is_a_plain_string(self) -> None:
        # Content parts are legal, but a handful of local servers only accept the
        # string form, and there is nothing to gain by using parts here.
        payload = to_payload_messages((Message.system("be brief"), Message.user("hello")))

        assert payload == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ]

    def test_a_screenshot_travels_as_an_image_url_data_url(self) -> None:
        message = Message.user("what is this?", images=(ImagePart(PIXEL),))
        (entry,) = to_payload_messages((message,))

        assert entry["content"] == [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PIXEL}"}},
        ]

    def test_a_jpeg_keeps_its_own_media_type(self) -> None:
        message = Message.user(images=(ImagePart(PIXEL, media_type="image/jpeg"),))
        (entry,) = to_payload_messages((message,))

        assert entry["content"] == [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{PIXEL}"}}
        ]

    def test_a_tool_only_assistant_turn_sends_null_content(self) -> None:
        # "" is rejected by some servers when tool_calls is present; null is not.
        call = ToolCall("call_1", "capture_screen", {"monitor": 0}, raw_arguments='{"monitor": 0}')
        (entry,) = to_payload_messages((Message.assistant(tool_calls=(call,)),))

        assert entry["content"] is None
        assert entry["tool_calls"] == [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "capture_screen", "arguments": '{"monitor": 0}'},
            }
        ]

    def test_a_broken_tool_call_is_replayed_exactly_as_the_model_said_it(self) -> None:
        # The history the model reads has to match the history it produced, or the
        # correction it is being asked for makes no sense.
        broken = ToolCall("call_1", "annotate", raw_arguments='{"shapes": [', error="bad json")
        (entry,) = to_payload_messages((Message.assistant(tool_calls=(broken,)),))

        assert entry["tool_calls"][0]["function"]["arguments"] == '{"shapes": ['

    def test_a_tool_result_with_a_screenshot_becomes_two_messages(self) -> None:
        # The OpenAI schema says a tool message's content is a string, so the
        # picture follows as the next user turn instead of being dropped.
        result = Message.tool_result(
            "call_1",
            "captured monitor 0",
            name="capture_screen",
            images=(ImagePart(PIXEL),),
        )
        tool_entry, user_entry = to_payload_messages((result,))

        assert tool_entry == {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "captured monitor 0",
        }
        assert user_entry["role"] == "user"
        assert user_entry["content"][0]["text"] == "Result of capture_screen:"
        assert user_entry["content"][1]["type"] == "image_url"

    def test_a_silent_tool_still_says_something(self) -> None:
        # An empty content field on a tool message is a 400 on several providers.
        (entry,) = to_payload_messages((Message.tool_result("call_1", ""),))

        assert entry["content"] == "(no output)"

    async def test_tools_are_offered_with_automatic_choice(self) -> None:
        provider = Provider()
        spec = ToolSpec("capture_screen", "Take one screenshot", {"type": "object"})
        async with backend(provider) as llm:
            await llm.complete(
                (Message.user("hi"),), model="test-model", tools=(spec,), temperature=0.2
            )

        assert provider.payload["tool_choice"] == "auto"
        assert provider.payload["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "capture_screen",
                    "description": "Take one screenshot",
                    "parameters": {"type": "object"},
                },
            }
        ]
        assert provider.payload["temperature"] == 0.2

    async def test_nothing_optional_is_sent_when_nothing_optional_was_asked_for(self) -> None:
        # A stray "tools": [] or "temperature": null is a 400 on stricter servers.
        provider = Provider()
        async with backend(provider) as llm:
            await ask(llm)

        assert set(provider.payload) == {"model", "messages"}

    async def test_the_key_is_sent_as_a_bearer_token(self) -> None:
        provider = Provider()
        async with backend(provider, api_key="sk-secret") as llm:
            await ask(llm)

        assert provider.headers["authorization"] == "Bearer sk-secret"
        assert "deskagent/" in provider.headers["user-agent"]

    async def test_a_gateways_own_header_is_sent_too(self) -> None:
        provider = Provider()
        async with backend(provider, headers={"x-gateway": "deskagent"}) as llm:
            await ask(llm)

        assert provider.headers["x-gateway"] == "deskagent"


class TestTheKey:
    async def test_a_missing_key_is_named_before_a_request_is_wasted(self) -> None:
        provider = Provider()
        async with backend(provider, api_key=None) as llm:
            with pytest.raises(AuthError) as caught:
                await ask(llm)

        assert provider.requests == []
        # The user has to know which variable to set, and hear it in one sentence.
        assert "DESKAGENT_API_KEY" in str(caught.value)
        assert "DESKAGENT_API_KEY" in caught.value.spoken()

    async def test_a_local_model_needs_no_key(self) -> None:
        provider = Provider()
        async with backend(provider, base_url="http://localhost:1234/v1", api_key=None) as llm:
            await ask(llm)

        assert len(provider.requests) == 1
        assert "authorization" not in provider.headers


# ---------------------------------------------------------------------------
# The reply
# ---------------------------------------------------------------------------
class TestWhatIsRead:
    async def test_text_usage_and_model_are_all_kept(self) -> None:
        provider = Provider(
            ok(
                {"role": "assistant", "content": "  That is the crossfader.  "},
                usage={"prompt_tokens": 1230, "completion_tokens": 42},
                model="deskagent/claude-sonnet-5",
            )
        )
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert reply.text == "That is the crossfader."
        assert reply.finish_reason == "stop"
        assert reply.usage.input_tokens == 1230
        assert reply.usage.total == 1272
        assert reply.model == "deskagent/claude-sonnet-5"
        assert not reply.wants_tools

    async def test_content_sent_as_parts_is_read_as_text(self) -> None:
        provider = Provider(
            ok({"role": "assistant", "content": [{"type": "text", "text": "hello"}]})
        )
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert reply.text == "hello"

    async def test_a_tool_call_arrives_parsed(self) -> None:
        provider = Provider(
            ok(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "annotate",
                                "arguments": '{"shapes": [{"type": "circle"}]}',
                            },
                        }
                    ],
                }
            )
        )
        async with backend(provider) as llm:
            reply = await ask(llm)

        (call,) = reply.tool_calls
        assert reply.wants_tools
        assert (call.id, call.name) == ("call_abc", "annotate")
        assert call.arguments == {"shapes": [{"type": "circle"}]}
        assert call.is_valid

    async def test_a_call_without_an_id_still_gets_one(self) -> None:
        # Observed from a gateway on a single-call reply. A tool result is
        # addressed by id, so an empty one loses the answer.
        provider = Provider(
            ok(
                {
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": "list_windows", "arguments": "{}"}}],
                }
            )
        )
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert reply.tool_calls[0].id == "call_0"
        assert reply.tool_calls[0].arguments == {}

    async def test_a_call_with_no_arguments_at_all_is_not_an_error(self) -> None:
        provider = Provider(
            ok(
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c1", "function": {"name": "list_windows"}}],
                }
            )
        )
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert reply.tool_calls[0].is_valid
        assert reply.tool_calls[0].arguments == {}

    async def test_arguments_sent_as_an_object_are_accepted(self) -> None:
        provider = Provider(
            ok(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "annotate", "arguments": {"ttl_ms": 500}}}
                    ],
                }
            )
        )
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert reply.tool_calls[0].arguments == {"ttl_ms": 500}

    async def test_truncated_argument_json_is_reported_not_raised(self) -> None:
        # Raising would end the turn. The complaint goes back as the tool result
        # so the model can send the call again.
        provider = Provider(
            ok(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "annotate", "arguments": '{"shapes": ['}}
                    ],
                }
            )
        )
        async with backend(provider) as llm:
            reply = await ask(llm)

        (call,) = reply.tool_calls
        assert not call.is_valid
        assert "annotate" in call.error
        assert call.raw_arguments == '{"shapes": ['
        assert call.arguments == {}

    async def test_arguments_that_are_not_an_object_are_reported(self) -> None:
        provider = Provider(
            ok(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "annotate", "arguments": "[]"}}
                    ],
                }
            )
        )
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert not reply.tool_calls[0].is_valid
        assert "must be a JSON object" in reply.tool_calls[0].error

    async def test_a_nameless_call_is_dropped(self) -> None:
        # There is nothing to dispatch and nothing to complain about usefully.
        provider = Provider(
            ok({"role": "assistant", "content": "hi", "tool_calls": [{"id": "c1"}, "junk"]})
        )
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert reply.tool_calls == ()

    async def test_a_reply_with_no_choices_is_a_malformed_reply(self) -> None:
        # This is how a filtered prompt or a provider-side refusal arrives.
        provider = Provider(httpx.Response(200, json={"error": {"message": "filtered"}}))
        async with backend(provider) as llm:
            with pytest.raises(MalformedResponse) as caught:
                await ask(llm)

        assert "filtered" in str(caught.value)

    async def test_a_body_that_is_not_json_is_a_malformed_reply(self) -> None:
        # A proxy or captive portal answering 200 with HTML.
        provider = Provider(httpx.Response(200, text="<html>hello</html>"))
        async with backend(provider) as llm:
            with pytest.raises(MalformedResponse):
                await ask(llm)

    async def test_nonsense_token_counts_do_not_break_the_reply(self) -> None:
        provider = Provider(ok(usage={"prompt_tokens": None, "completion_tokens": "many"}))
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert reply.usage.total == 0


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------
class TestWhenTheProviderSaysNo:
    async def test_a_rejected_key_is_not_retried(self) -> None:
        provider = Provider(fail(401, {"error": {"message": "invalid api key"}}))
        async with backend(provider) as llm:
            with pytest.raises(AuthError) as caught:
                await ask(llm)

        assert len(provider.requests) == 1
        assert provider.slept == []
        assert "invalid api key" in str(caught.value)
        assert caught.value.status == 401

    async def test_a_bad_request_is_never_retried(self) -> None:
        # A 400 means deskagent built the request wrong; three copies of the same
        # mistake only make the log harder to read.
        provider = Provider(fail(400, {"error": {"message": "unsupported image"}}))
        async with backend(provider) as llm:
            with pytest.raises(BadRequest):
                await ask(llm)

        assert len(provider.requests) == 1

    async def test_a_404_blames_the_base_url_because_that_is_usually_true(self) -> None:
        provider = Provider(fail(404, {"error": {"message": "not found"}}))
        async with backend(provider) as llm:
            with pytest.raises(BadRequest) as caught:
                await ask(llm)

        assert "base_url" in caught.value.spoken()

    async def test_rate_limiting_is_retried_and_then_succeeds(self) -> None:
        provider = Provider(fail(429, **{"retry-after": "2"}), ok())
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert reply.text == "hi"
        assert len(provider.requests) == 2
        assert provider.slept == [2.0]  # the provider's own number, honoured exactly

    async def test_a_rate_limit_that_never_clears_is_raised_as_one(self) -> None:
        provider = Provider(fail(429, **{"retry-after": "1"}))
        async with backend(provider, max_retries=1) as llm:
            with pytest.raises(RateLimited) as caught:
                await ask(llm)

        assert caught.value.retry_after_s == 1.0
        assert caught.value.retryable  # the agent may decide to ask again later

    async def test_an_absurd_retry_after_is_ignored_rather_than_obeyed(self) -> None:
        # Holding the microphone open for an hour is not an option; back off
        # normally and give up quickly instead.
        provider = Provider(fail(429, **{"retry-after": "3600"}), ok())
        async with backend(provider) as llm:
            await ask(llm)

        assert 0 < provider.slept[0] < RETRY_BASE_S * 2

    async def test_a_retry_after_date_falls_back_to_backoff(self) -> None:
        provider = Provider(fail(429, **{"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}), ok())
        async with backend(provider) as llm:
            await ask(llm)

        assert provider.slept and provider.slept[0] > 0

    async def test_a_broken_provider_is_tried_exactly_as_often_as_configured(self) -> None:
        provider = Provider(fail(503))
        async with backend(provider, max_retries=2) as llm:
            with pytest.raises(ProviderUnavailable):
                await ask(llm)

        assert len(provider.requests) == 3  # the first try plus two retries
        assert len(provider.slept) == 2

    async def test_retries_can_be_turned_off(self) -> None:
        provider = Provider(fail(503))
        async with backend(provider, max_retries=0) as llm:
            with pytest.raises(ProviderUnavailable):
                await ask(llm)

        assert len(provider.requests) == 1

    async def test_backoff_grows_between_attempts(self) -> None:
        provider = Provider(fail(500))
        async with backend(provider, max_retries=2) as llm:
            with pytest.raises(ProviderUnavailable):
                await ask(llm)

        first, second = provider.slept
        assert second > first

    async def test_an_unreachable_host_is_a_provider_problem(self) -> None:
        provider = Provider(httpx.ConnectError("getaddrinfo failed"), ok())
        async with backend(provider) as llm:
            reply = await ask(llm)

        assert reply.text == "hi"  # the retry got through

    async def test_an_unreachable_host_names_the_host_not_the_key(self) -> None:
        provider = Provider(httpx.ConnectError("getaddrinfo failed"))
        async with backend(provider, base_url="https://api.example.com", max_retries=0) as llm:
            with pytest.raises(ProviderUnavailable) as caught:
                await ask(llm)

        assert "api.example.com" in str(caught.value)

    async def test_the_retry_sends_the_same_request(self) -> None:
        provider = Provider(fail(503), ok())
        async with backend(provider) as llm:
            await ask(llm, Message.user("what is this?"))

        first, second = (json.loads(request.content) for request in provider.requests)
        assert first == second

    async def test_an_html_error_page_is_excerpted_not_pasted(self) -> None:
        provider = Provider(httpx.Response(502, text="<html>" + "x" * 5000 + "</html>"))
        async with backend(provider, max_retries=0) as llm:
            with pytest.raises(ProviderUnavailable) as caught:
                await ask(llm)

        assert len(str(caught.value)) < 500

    async def test_an_error_body_in_the_other_common_shape_is_still_read(self) -> None:
        # Some gateways answer {"message": "..."} with no "error" wrapper.
        provider = Provider(fail(400, {"message": "model not found"}))
        async with backend(provider) as llm:
            with pytest.raises(BadRequest) as caught:
                await ask(llm)

        assert "model not found" in str(caught.value)

    async def test_an_error_that_is_a_plain_string_is_still_read(self) -> None:
        # llama.cpp and a few gateways answer {"error": "..."} rather than an
        # object, and the message is the only useful thing in the response.
        provider = Provider(fail(400, {"error": "context is full"}))
        async with backend(provider) as llm:
            with pytest.raises(BadRequest) as caught:
                await ask(llm)

        assert "context is full" in str(caught.value)

    async def test_an_error_body_that_is_a_json_list_is_not_a_crash(self) -> None:
        provider = Provider(httpx.Response(400, json=[{"message": "nope"}]))
        async with backend(provider) as llm:
            with pytest.raises(BadRequest):
                await ask(llm)

    async def test_a_reply_that_is_a_json_list_is_a_malformed_reply(self) -> None:
        # A 200 carrying a list happens behind gateways that batch; there is no
        # completion in it, and saying which shape arrived is what makes it
        # reportable rather than an AttributeError three frames later.
        provider = Provider(httpx.Response(200, json=[{"choices": []}]))
        async with backend(provider) as llm:
            with pytest.raises(MalformedResponse) as caught:
                await ask(llm)

        assert "list" in str(caught.value)

    async def test_every_failure_can_be_said_in_one_sentence(self) -> None:
        # The answer is spoken, so an error has to be too.
        for response in (fail(401), fail(400), fail(404), fail(429), fail(500)):
            provider = Provider(response)
            async with backend(provider, max_retries=0) as llm:
                with pytest.raises(LLMError) as caught:
                    await ask(llm)
            spoken = caught.value.spoken()
            assert spoken and len(spoken) < 120


class TestAKnobTheModelRefuses:
    """A 400 about ``temperature`` must not cost the user their question.

    Observed live: a gateway answered ``temperature is deprecated for this
    model`` with a 400 and killed the turn. The setting was deskagent's default,
    not something the user asked for, so the request is worth repeating without
    it -- unlike a 400 about the messages, which is a real bug.
    """

    async def test_the_question_is_asked_again_without_it(self) -> None:
        provider = Provider(
            fail(400, {"error": {"message": "`temperature` is deprecated for this model."}}),
            ok(),
        )
        async with backend(provider) as llm:
            reply = await ask(llm, temperature=0.2, max_tokens=900)

        assert reply.text == "hi"
        assert len(provider.requests) == 2
        assert "temperature" not in provider.payload
        assert provider.payload["max_tokens"] == 900  # only the refused one goes
        assert provider.slept == []  # a refusal is not a rate limit; no backoff

    async def test_a_second_refusal_drops_the_second_knob(self) -> None:
        # Newer models reject max_tokens too, wanting max_completion_tokens. The
        # cost cap is worth having, but not at the price of the whole answer.
        provider = Provider(
            fail(400, {"error": {"message": "unsupported parameter: temperature"}}),
            fail(400, {"error": {"message": "'max_tokens' is not supported with this model"}}),
            ok(),
        )
        async with backend(provider) as llm:
            reply = await ask(llm, temperature=0.2, max_tokens=900)

        assert reply.text == "hi"
        assert len(provider.requests) == 3
        assert "max_tokens" not in provider.payload

    async def test_dropping_one_is_said_in_the_log(self, caplog) -> None:
        # Silently answering at a temperature the user did not choose is fine;
        # silently doing it without a trace in the log is not.
        provider = Provider(fail(400, {"error": {"message": "temperature not allowed"}}), ok())
        with caplog.at_level(logging.INFO, logger="deskagent.llm.openai_compat"):
            async with backend(provider) as llm:
                await ask(llm, temperature=0.2)

        assert "temperature" in caplog.text

    async def test_the_refusal_is_remembered_instead_of_paid_for_again(self) -> None:
        # One turn is four or five requests. Buying the same 400 each time is
        # seconds of silence with somebody waiting to be answered out loud.
        provider = Provider(fail(400, {"error": {"message": "temperature is deprecated"}}), ok())
        async with backend(provider) as llm:
            await ask(llm, temperature=0.2)
            await ask(llm, temperature=0.2)

        assert len(provider.requests) == 3  # the 400 once, then two clean requests
        assert "temperature" not in provider.payload

    async def test_a_different_model_is_not_punished_for_it(self) -> None:
        # deskagent runs two models -- one for pictures, a cheaper one for words --
        # and only one of them may be fussy.
        provider = Provider(fail(400, {"error": {"message": "temperature is deprecated"}}), ok())
        async with backend(provider) as llm:
            await llm.complete((Message.user("hi"),), model="fussy", temperature=0.2)
            await llm.complete((Message.user("hi"),), model="easygoing", temperature=0.2)

        assert provider.payload["temperature"] == 0.2

    async def test_a_400_about_anything_else_still_fails_loudly(self) -> None:
        # "unsupported image" is deskagent's bug. Retrying without a knob would
        # hide it behind a second identical failure.
        provider = Provider(fail(400, {"error": {"message": "unsupported image"}}))
        async with backend(provider) as llm:
            with pytest.raises(BadRequest):
                await ask(llm, temperature=0.2)

        assert len(provider.requests) == 1

    async def test_a_knob_that_was_never_sent_is_not_hunted_for(self) -> None:
        # The provider blaming temperature when none was sent means something
        # else is wrong; looping on it would just repeat the same request.
        provider = Provider(fail(400, {"error": {"message": "temperature is deprecated"}}))
        async with backend(provider) as llm:
            with pytest.raises(BadRequest):
                await ask(llm)

        assert len(provider.requests) == 1


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------
class TestChoosingTheBackend:
    def test_the_configured_provider_is_the_one_built(self) -> None:
        settings = Settings()
        llm = backend_for(settings)

        assert isinstance(llm, OpenAICompatBackend)
        assert llm.name == "openai_compat"

    def test_a_provider_with_no_backend_yet_says_so_plainly(self) -> None:
        settings = Settings.model_validate({"provider": {"kind": "anthropic"}})

        with pytest.raises(NotImplementedError) as caught:
            backend_for(settings)

        assert "openai_compat" in str(caught.value)

    async def test_a_borrowed_client_is_not_closed_by_the_backend(self) -> None:
        # The app shares one client; a backend closing it would break the next one.
        client = httpx.AsyncClient(transport=httpx.MockTransport(Provider().handle))
        llm = OpenAICompatBackend(ProviderConfig(), api_key="k", client=client)

        await llm.aclose()
        assert not client.is_closed
        await client.aclose()

    async def test_a_client_the_backend_made_is_closed(self) -> None:
        llm = OpenAICompatBackend(ProviderConfig(), api_key="k")

        await llm.aclose()
        assert llm._client.is_closed
