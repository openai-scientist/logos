from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from logos_contract import ModelConfig, ModelRole
from logos_engine import LLMConfig, ProviderRejected, ProviderUnavailable, UsageMeter

from logos_hypothesis.llm.factory import build_llm, client_factory
from logos_hypothesis.llm.models import ChatMessage, LLMConfigError, LLMResponseError
from logos_hypothesis.llm.openai_compatible import OpenAICompatibleLLM
from logos_hypothesis.settings import HypothesisSettings

USER = [ChatMessage.user("hello")]


def ok(text: str = "hi", **extra: Any) -> httpx.Response:
    body = {
        "model": "m",
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        **extra,
    }
    return httpx.Response(200, json=body)


def make_llm(
    handler: Callable[[httpx.Request], httpx.Response], **kwargs: Any
) -> OpenAICompatibleLLM:
    kwargs.setdefault("retry_base_delay", 0)
    return build_llm(
        model=kwargs.pop("model", "m"),
        base_url="https://llm.test/v1",
        api_key="key",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


async def test_successful_call_and_usage() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return ok("hello back")

    response = await make_llm(handler).chat(USER, system="be brief")
    assert response.text == "hello back"
    assert (response.prompt_tokens, response.completion_tokens) == (100, 50)
    body = json.loads(seen[0].content)
    assert body["messages"][0] == {"role": "system", "content": "be brief"}
    assert seen[0].headers["authorization"] == "Bearer key"
    assert str(seen[0].url) == "https://llm.test/v1/chat/completions"


async def test_thinking_tags_are_stripped() -> None:
    assert (await make_llm(lambda r: ok("<think>plan</think>answer")).chat(USER)).text == "answer"


async def test_per_call_max_tokens_and_temperature_are_sent() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return ok()

    await make_llm(handler).chat(USER, max_tokens=77, temperature=0.9)
    assert (bodies[0]["max_tokens"], bodies[0]["temperature"]) == (77, 0.9)
    assert "response_format" not in bodies[0] and "tools" not in bodies[0]


async def test_chat_json_mode_sends_response_format() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return ok("{}")

    await make_llm(handler, model="gpt-4o-mini").chat(USER, json_mode=True)
    assert bodies[-1]["response_format"] == {"type": "json_object"}
    await make_llm(handler, model="gpt-4o-mini").chat(USER)
    assert "response_format" not in bodies[-1]


async def test_no_response_format_prefix_is_respected() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return ok("{}")

    await make_llm(handler, model="claude-3-haiku").chat(USER, json_mode=True)
    assert "response_format" not in bodies[-1]
    assert bodies[-1]["messages"][0]["role"] == "system"
    assert "valid JSON only" in bodies[-1]["messages"][0]["content"]
    await make_llm(handler, model="deepseek-chat").chat(USER, system="sys", json_mode=True)
    first = bodies[-1]["messages"][0]["content"]
    assert first.startswith("You MUST respond") and first.endswith("sys")


async def test_provider_unavailable_propagates_through_chat() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="down")

    llm = make_llm(handler, max_retries=2)
    with pytest.raises(ProviderUnavailable):
        await llm.chat(USER)
    assert calls["n"] == 3


async def test_connection_errors_are_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderUnavailable):
        await make_llm(handler, max_retries=1).chat(USER)


async def test_rejected_maps_to_llm_response_error() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    with pytest.raises(LLMResponseError) as info:
        await make_llm(handler, max_retries=3).chat(USER)
    assert not info.value.retryable and isinstance(info.value.__cause__, ProviderRejected)
    assert calls["n"] == 1


async def test_malformed_maps_to_llm_response_error() -> None:
    with pytest.raises(LLMResponseError, match="malformed"):
        await make_llm(lambda r: httpx.Response(200, json={"choices": []})).chat(USER)
    with pytest.raises(LLMResponseError, match="malformed"):
        await make_llm(lambda r: httpx.Response(200, text="<html>")).chat(USER)


async def test_a_streamed_answer_is_parsed() -> None:
    chunks = [
        {"choices": [{"delta": {"content": '{"ok": '}}]},
        {"choices": [{"delta": {"content": "true}"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    ]
    text = "\n\n".join([": PROCESSING"] + [f"data: {json.dumps(c)}" for c in chunks])
    text += "\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text)

    response = await make_llm(handler).chat(USER, json_mode=True)
    assert response.text == '{"ok": true}'
    assert (response.prompt_tokens, response.completion_tokens) == (7, 3)


async def test_complete_passes_tools_unmetered() -> None:
    bodies: list[dict[str, Any]] = []
    reported: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return ok("done")

    llm = make_llm(handler)
    llm._client.on_call = reported.append
    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
            },
        }
    ]
    reply = llm.complete([{"role": "user", "content": "x"}], tools)
    assert reply.content == "done" and reply.usage and reply.usage.input_tokens == 100
    assert bodies[0]["tools"] == tools and bodies[0]["tool_choice"] == "auto"
    assert reported == []
    llm.complete([{"role": "user", "content": "x"}], tools, tool_choice="required")
    assert bodies[1]["tool_choice"] == "required"


def test_missing_key_fails_at_build_time() -> None:
    with pytest.raises(LLMConfigError, match="API key"):
        build_llm(model="m", base_url="https://x.test/v1", api_key="")


def test_missing_model_and_base_url_are_config_errors() -> None:
    with pytest.raises(LLMConfigError, match="model"):
        build_llm(model="", base_url="https://x.test/v1", api_key="k")
    with pytest.raises(LLMConfigError, match="base_url"):
        build_llm(model="m", base_url="", api_key="k")


def test_factory_builds_the_client() -> None:
    llm = build_llm(model="m", base_url="https://x.test/v1", api_key="k")
    assert isinstance(llm, OpenAICompatibleLLM)


def _model(**extra: Any) -> ModelConfig:
    return ModelConfig(
        provider="openai_compatible",
        base_url="https://x.test/v1",
        model="m",
        api_key="k",
        **({"extra": extra} if extra else {}),
    )


def test_the_factory_uses_the_engine_defaults() -> None:
    llm = client_factory()(ModelRole.stage, _model(), UsageMeter(), HypothesisSettings())
    assert isinstance(llm, OpenAICompatibleLLM)
    assert (llm.cfg.timeout_sec, llm.cfg.max_retries, llm.cfg.retry_budget_sec) == (
        LLMConfig.model_fields["timeout_sec"].default,
        LLMConfig.model_fields["max_retries"].default,
        LLMConfig.model_fields["retry_budget_sec"].default,
    )
    assert llm.temperature == LLMConfig.model_fields["temperature"].default


def test_model_config_extra_sets_the_timeout_and_retries() -> None:
    model = _model(timeout_sec=33.0, max_retries=9, temperature=0.1, max_tokens=999)
    llm = client_factory()(ModelRole.review, model, UsageMeter(), HypothesisSettings())
    assert (llm.cfg.timeout_sec, llm.cfg.max_retries) == (33.0, 9)
    assert (llm.temperature, llm.max_tokens) == (0.1, 999)
    assert llm._client.max_attempts == 10 and llm._client.role == "review"


def test_an_invalid_extra_is_a_config_error() -> None:
    with pytest.raises(LLMConfigError, match="max_retries"):
        client_factory()(
            ModelRole.stage, _model(max_retries=-1), UsageMeter(), HypothesisSettings()
        )


async def test_the_engine_client_charges_the_meter_once() -> None:
    usage = UsageMeter()
    llm = build_llm(
        model="m",
        base_url="https://x.test/v1",
        api_key="k",
        transport=httpx.MockTransport(lambda r: ok()),
        usage=usage,
        role="review",
    )
    await llm.chat(USER)
    assert usage.snapshot() == {
        "review": {"input_tokens": 100, "output_tokens": 50, "cached_tokens": 0}
    }


async def test_length_finish_reason_marks_response_truncated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "model": "m",
            "choices": [{"message": {"content": "cut"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        }
        return httpx.Response(200, json=body)

    response = await make_llm(handler).chat(USER)
    assert (response.finish_reason, response.truncated) == ("length", True)
    done = await make_llm(lambda r: ok()).chat(USER)
    assert (done.finish_reason, done.truncated) == ("stop", False)


def _wire(system: str | None = "sys") -> list[dict[str, Any]]:
    return ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": "hello"}
    ]


def test_complete_serves_a_text_call_like_chat() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return ok("<think>plan</think>{}")

    llm = make_llm(handler, model="gpt-4o-mini")
    reply = llm.complete(
        _wire(), [], response_format={"type": "json_object"}, max_tokens=77, temperature=0.9
    )
    assert reply.content == "{}" and reply.usage is not None
    assert bodies[0]["response_format"] == {"type": "json_object"}
    assert (bodies[0]["max_tokens"], bodies[0]["temperature"]) == (77, 0.9)
    assert "tools" not in bodies[0]
    llm.complete(_wire(), [])
    assert "response_format" not in bodies[-1]


def test_complete_uses_the_json_hint_for_a_model_without_response_format() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return ok("{}")

    messages = _wire()
    make_llm(handler, model="deepseek-chat").complete(
        messages, [], response_format={"type": "json_object"}
    )
    assert "response_format" not in bodies[-1]
    first = bodies[-1]["messages"][0]["content"]
    assert first.startswith("You MUST respond") and first.endswith("sys")
    assert messages[0]["content"] == "sys"  # the caller's messages stay as they were
    make_llm(handler, model="claude-3-haiku").complete(
        _wire(None), [], response_format={"type": "json_object"}
    )
    assert bodies[-1]["messages"][0]["role"] == "system"


def test_complete_keeps_thinking_tags_when_tools_are_sent() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    reply = make_llm(lambda r: ok("<think>plan</think>x")).complete(_wire(), tools)
    assert reply.content == "<think>plan</think>x"
