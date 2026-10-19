from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from logos_contract import ModelConfig, ModelRole
from logos_engine import UsageMeter

from logos_hypothesis.llm.factory import build_llm, client_factory
from logos_hypothesis.llm.models import (
    ChatMessage,
    LLMConfigError,
    LLMRateLimited,
    LLMResponseError,
    LLMTimeout,
)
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
) -> tuple[OpenAICompatibleLLM, list[float]]:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm = OpenAICompatibleLLM(
        base_url="https://llm.test/v1",
        api_key="key",
        model=kwargs.pop("model", "m"),
        client=client,
        sleep=fake_sleep,
        **kwargs,
    )
    return llm, sleeps


async def test_successful_call_and_usage() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return ok("hello back")

    llm, _ = make_llm(handler)
    response = await llm.chat(USER, system="be brief")
    assert response.text == "hello back"
    assert (response.prompt_tokens, response.completion_tokens) == (100, 50)
    body = json.loads(seen[0].content)
    assert body["messages"][0] == {"role": "system", "content": "be brief"}
    assert seen[0].headers["authorization"] == "Bearer key"
    assert str(seen[0].url) == "https://llm.test/v1/chat/completions"


async def test_thinking_tags_are_stripped() -> None:
    llm, _ = make_llm(lambda r: ok("<think>plan</think>answer"))
    assert (await llm.chat(USER)).text == "answer"


async def test_rate_limit_is_retried_with_retry_after() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return ok()

    llm, sleeps = make_llm(handler, max_retries=3, retry_base_delay=1.0)
    assert (await llm.chat(USER)).text == "hi"
    assert attempts["n"] == 3
    assert len(sleeps) == 2 and all(s >= 7 for s in sleeps)


async def test_rate_limit_exhaustion_raises_typed_error() -> None:
    llm, _ = make_llm(lambda r: httpx.Response(429), max_retries=2)
    with pytest.raises(LLMRateLimited):
        await llm.chat(USER)


async def test_server_errors_are_retried_then_raised() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="down")

    llm, _ = make_llm(handler, max_retries=3)
    with pytest.raises(LLMResponseError) as info:
        await llm.chat(USER)
    assert info.value.status == 503 and info.value.retryable
    assert calls["n"] == 3


async def test_non_retryable_error_is_raised_immediately() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    llm, _ = make_llm(handler, max_retries=3)
    with pytest.raises(LLMResponseError) as info:
        await llm.chat(USER)
    assert info.value.status == 401 and not info.value.retryable
    assert calls["n"] == 1


async def test_overload_reported_as_400_is_treated_as_transient() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(400, text="Server is overloaded, retry later")
        return ok()

    llm, _ = make_llm(handler)
    assert (await llm.chat(USER)).text == "hi"


async def test_timeout_is_typed_and_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("too slow", request=request)

    llm, _ = make_llm(handler, max_retries=2)
    with pytest.raises(LLMTimeout):
        await llm.chat(USER)
    assert calls["n"] == 2


async def test_connection_errors_are_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    llm, _ = make_llm(handler, max_retries=2)
    with pytest.raises(LLMResponseError) as info:
        await llm.chat(USER)
    assert info.value.retryable


async def test_malformed_payloads_are_response_errors() -> None:
    llm, _ = make_llm(lambda r: httpx.Response(200, json={"choices": []}), max_retries=1)
    with pytest.raises(LLMResponseError, match="missing choices"):
        await llm.chat(USER)
    llm, _ = make_llm(lambda r: httpx.Response(200, text="<html>"), max_retries=1)
    with pytest.raises(LLMResponseError, match="non-JSON"):
        await llm.chat(USER)


async def test_json_mode_uses_response_format_or_a_system_hint() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return ok("{}")

    llm, _ = make_llm(handler, model="gpt-4o-mini")
    await llm.chat(USER, json_mode=True)
    assert bodies[-1]["response_format"] == {"type": "json_object"}

    llm, _ = make_llm(handler, model="claude-3-haiku")
    await llm.chat(USER, json_mode=True)
    assert "response_format" not in bodies[-1]
    assert bodies[-1]["messages"][0]["role"] == "system"
    assert "valid JSON only" in bodies[-1]["messages"][0]["content"]


async def test_reasoning_models_use_max_completion_tokens() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return ok()

    llm, _ = make_llm(handler, model="gpt-5.2")
    await llm.chat(USER, max_tokens=100)
    assert bodies[0]["max_completion_tokens"] >= 32768 and "max_tokens" not in bodies[0]


def sse(*chunks: Any, done: bool = True) -> httpx.Response:
    lines = [": PROCESSING"] + [f"data: {json.dumps(c)}" for c in chunks]
    text = "\n\n".join(lines + (["data: [DONE]"] if done else [])) + "\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text)


def delta(text: str, finish: str | None = None) -> dict[str, Any]:
    return {"model": "m-1", "choices": [{"delta": {"content": text}, "finish_reason": finish}]}


async def test_streamed_chunks_are_joined_with_their_usage() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        usage = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        return sse(delta('{"ok": '), delta("true}", "stop"), usage)

    llm, _ = make_llm(handler)
    response = await llm.chat(USER, json_mode=True)
    assert response.text == '{"ok": true}' and response.model == "m-1"
    assert (response.prompt_tokens, response.completion_tokens) == (100, 50)
    assert bodies[0]["stream"] is True
    assert bodies[0]["stream_options"] == {"include_usage": True}


async def test_a_stream_cut_by_the_token_limit_is_truncated() -> None:
    llm, _ = make_llm(lambda r: sse(delta("partial", "length")))
    response = await llm.chat(USER)
    assert response.text == "partial" and response.truncated


async def test_stream_errors_and_empty_streams_are_response_errors() -> None:
    failing = {"error": {"message": "provider overloaded"}, "choices": []}
    llm, _ = make_llm(lambda r: sse(delta("x"), failing), max_retries=1)
    with pytest.raises(LLMResponseError, match="provider overloaded") as info:
        await llm.chat(USER)
    assert info.value.retryable
    llm, _ = make_llm(lambda r: sse(done=True), max_retries=1)
    with pytest.raises(LLMResponseError, match="missing choices"):
        await llm.chat(USER)


def test_missing_key_fails_at_build_time() -> None:
    with pytest.raises(LLMConfigError, match="API key"):
        build_llm(model="m", base_url="https://x.test/v1", api_key="")


def test_missing_model_and_base_url_are_config_errors() -> None:
    with pytest.raises(LLMConfigError, match="model"):
        build_llm(model="", base_url="https://x.test/v1", api_key="k")
    with pytest.raises(LLMConfigError, match="base_url"):
        build_llm(model="m", base_url="", api_key="k")


def test_factory_builds_the_client() -> None:
    assert isinstance(
        build_llm(model="m", base_url="https://x.test/v1", api_key="k"), OpenAICompatibleLLM
    )


def test_the_factory_builds_the_client_from_the_run_settings() -> None:
    model = ModelConfig(
        provider="openai_compatible", base_url="https://x.test/v1", model="m", api_key="k"
    )
    metered = client_factory()(
        ModelRole.stage, model, UsageMeter(), HypothesisSettings(llm_max_retries=9)
    )
    llm = metered._inner
    assert isinstance(llm, OpenAICompatibleLLM) and llm.max_retries == 9
    assert llm.temperature == 0.4 and llm._client.timeout == httpx.Timeout(120.0)
