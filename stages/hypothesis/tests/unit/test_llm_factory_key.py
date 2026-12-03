"""The run's key is the only key; the environment is never read."""

import json

import httpx
import pytest

from logos_hypothesis.llm.factory import build_llm
from logos_hypothesis.llm.models import LLMConfigError


def test_build_llm_uses_explicit_key_without_env(monkeypatch):
    monkeypatch.delenv("HYPOTHESIS_LLM_API_KEY", raising=False)
    client = build_llm(model="stage", base_url="http://model.test", api_key="sk-x")
    assert client._client._http.headers["authorization"] == "Bearer sk-x"
    client.close()


def test_empty_key_does_not_fall_back_to_env(monkeypatch):
    monkeypatch.setenv("HYPOTHESIS_LLM_API_KEY", "fixture-env-key")
    with pytest.raises(LLMConfigError):
        build_llm(model="stage", base_url="http://model.test", api_key="")


def test_a_reading_call_sends_its_own_reply_cap_and_effort():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = build_llm(
        model="cx/gpt-6-luna",
        base_url="http://model.test",
        api_key="sk-x",
        transport=httpx.MockTransport(handler),
    )
    client.complete(
        [{"role": "user", "content": "q"}], [], max_output_tokens=4096, reasoning_effort="low"
    )
    client.close()
    assert sent[0]["max_completion_tokens"] == 4096
    assert sent[0]["reasoning_effort"] == "low"
