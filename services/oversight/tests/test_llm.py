import json

import httpx
import pytest
from logos_contract import ModelConfig
from logos_engine import StandaloneHost, charge

from logos_oversight.llm import LLMError, SharedClientLLM
from tests.helpers import job_meter

OK = {
    "choices": [{"message": {"content": "hi"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
}
KEY = "sk-secret-key-value"


def _cfg(extra=None) -> ModelConfig:
    return ModelConfig(
        provider="openai_compatible",
        base_url="http://llm.test/v1",
        model="m",
        api_key=KEY,
        extra=extra or {},
    )


def _llm(statuses, monkeypatch, *, requests=None, body=None):
    seen = iter(statuses)
    slept = []

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(json.loads(request.content))
        status = next(seen)
        if isinstance(status, Exception):
            raise status
        return httpx.Response(status, json=(body or OK) if status == 200 else {"error": "x"})

    monkeypatch.setattr("logos_engine.llm.time.sleep", slept.append)
    monkeypatch.setattr("logos_engine.llm.random.uniform", lambda a, b: 1.0)
    meter = job_meter()
    transport = httpx.MockTransport(handler)
    llm = SharedClientLLM(_cfg(), role="lead", meter=meter, transport=transport)
    return llm, meter, slept


async def test_the_key_is_scrubbed_from_error_messages():
    def handler(request):
        return httpx.Response(401, text=f"bad key {KEY}")

    transport = httpx.MockTransport(handler)
    llm = SharedClientLLM(_cfg(), role="lead", meter=job_meter(), transport=transport)
    with pytest.raises(LLMError) as caught:
        await llm.complete([], [])
    assert KEY not in str(caught.value) and "***" in str(caught.value)


def _charge(llm, meter, outcome):
    """What the agent loop does with a call's outcome."""
    host = StandaloneHost(llm, budget=meter.budget, usage=meter, usage_role=llm.role)
    return charge(host, "stage", outcome, meter.budget, agent="pi", llm=llm)


async def test_an_exhausted_retry_carries_its_attempts_and_is_charged_once(monkeypatch):
    llm, meter, _ = _llm([httpx.ReadTimeout("x")] * 5, monkeypatch)
    with pytest.raises(LLMError) as caught:
        await llm.complete([], [])
    assert len(caught.value.attempts) == 5 and meter.total == 0
    _charge(llm, meter, caught.value)
    bound = sum(a["tokens"] for a in caught.value.attempts)
    assert bound >= 5 * llm.max_tokens and meter.total == bound
    assert meter.budget.used == bound  # the job budget is charged too


async def test_a_reply_without_usage_is_charged_at_max_tokens(monkeypatch):
    llm, meter, _ = _llm([200], monkeypatch, body={"choices": [{"message": {"content": "hi"}}]})
    reply = await llm.complete([], [])
    assert meter.total == 0
    charged = _charge(llm, meter, reply)
    assert charged >= llm.max_tokens and meter.total == charged
