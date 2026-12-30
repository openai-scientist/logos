"""A model provider that is busy (429, 503) is said as such, with when to try again, and a wait of
more than two minutes is not retried. The provider is faked at the model's own connection."""

from __future__ import annotations

from email.utils import formatdate
from time import time
from types import SimpleNamespace

import httpx2
import pytest
from logos_agent import AgentConfig, build_model
from openai import APIStatusError

from management.core.errors import APIError
from management.workspace.model_errors import busy_error, run_or_busy, watched_client


def _model(answer, calls: list[httpx2.Request]):
    def provider(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return answer()

    seen: dict = {}
    model = build_model(
        AgentConfig(base_url="http://provider.test/v1", model="m", api_key="test-key"),
        http_client=watched_client(seen, transport=httpx2.MockTransport(provider)),
    )
    model.refusals = seen
    return model


def _runtime(model):
    async def run(text: str):
        await model._client.chat.completions.create(model="m", messages=[])

    return SimpleNamespace(run=run)


@pytest.mark.parametrize(
    ("status", "headers", "said", "retry_after"),
    [
        (429, {"retry-after": "180"}, "Try again in about 3 minutes.", 180),
        (503, {"retry-after": "936"}, "Try again in about 16 minutes.", 936),
        (503, {"retry-after-ms": "200000"}, "Try again in about 4 minutes.", 200),
    ],
)
async def test_a_long_wait_is_said_at_once(status, headers, said, retry_after):
    calls: list[httpx2.Request] = []
    model = _model(lambda: httpx2.Response(status, headers=headers, json={}), calls)
    with pytest.raises(APIError) as refused:
        await run_or_busy(_runtime(model), model, "review")
    error = refused.value
    assert (error.status_code, error.code) == (503, "AI_SERVICE_BUSY")
    assert error.message == f"The AI service is busy. {said}"
    assert error.retry_after == retry_after
    assert len(calls) == 1


async def test_a_wait_given_as_a_date_is_read():
    calls: list[httpx2.Request] = []
    at = formatdate(time() + 600, usegmt=True)
    model = _model(lambda: httpx2.Response(429, headers={"retry-after": at}, json={}), calls)
    with pytest.raises(APIError) as refused:
        await run_or_busy(_runtime(model), model, "review")
    assert refused.value.message == "The AI service is busy. Try again in about 10 minutes."


async def test_no_wait_named_after_the_clients_own_retries(monkeypatch):
    monkeypatch.setattr("logos_agent.config.RETRY_WAITS", (0.0,) * 5)
    monkeypatch.setattr("openai._base_client.BaseClient._calculate_retry_timeout", lambda *a: 0)
    calls: list[httpx2.Request] = []
    model = _model(lambda: httpx2.Response(503, json={}), calls)
    with pytest.raises(APIError) as refused:
        await run_or_busy(_runtime(model), model, "review")
    assert refused.value.message == "The AI service is busy. Try again in a few minutes."
    assert refused.value.retry_after is None
    assert len(calls) == 6


async def test_another_error_stays_what_it_is():
    calls: list[httpx2.Request] = []
    model = _model(lambda: httpx2.Response(400, json={}), calls)
    with pytest.raises(APIStatusError):
        await run_or_busy(_runtime(model), model, "review")
    assert busy_error(model) is None
