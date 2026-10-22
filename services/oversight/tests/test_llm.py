import json

import httpx
import pytest
from logos_contract import ModelConfig
from logos_engine import ProviderUnavailable, StandaloneHost, charge

from logos_oversight.llm import LLMError, SharedClientLLM
from tests.helpers import job_meter

OK = {
    "choices": [{"message": {"content": "hi"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
}
KEY = "sk-secret-key-value"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "t",
            "description": "d",
            "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
        },
    }
]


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


async def test_complete_sends_stream_false_and_tool_choice_auto(monkeypatch):
    requests = []
    llm, _, _ = _llm([200], monkeypatch, requests=requests)
    reply = await llm.complete([{"role": "user", "content": "x"}], TOOLS)
    assert reply.content == "hi"
    sent = requests[0]
    assert sent["stream"] is False and sent["tool_choice"] == "auto"
    assert sent["temperature"] == 0.2 and sent["tools"] == TOOLS


async def test_no_tools_means_no_tool_choice(monkeypatch):
    requests = []
    llm, _, _ = _llm([200], monkeypatch, requests=requests)
    await llm.complete([], [])
    assert "tool_choice" not in requests[0] and "tools" not in requests[0]


async def test_a_forced_choice_is_sent(monkeypatch):
    requests = []
    llm, _, _ = _llm([200], monkeypatch, requests=requests)
    choice = {"type": "function", "function": {"name": "t"}}
    await llm.complete([], TOOLS, tool_choice=choice)
    assert requests[0]["tool_choice"] == choice


def test_timeout_comes_from_the_job_settings():
    default = SharedClientLLM(_cfg(), role="lead", meter=job_meter())
    custom = SharedClientLLM(_cfg(), role="lead", meter=job_meter(), timeout=42)
    assert default.client.cfg.timeout_sec == 180.0 and custom.client.cfg.timeout_sec == 42


@pytest.mark.parametrize("status", [429, 500, 503, 524])
async def test_transient_statuses_are_retried_with_backoff(status, monkeypatch):
    llm, _, slept = _llm([status, status, status, status, 200], monkeypatch)
    assert (await llm.complete([], [])).content == "hi"
    assert slept == [2, 5, 15, 30]


async def test_connection_errors_are_retried(monkeypatch):
    llm, _, slept = _llm([httpx.ConnectTimeout("x"), 200], monkeypatch)
    assert (await llm.complete([], [])).content == "hi" and slept == [2]


@pytest.mark.parametrize("status", [400, 401, 404])
async def test_other_client_errors_fail_at_once(status, monkeypatch):
    llm, meter, slept = _llm([status], monkeypatch)
    with pytest.raises(LLMError, match=f"HTTP {status}"):
        await llm.complete([], [])
    assert slept == [] and meter.total == 0


async def test_provider_errors_surface_as_llm_error(monkeypatch):
    llm, _, _ = _llm([503] * 5, monkeypatch)
    with pytest.raises(LLMError, match="HTTP 503") as caught:
        await llm.complete([], [])
    assert isinstance(caught.value.__cause__, ProviderUnavailable)

    llm, _, _ = _llm([200], monkeypatch, body={"nothing": 1})
    with pytest.raises(LLMError, match="malformed"):
        await llm.complete([], [])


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


async def test_a_reply_carries_every_attempt_and_the_client_charges_nothing(monkeypatch):
    # Two 503s (no work done: zero), a timeout (usage unknown: max_tokens), then a success.
    llm, meter, _ = _llm([503, 503, httpx.ReadTimeout("x"), 200], monkeypatch)
    reply = await llm.complete([], [])
    assert len(reply.attempts) == 4 and meter.total == 0
    bound = reply.attempts[2]["tokens"]  # the timeout: its bound covers max_tokens
    assert bound >= llm.max_tokens and reply.attempts[3]["tokens"] == 5
    assert _charge(llm, meter, reply) == bound + 5
    # The timeout is charged at its bound, the success as reported.
    assert meter.usage["lead"].input_tokens == bound + 3
    assert meter.usage["lead"].output_tokens == 2
    assert meter.budget.used == bound + 5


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


def test_a_model_without_a_key_is_refused():
    cfg = ModelConfig(provider="openai_compatible", base_url="http://llm.test/v1", model="m")
    with pytest.raises(LLMError, match="api_key"):
        SharedClientLLM(cfg, role="lead", meter=job_meter())


async def test_the_production_client_runs_a_whole_agent(monkeypatch):
    """The agent loop sends ``metered=False`` itself: the client must take it once."""
    from logos_engine import Finish
    from pydantic import BaseModel

    from logos_oversight.agent import run_consultation_agent

    class Out(BaseModel):
        answer: str

    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "done", "arguments": '{"answer":"ok"}'},
    }
    body = {
        "choices": [
            {"message": {"content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}
        ],
        "usage": {"prompt_tokens": 30, "completion_tokens": 5},
    }
    llm, meter, _ = _llm([200], monkeypatch, body=body)
    output = await run_consultation_agent(
        llm,
        system="s",
        user="u",
        tools=[],
        finish=Finish(Out, lambda out, trace: []),
        finish_name="done",
        finish_summary=lambda args: "done",
        actor="pi",
        trace=[],
        meter=meter,
        max_steps=3,
        token_cap=10_000,
    )
    assert output == Out(answer="ok")
    assert meter.budget.used == 35  # charged once, by the loop


async def test_tokens_charged_at_a_bound_are_kept_apart_and_traced(monkeypatch):
    from logos_engine import Finish
    from pydantic import BaseModel

    from logos_oversight.agent import run_consultation_agent

    class Out(BaseModel):
        answer: str

    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "done", "arguments": '{"answer":"ok"}'},
    }
    body = {
        "choices": [{"message": {"tool_calls": [call]}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }
    llm, meter, _ = _llm([httpx.ReadTimeout("x"), 200], monkeypatch, body=body)
    trace: list = []
    await run_consultation_agent(
        llm,
        system="s",
        user="u",
        tools=[],
        finish=Finish(Out, lambda out, trace: []),
        finish_name="done",
        finish_summary=lambda args: "done",
        actor="pi",
        trace=trace,
        meter=meter,
        max_steps=3,
        token_cap=10**6,
    )
    bound = meter.assumed["lead"]
    assert bound >= llm.max_tokens and meter.budget.used == bound + 5
    (step,) = [s for s in trace if s.tool == "usage_assumed"]
    assert step.summary.startswith(f"{bound} tokens charged at a bound (ceiling)")
