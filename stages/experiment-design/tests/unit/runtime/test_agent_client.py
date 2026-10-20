"""The adapter gives ``run_agent`` a ``Reply`` from the same client, retry and usage rules."""

import json

import httpx
import pytest
from logos_engine import Reply

from logos_experiment_design.config import LLMConfig
from logos_experiment_design.runtime.agent_client import AgentContext, ToolCallingAdapter
from logos_experiment_design.runtime.llm import LLMClient, LLMError

BODY = {
    "choices": [
        {
            "message": {
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "search_hub", "arguments": '{"query": "sst"}'},
                    }
                ],
            }
        }
    ],
    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
}


def _client(handler, calls=None, retries=2):
    cfg = LLMConfig(base_url="https://p.example/v1", model="m", max_retries=retries)
    cfg.retry_base_delay = 0
    return LLMClient(
        cfg,
        "key",
        httpx.MockTransport(handler),
        on_call=None if calls is None else calls.append,
    )


def test_complete_parses_tool_calls_and_usage_without_metering_twice():
    metered = []
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=BODY)

    adapter = ToolCallingAdapter(_client(handler, metered))
    reply = adapter.complete([{"role": "user", "content": "go"}], [{"type": "function"}])
    assert isinstance(reply, Reply)
    (call,) = reply.tool_calls
    assert (call.id, call.name, json.loads(call.arguments)) == (
        "c1",
        "search_hub",
        {"query": "sst"},
    )
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (11, 7)
    assert reply.content == ""
    assert metered == []  # the agent loop charges Reply.usage; the client must not
    assert requests[0]["model"] == "m" and requests[0]["tools"] == [{"type": "function"}]


def test_a_503_is_retried_like_the_client_does():
    statuses = iter([503, 503, 200])
    seen = []

    def handler(request):
        status = next(statuses)
        seen.append(status)
        return httpx.Response(status, json=BODY if status == 200 else {})

    reply = ToolCallingAdapter(_client(handler)).complete([{"role": "user", "content": "x"}], [])
    assert seen == [503, 503, 200] and reply.tool_calls[0].name == "search_hub"


def test_a_persistent_failure_raises_for_the_agent_loop_to_record():
    adapter = ToolCallingAdapter(_client(lambda request: httpx.Response(503), retries=1))
    with pytest.raises(LLMError):
        adapter.complete([{"role": "user", "content": "x"}], [])


def test_an_earlier_lowered_attempt_allowance_is_restored():
    seen = []

    def handler(request):
        seen.append(1)
        return httpx.Response(503)

    client = _client(handler, retries=2)
    client.max_attempts = 1  # as a structured call near its turn budget leaves it
    with pytest.raises(LLMError):
        ToolCallingAdapter(client).complete([], [])
    assert len(seen) == 3


def test_agent_context_hands_out_the_adapter_and_delegates_the_rest():
    class Ctx:
        engine_key = "experiment_design"

    context = AgentContext(Ctx(), _client(lambda request: httpx.Response(200, json=BODY)))
    assert isinstance(context.llm_tools("stage"), ToolCallingAdapter)
    assert context.engine_key == "experiment_design"
