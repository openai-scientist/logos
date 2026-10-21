import json

import httpx
import pytest

from logos_engine import llm as llm_module
from logos_engine.llm import LLMConfig, OpenAIClient, check_tools
from logos_engine.provider import ProviderMalformed, ProviderRejected, ProviderUnavailable
from logos_engine.spec import SpecError

TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "end",
        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
    },
}
MESSAGES = [{"role": "user", "content": "hi"}]
OK_BODY = {
    "choices": [
        {
            "message": {
                "content": "done",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "finish", "arguments": "{}"},
                    }
                ],
            }
        }
    ],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
}


def cfg(**kw) -> LLMConfig:
    base = {"base_url": "http://m/v1", "model": "m", "retry_base_delay": 0.0}
    return LLMConfig(**(base | kw))


def client(handler, **kw) -> OpenAIClient:
    cfg_kw = kw.pop("cfg_kw", {})
    return OpenAIClient(cfg(**cfg_kw), "sk-secret", transport=httpx.MockTransport(handler), **kw)


def test_body_has_stream_false_and_tool_choice():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK_BODY)

    reply = client(handler).complete(MESSAGES, [TOOL])
    body = seen[0]
    assert body["stream"] is False
    assert body["tool_choice"] == "required"
    assert body["tools"] == [TOOL]
    assert body["model"] == "m"
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (7, 3)
    assert reply.tool_calls[0].name == "finish"
    assert reply.content == "done"


def test_tool_choice_none_sends_no_tools_choice():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK_BODY)

    client(handler).complete(MESSAGES, [TOOL], tool_choice=None)
    assert "tool_choice" not in seen[0]
    client(handler).complete(MESSAGES, [])
    assert "tools" not in seen[1]
    assert "tool_choice" not in seen[1]


def test_bare_object_tool_schema_is_a_spec_error():
    bare = {"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}
    empty = {
        "type": "function",
        "function": {"name": "t", "parameters": {"type": "object", "properties": {}}},
    }
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=OK_BODY)

    with pytest.raises(SpecError):
        check_tools([bare])
    with pytest.raises(SpecError):
        client(handler).complete(MESSAGES, [bare])
    assert calls == []
    # Live: the PI's list_artifacts takes no arguments; "properties": {} must pass.
    check_tools([empty])
    client(handler).complete(MESSAGES, [empty])
    assert len(calls) == 1


def test_503_retries_then_succeeds_and_reports_each_attempt():
    answers = [httpx.Response(503), httpx.Response(503), httpx.Response(200, json=OK_BODY)]
    reports = []
    c = client(lambda request: answers.pop(0), on_call=reports.append)
    c.complete(MESSAGES, [TOOL])
    assert [r["outcome"] for r in reports] == ["error", "error", "ok"]
    assert [r["tokens_in"] for r in reports] == [0, 0, 7]
    assert [a["status"] for a in c.last_attempts] == ["error", "error", "success"]
    assert c.last_attempts[0]["status_code"] == 503


def test_outage_past_retry_budget_raises_provider_unavailable():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    c = client(handler, cfg_kw={"retry_budget_sec": 0.01, "retry_base_delay": 0.0})
    with pytest.raises(ProviderUnavailable):
        c.complete(MESSAGES, [TOOL])
    assert len(calls) == c.max_attempts


def test_budget_stops_retries_early(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    c = client(handler, cfg_kw={"retry_budget_sec": 1.0, "retry_base_delay": 2.0})
    with pytest.raises(ProviderUnavailable):
        c.complete(MESSAGES, [TOOL])
    assert len(calls) == 1


def test_retry_after_header_is_honoured(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm_module.time, "sleep", sleeps.append)
    answers = [
        httpx.Response(429, headers={"Retry-After": "3"}),
        httpx.Response(200, json=OK_BODY),
    ]
    client(lambda request: answers.pop(0), cfg_kw={"retry_base_delay": 2.0}).complete(
        MESSAGES, [TOOL]
    )
    assert sleeps == [3.0]

    sleeps.clear()
    answers[:] = [
        httpx.Response(429, headers={"Retry-After": "500"}),
        httpx.Response(200, json=OK_BODY),
    ]
    client(
        lambda request: answers.pop(0), cfg_kw={"retry_base_delay": 2.0, "retry_budget_sec": 100}
    ).complete(MESSAGES, [TOOL])
    assert sleeps == [30.0]


def test_401_raises_rejected_without_retry():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, text="bad key")

    with pytest.raises(ProviderRejected):
        client(handler).complete(MESSAGES, [TOOL])
    assert len(calls) == 1


def test_transient_400_text_retries():
    answers = [
        httpx.Response(400, json={"error": {"message": "Rate limit reached"}}),
        httpx.Response(200, json=OK_BODY),
    ]
    reply = client(lambda request: answers.pop(0)).complete(MESSAGES, [TOOL])
    assert reply.content == "done"


def test_other_400_is_rejected():
    c = client(lambda request: httpx.Response(400, text="invalid schema"))
    with pytest.raises(ProviderRejected):
        c.complete(MESSAGES, [TOOL])


def test_request_error_retries_then_unavailable():
    def handler(request):
        raise httpx.ConnectError("down")

    c = client(handler)
    with pytest.raises(ProviderUnavailable):
        c.complete(MESSAGES, [TOOL])
    assert len(c.last_attempts) == c.max_attempts
    assert all(a["tokens_in"] is None for a in c.last_attempts)


def test_2xx_without_choices_raises_malformed():
    c = client(lambda request: httpx.Response(200, json={"id": "x"}))
    with pytest.raises(ProviderMalformed):
        c.complete(MESSAGES, [TOOL])
    assert c.last_attempts[-1]["status"] == "error"


def test_reply_without_usage_has_usage_none():
    body = {"choices": OK_BODY["choices"]}
    reply = client(lambda request: httpx.Response(200, json=body)).complete(MESSAGES, [TOOL])
    assert reply.usage is None


def _sse(*chunks) -> str:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def test_sse_reply_is_parsed():
    text = _sse(
        {"choices": [{"delta": {"content": "do"}}]},
        {"choices": [{"delta": {"content": "ne"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "finish", "arguments": '{"x":'},
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"a"}'}}]}}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    )
    headers = {"content-type": "text/event-stream"}
    c = client(lambda request: httpx.Response(200, text=text, headers=headers))
    reply = c.complete(MESSAGES, [TOOL])
    assert reply.content == "done"
    assert len(reply.tool_calls) == 1
    call = reply.tool_calls[0]
    assert (call.id, call.name, call.arguments) == ("c1", "finish", '{"x":"a"}')
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (5, 2)


def test_unmetered_call_does_not_report_success_usage():
    reports = []
    c = client(lambda request: httpx.Response(200, json=OK_BODY), on_call=reports.append)
    c.complete(MESSAGES, [TOOL], metered=False)
    assert reports == []
    c.complete(MESSAGES, [TOOL])
    assert [r["outcome"] for r in reports] == ["ok"]
    assert set(reports[0]) == {
        "role",
        "model",
        "tokens_in",
        "tokens_out",
        "tokens_cached",
        "latency_ms",
        "outcome",
    }

    answers = [httpx.Response(503), httpx.Response(200, json=OK_BODY)]
    reports.clear()
    client(lambda request: answers.pop(0), on_call=reports.append).complete(
        MESSAGES, [TOOL], metered=False
    )
    assert [r["outcome"] for r in reports] == ["error"]


def test_recorder_gets_request_and_body_never_the_key():
    records = []
    answers = [httpx.Response(503, json={"error": "busy"}), httpx.Response(200, json=OK_BODY)]
    c = client(lambda request: answers.pop(0), recorder=records.append)
    c.complete(MESSAGES, [TOOL])
    assert [r["status"] for r in records] == [503, 200]
    assert records[1]["response"] == OK_BODY
    assert records[1]["request"] == {
        "model": "m",
        "messages": MESSAGES,
        "tools": [TOOL],
        "tool_choice": "required",
    }
    assert "sk-secret" not in json.dumps(records)

    records.clear()
    c = client(lambda request: httpx.Response(200, json=OK_BODY), recorder=records.append)
    c.complete(MESSAGES, [TOOL], record=False)
    assert records == []


def test_per_call_overrides_and_response_format_reach_the_body():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=OK_BODY)

    client(handler).complete(
        [{"role": "user", "content": "hi"}],
        [],
        response_format={"type": "json_object"},
        max_tokens=77,
        temperature=0.0,
    )
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert (sent[0]["max_tokens"], sent[0]["temperature"]) == (77, 0.0)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-4o", {"temperature": 0.2, "max_tokens": 100}),
        ("cx/gpt-5", {"temperature": 0.2, "max_completion_tokens": 32768}),
        ("o3", {"max_completion_tokens": 32768}),
        ("o4-mini", {"max_completion_tokens": 40000}),
    ],
)
def test_reasoning_models_get_their_own_sampling_fields(model, expected):
    tokens = 40000 if model == "o4-mini" else 100
    assert llm_module.sampling(model, 0.2, tokens) == expected


def test_on_call_reports_cached_tokens():
    calls = []
    body = {**OK_BODY, "usage": {**OK_BODY["usage"], "prompt_tokens_details": {"cached_tokens": 5}}}
    client(lambda request: httpx.Response(200, json=body), on_call=calls.append).complete(
        MESSAGES, [TOOL]
    )
    assert calls[-1]["tokens_cached"] == 5
