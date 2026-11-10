import json
import threading
import time
import types

import httpx
import pytest

from logos_engine import UsageMeter
from logos_engine import llm as llm_module
from logos_engine.agent import _cap
from logos_engine.budget import TokenBudget
from logos_engine.context import RunInterrupted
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
    reply = c.complete(MESSAGES, [TOOL])
    assert [r["outcome"] for r in reports] == ["error", "error", "ok"]
    assert [r["tokens_in"] for r in reports] == [0, 0, 7]
    assert [a["status"] for a in reply.attempts] == ["error", "error", "success"]
    assert reply.attempts[0]["status_code"] == 503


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
    with pytest.raises(ProviderUnavailable) as caught:
        c.complete(MESSAGES, [TOOL])
    assert len(caught.value.attempts) == c.max_attempts
    assert all(a["tokens_in"] is None for a in caught.value.attempts)


def test_2xx_without_choices_raises_malformed():
    c = client(lambda request: httpx.Response(200, json={"id": "x"}))
    with pytest.raises(ProviderMalformed) as caught:
        c.complete(MESSAGES, [TOOL])
    assert caught.value.attempts[-1]["status"] == "error"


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
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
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
    assert reply.finish_reason == "length"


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


@pytest.mark.parametrize("name", ["cache_read_input_tokens", "prompt_cache_hit_tokens"])
def test_on_call_reads_the_cache_count_a_gateway_reports_at_the_top_of_the_usage_block(name):
    calls = []
    body = {**OK_BODY, "usage": {**OK_BODY["usage"], name: 6}}
    client(lambda request: httpx.Response(200, json=body), on_call=calls.append).complete(
        MESSAGES, [TOOL]
    )
    assert calls[-1]["tokens_cached"] == 6


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({"input_tokens": 7, "output_tokens": 3}, (7, 3)),
        ({"prompt_tokens": 7, "completion_tokens": 3, "prompt_tokens_details": "x"}, (7, 3)),
        (
            {"input_tokens": 7, "output_tokens": 3, "input_tokens_details": {"cached_tokens": 2}},
            (7, 3),
        ),
        ({"prompt_tokens": None, "completion_tokens": None}, None),
        ({"prompt_tokens": 7}, None),
        ({"prompt_tokens": "7", "completion_tokens": 3}, None),
        ("n/a", None),
    ],
)
def test_a_differently_shaped_usage_block_does_not_fail_a_good_reply(usage, expected):
    body = {**OK_BODY, "usage": usage}
    reply = client(lambda request: httpx.Response(200, json=body)).complete(MESSAGES, [TOOL])
    assert reply.content == "done"
    got = reply.usage and (reply.usage.input_tokens, reply.usage.output_tokens)
    assert got == expected


def test_an_unknown_usage_is_charged_by_the_usage_policy():
    body = {**OK_BODY, "usage": {"prompt_tokens": None, "completion_tokens": None}}
    c = client(lambda request: httpx.Response(200, json=body), cfg_kw={"max_tokens": 50})
    reply = c.complete(MESSAGES, [TOOL])
    assert reply.attempts[-1]["tokens"] == 50
    assert reply.attempts[-1]["usage_bound"] == "max_tokens"


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-5", "cx/gpt-5-mini", "o3"])
def test_no_temperature_is_sent_unless_the_model_config_sets_one(model):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=OK_BODY)

    client(handler, cfg_kw={"model": model}).complete(MESSAGES, [TOOL])
    assert "temperature" not in sent[0]
    client(handler, cfg_kw={"model": model, "temperature": 0.3}).complete(MESSAGES, [TOOL])
    assert ("temperature" in sent[1]) == (model != "o3")


@pytest.mark.parametrize(("model", "cap"), [("gpt-4o", 4096), ("gpt-5", 32768), ("o3", 32768)])
def test_the_agent_reserves_the_reply_limit_the_request_sends(model, cap):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=OK_BODY)

    c = client(handler, cfg_kw={"model": model})
    c.complete(MESSAGES, [TOOL])
    assert _cap(c) == cap == (sent[0].get("max_tokens") or sent[0]["max_completion_tokens"])


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_a_call_is_bounded_by_one_deadline_of_requests_and_waits(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(
        llm_module, "time", types.SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)
    )
    timeouts = []

    def handler(request):  # the provider accepts the connection and never answers
        timeouts.append(request.extensions["timeout"]["read"])
        clock.now += timeouts[-1]
        raise httpx.ReadTimeout("no answer", request=request)

    c = client(
        handler, cfg_kw={"timeout_sec": 120, "retry_budget_sec": 60, "retry_base_delay": 2.0}
    )
    with pytest.raises(ProviderUnavailable, match="deadline"):
        c.complete(MESSAGES, [TOOL])
    assert clock.now <= 180  # retry_budget_sec + timeout_sec
    assert len(timeouts) < c.max_attempts and all(t <= 120 for t in timeouts)


def test_the_deadline_is_configurable_through_the_model_extra(monkeypatch):
    from logos_contract import ModelConfig

    model = ModelConfig(
        provider="openai_compatible", model="m", base_url="http://m/v1", extra={"deadline_sec": 30}
    )
    config = llm_module.llm_config_from(model, LLMConfig(base_url="http://x", model="x"))
    assert config.call_deadline == 30
    assert LLMConfig(base_url="http://x", model="x").call_deadline == 60 + 120


def test_a_pause_stops_a_call_between_its_tries(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    def checkpoint():
        if calls:
            raise RunInterrupted("paused")

    c = client(handler, cfg_kw={"retry_budget_sec": 100})
    c.bind_checkpoint(checkpoint)
    with pytest.raises(RunInterrupted):
        c.complete(MESSAGES, [TOOL])
    assert len(calls) == 1


def test_two_threads_on_one_client_charge_the_same_total_as_serial_calls():
    gate = threading.Event()
    failed: list[bool] = []

    def handler(request):
        who = json.loads(request.content)["messages"][0]["content"]
        if who == "A":
            if not failed:  # A's first try times out, after B has started
                failed.append(True)
                gate.set()
                time.sleep(0.05)
                raise httpx.ReadTimeout("slow", request=request)
            time.sleep(0.3)
        else:
            gate.wait()
            time.sleep(0.2)
        return httpx.Response(
            200, json=OK_BODY | {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        )

    def total(concurrent: bool) -> int:
        failed.clear()
        gate.clear()
        usage = UsageMeter(budget=TokenBudget(10**9, name="stage"))
        c = client(handler, usage=usage, cfg_kw={"max_tokens": 1000, "retry_base_delay": 0.1})
        call_a = lambda: c.complete([{"role": "user", "content": "A"}], [], tool_choice=None)  # noqa: E731
        call_b = lambda: c.complete([{"role": "user", "content": "B"}], [], tool_choice=None)  # noqa: E731
        if concurrent:
            threads = [threading.Thread(target=call_a), threading.Thread(target=call_b)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        else:
            gate.set()
            call_a()
            call_b()
        return usage.total

    serial = total(False)
    assert serial == 15 + (10 + 1000) + 15  # the timed-out try is bound by its retry's input
    assert total(True) == serial


def test_max_attempts_limits_the_tries_of_one_call_only():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    c = client(handler)
    with pytest.raises(ProviderUnavailable) as caught:
        c.complete(MESSAGES, [TOOL], max_attempts=1)
    assert len(calls) == 1 and len(caught.value.attempts) == 1
    with pytest.raises(ProviderUnavailable) as caught:
        c.complete(MESSAGES, [TOOL])  # the next call has the client's own number of tries
    assert len(calls) == 1 + c.max_attempts and len(caught.value.attempts) == c.max_attempts


@pytest.mark.parametrize(
    ("reason", "expected"), [("length", "length"), ("stop", "stop"), (None, None)]
)
def test_the_reply_carries_the_finish_reason_of_the_body(reason, expected):
    choice = OK_BODY["choices"][0] | ({"finish_reason": reason} if reason else {})
    body = OK_BODY | {"choices": [choice]}
    reply = client(lambda request: httpx.Response(200, json=body)).complete(MESSAGES, [TOOL])
    assert reply.finish_reason == expected


def test_a_rejection_carries_the_attempts_it_made():
    c = client(lambda request: httpx.Response(401, json={"error": "bad key"}))
    with pytest.raises(ProviderRejected) as caught:
        c.complete(MESSAGES, [TOOL])
    (only,) = caught.value.attempts
    assert only["status_code"] == 401 and only["tokens"] == 0 and only["usage_bound"] is None


def test_an_unmetered_call_charges_nothing_and_its_reply_holds_the_attempt():
    usage = UsageMeter(budget=TokenBudget(10**9, name="stage"))
    c = client(lambda request: httpx.Response(200, json=OK_BODY), usage=usage)
    reply = c.complete(MESSAGES, [TOOL], metered=False)
    assert usage.total == 0 and usage.budget.used == 0
    (only,) = reply.attempts
    assert only["tokens"] == 10 and only["usage_bound"] is None and only["status"] == "success"
    c.complete(MESSAGES, [TOOL])  # the default call is metered
    assert usage.total == 10


def test_usage_without_a_cache_field_has_unknown_cached_tokens():
    calls = []
    client(lambda request: httpx.Response(200, json=OK_BODY), on_call=calls.append).complete(
        MESSAGES, [TOOL]
    )
    assert calls[-1]["tokens_cached"] is None
    assert llm_module.reply_from_body(OK_BODY).usage.cached_tokens is None


def test_a_reported_zero_cache_count_stays_zero():
    body = {**OK_BODY, "usage": {**OK_BODY["usage"], "prompt_tokens_details": {"cached_tokens": 0}}}
    assert llm_module.reply_from_body(body).usage.cached_tokens == 0


def test_usage_keys_are_logged_once_without_values(caplog):
    body = {**OK_BODY, "usage": {**OK_BODY["usage"], "odd_cache_field": 987654}}
    api = client(lambda request: httpx.Response(200, json=body))
    with caplog.at_level("INFO", logger="logos_engine.llm"):
        api.complete(MESSAGES, [TOOL])
        api.complete(MESSAGES, [TOOL])
    lines = [r.getMessage() for r in caplog.records if "usage keys" in r.getMessage()]
    assert len(lines) == 1
    assert "odd_cache_field" in lines[0] and "987654" not in lines[0]


class FakeGateway:
    """Counts the calls in flight; the first request can answer 429 with a Retry-After."""

    def __init__(self, hold: float = 0.1, first_429: float | None = None):
        self.hold = hold
        self.first_429 = first_429
        self.lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.starts: list[float] = []
        self.served = 0

    def __call__(self, request):
        with self.lock:
            self.starts.append(time.monotonic())
            self.served += 1
            throttle = self.first_429 is not None and self.served == 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(self.hold)
        finally:
            with self.lock:
                self.in_flight -= 1
        if throttle:
            return httpx.Response(429, headers={"Retry-After": str(self.first_429)})
        return httpx.Response(200, json=OK_BODY)


def _run_calls(gateway, limiter, runs: int, limit: int) -> None:
    """One client per run, each calling from its own thread, all through one limiter."""

    def call() -> None:
        c = client(gateway, cfg_kw={"max_concurrent_model_calls": limit}, limiter=limiter)
        c.complete(MESSAGES, [TOOL])

    threads = [threading.Thread(target=call) for _ in range(runs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)


def test_calls_in_flight_never_exceed_the_limit_across_runs():
    gateway = FakeGateway()
    _run_calls(gateway, llm_module.CallLimiter(), runs=6, limit=2)
    assert gateway.served == 6
    assert gateway.max_in_flight == 2


def test_a_larger_limit_lets_more_calls_in_flight():
    gateway = FakeGateway()
    _run_calls(gateway, llm_module.CallLimiter(), runs=6, limit=6)
    assert gateway.max_in_flight > 2  # positive control: the fake sees what it would catch


def test_clients_share_one_limiter_by_default():
    assert client(lambda r: httpx.Response(200, json=OK_BODY)).limiter is llm_module.CALL_LIMITER


def test_a_429_pause_holds_back_every_call_of_the_process():
    limiter = llm_module.CallLimiter()
    gateway = FakeGateway(hold=0.01, first_429=0.4)
    first = threading.Thread(target=_run_calls, args=(gateway, limiter, 1, 4))
    first.start()
    deadline = time.monotonic() + 5
    while limiter.paused_until() <= time.monotonic() and time.monotonic() < deadline:
        time.sleep(0.005)
    until = limiter.paused_until()
    assert until > time.monotonic()
    served_before = gateway.served
    _run_calls(gateway, limiter, runs=3, limit=4)  # three more runs start during the pause
    first.join(10)
    assert gateway.served == served_before + 3 + 1  # the three runs and the retry of the first
    assert all(start >= until - 0.02 for start in gateway.starts[served_before:])


def test_a_waiting_call_stops_when_the_run_stops():
    limiter = llm_module.CallLimiter()
    limiter.pause(30)
    c = client(lambda r: httpx.Response(200, json=OK_BODY), limiter=limiter)

    checks = []

    def stop():
        checks.append(1)
        if len(checks) > 1:  # the first check is the one before the call asks for a slot
            raise RunInterrupted("stop")

    c.bind_checkpoint(stop)
    with pytest.raises(RunInterrupted):
        c.complete(MESSAGES, [TOOL])
