import json
import threading
import time
import types

import httpx
import pytest

from logos_engine import UsageMeter
from logos_engine import llm as llm_module
from logos_engine.budget import TokenBudget
from logos_engine.context import RunInterrupted
from logos_engine.llm import LLMConfig, OpenAIClient
from logos_engine.provider import ProviderRejected, ProviderUnavailable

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


def test_503_retries_then_succeeds_and_reports_each_attempt():
    answers = [httpx.Response(503), httpx.Response(503), httpx.Response(200, json=OK_BODY)]
    reports = []
    c = client(lambda request: answers.pop(0), on_call=reports.append)
    reply = c.complete(MESSAGES, [TOOL])
    assert [r["outcome"] for r in reports] == ["error", "error", "ok"]
    assert [r["tokens_in"] for r in reports] == [0, 0, 7]
    assert [a["status"] for a in reply.attempts] == ["error", "error", "success"]
    assert reply.attempts[0]["status_code"] == 503


@pytest.mark.parametrize(
    "options, cap, effort",
    [
        ({}, 32768, "medium"),
        ({"max_output_tokens": 8192, "reasoning_effort": "low"}, 8192, "low"),
    ],
)
def test_reasoning_reply_caps_apply_to_retries_and_unknown_usage(options, cap, effort):
    answers = iter([httpx.Response(502), httpx.Response(200, json=OK_BODY), httpx.Response(524)])

    def handler(request):
        body = json.loads(request.content)
        assert body["max_completion_tokens"] == cap
        assert body["reasoning_effort"] == effort
        return next(answers)

    c = client(handler, cfg_kw={"model": "cx/gpt-6-luna", "reasoning_effort": "medium"})
    assert c.complete(MESSAGES, [TOOL], max_attempts=2, **options).content == "done"
    with pytest.raises(ProviderUnavailable) as error:
        c.complete(MESSAGES, [TOOL], max_attempts=1, **options)
    assert error.value.attempts[0]["tokens"] == cap


def test_outage_past_retry_budget_raises_provider_unavailable():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    c = client(handler, cfg_kw={"retry_budget_sec": 0.01, "retry_base_delay": 0.0})
    with pytest.raises(ProviderUnavailable):
        c.complete(MESSAGES, [TOOL])
    assert len(calls) == c.max_attempts


@pytest.mark.parametrize(
    ("body", "headers", "seconds"),
    [
        ("[429]: The usage limit has been reached (reset after 25m 41s)", {}, 1541),
        ("quota used up, resets in 1h 3m", {}, 3780),
        ("quota used up, resets in 2d", {}, 172800),
        ("busy", {"retry-after": "900"}, 900),
    ],
)
def test_a_provider_that_says_when_it_opens_is_not_asked_again_before(body, headers, seconds):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, text=body, headers=headers)

    with pytest.raises(ProviderUnavailable) as error:
        client(handler).complete(MESSAGES, [TOOL])
    assert error.value.opens_in == seconds
    assert len(calls) == 1


def test_a_reset_within_the_retry_budget_is_retried_as_before():
    answers = [
        httpx.Response(429, text="limit reached (reset after 3s)"),
        httpx.Response(200, json=OK_BODY),
    ]
    assert client(lambda request: answers.pop(0)).complete(MESSAGES, [TOOL])


def test_401_raises_rejected_without_retry():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, text="bad key")

    with pytest.raises(ProviderRejected):
        client(handler).complete(MESSAGES, [TOOL])
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "invalid_api_key"), (403, "run_not_active"), (409, "run_not_active")],
)
def test_a_lease_the_platform_gateway_refuses_pauses_the_run_without_retry(status, code):
    # a paused run is resumed with fresh leases; a refusal of the request itself stays final
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(
            status, json={"error": {"type": "invalid_request_error", "code": code}}
        )

    with pytest.raises(ProviderUnavailable):
        client(handler).complete(MESSAGES, [TOOL])
    assert len(calls) == 1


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


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_a_reply_sent_a_little_at_a_time_is_cut_at_the_deadline(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(
        llm_module, "time", types.SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)
    )

    class Trickle(httpx.SyncByteStream):
        """A reply whose next bytes always come within the read timeout, but never end."""

        def __iter__(self):
            while True:
                clock.now += 30
                yield b" "

    def handler(request):
        return httpx.Response(200, stream=Trickle())

    c = client(
        handler, cfg_kw={"timeout_sec": 120, "retry_budget_sec": 60, "retry_base_delay": 2.0}
    )
    with pytest.raises(ProviderUnavailable):
        c.complete(MESSAGES, [TOOL])
    # Each try ends within its timeout of the reply, not when the provider stops sending.
    assert clock.now <= 180 + 30


def test_a_reply_read_as_a_stream_keeps_its_body():
    c = client(lambda request: httpx.Response(200, json=OK_BODY))
    assert c.complete(MESSAGES, [TOOL]).content == "done"


def test_a_call_asks_for_a_streamed_reply_and_folds_its_parts_with_the_usage():
    sent = []
    chunks = [
        {"choices": [{"delta": {"content": "do"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "ne"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 2}},
    ]
    text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})

    reply = client(handler).complete(MESSAGES, [TOOL])
    assert sent[0]["stream"] is True and sent[0]["stream_options"] == {"include_usage": True}
    assert reply.content == "done"
    assert reply.usage is not None and reply.usage.input_tokens == 11
    assert reply.usage.output_tokens == 2


REFUSED_CHOICE = (
    '{"error":{"code":"invalid_request_error","message":"tool_choice: type \\"tool\\" and '
    '\\"any\\" are not supported for this model."}}'
)


def test_a_refused_forced_tool_choice_is_asked_for_in_words_and_remembered():
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        if body["tool_choice"] != "auto":
            return httpx.Response(400, text=REFUSED_CHOICE)
        return httpx.Response(200, json=OK_BODY)

    c = client(handler)
    forced = {"type": "function", "function": {"name": "finish"}}
    reply = c.complete(MESSAGES, [TOOL], tool_choice=forced)
    assert reply.tool_calls[0].name == "finish"
    assert [b["tool_choice"] for b in sent] == [forced, "auto"]
    assert sent[1]["messages"][:-1] == MESSAGES
    assert sent[1]["messages"][-1]["role"] == "user"
    assert c.auto_only
    # a later forced call is asked for in words at once; the caller's messages stay as they were
    c.complete(MESSAGES, [TOOL], tool_choice="required")
    assert [b["tool_choice"] for b in sent[2:]] == ["auto"]
    assert len(sent[2]["messages"]) == len(MESSAGES) + 1
    assert MESSAGES == [{"role": "user", "content": "hi"}]


def test_auto_and_other_refusals_are_left_as_they_were():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(400, text='{"error":{"message":"max_tokens is too large"}}')

    c = client(handler)
    with pytest.raises(ProviderRejected):
        c.complete(MESSAGES, [TOOL], tool_choice="required")
    assert len(sent) == 1 and not c.auto_only
    sent.clear()

    def refuse_choice(request):
        sent.append(json.loads(request.content))
        return httpx.Response(400, text=REFUSED_CHOICE)

    c = client(refuse_choice)
    with pytest.raises(ProviderRejected):
        c.complete(MESSAGES, [TOOL], tool_choice="auto")
    assert len(sent) == 1 and sent[0]["messages"] == MESSAGES
