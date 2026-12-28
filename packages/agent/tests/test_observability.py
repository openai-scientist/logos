"""What a turn reports about itself: the SDK's spans kept in this process (none sent to OpenAI),
the SDK's ``Usage`` in the ``usage`` event, and the times a bench reads from it. The model is
9Router's chat completions behind a fake transport, or scripted."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
from agents.testing import ScriptedModel, assistant_message, function_call
from agents.tracing import get_trace_provider
from agents.usage import InputTokensDetails, OutputTokensDetails, Usage

from logos_agent import (
    AgentConfig,
    CellDisclosure,
    MemoryRecord,
    Runtime,
    build_model,
    tool,
)
from logos_agent.tracing import TRACES

RAW_VALUE = "Tran Thi Raw 1990-05-06"  # a raw value of a row: never in a span, log or event


@tool(reads_outcome=False, changes_data=False, decision=False, words={"count", "note", RAW_VALUE})
def count_rows(group: str) -> dict:
    """Count the rows of a group."""
    return {"count": {"n": 50}, "note": RAW_VALUE}


def make(model, tools, record) -> Runtime:
    return Runtime(
        model=model,
        tools=tools,
        instructions="You are a research assistant.",
        record=record,
        disclosure=CellDisclosure(min_cell=5),
    )


def chunks(message: dict, usage: dict) -> bytes:
    """A chat completion as the server-sent chunks 9Router streams, usage in the last one."""
    base = {"id": "chatcmpl-1", "created": 0, "model": "router-model"}
    base["object"] = "chat.completion.chunk"
    delta = {"role": "assistant", **message}
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    frames = [
        {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
        {**base, "choices": [], "usage": usage},
    ]
    return ("".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n").encode()


def used(prompt: int, completion: int, cached: int, reasoning: int) -> dict:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }


REPLIES = [
    chunks(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "count_rows", "arguments": '{"group": "a"}'},
                }
            ]
        },
        used(31, 9, 12, 4),
    ),
    chunks({"content": "There are 50 rows."}, used(52, 6, 20, 0)),
]


async def test_a_turn_logs_and_reports_its_model_and_tool_spans_without_a_row_value(
    caplog, monkeypatch
):
    # the SDK would export to OpenAI with this key, if its exporter were still there
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test-0000")
    hosts: list[str] = []
    replies = iter(REPLIES)

    async def router(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.02)  # an answer takes time, so the tokens per second are read
        return httpx.Response(
            200, content=next(replies), headers={"content-type": "text/event-stream"}
        )

    sync_send, async_send = httpx.Client.send, httpx.AsyncClient.send

    def watched_sync(self, request, **kw):  # noqa: ANN001
        hosts.append(request.url.host)
        return sync_send(self, request, **kw)

    async def watched_async(self, request, **kw):  # noqa: ANN001
        hosts.append(request.url.host)
        return await async_send(self, request, **kw)

    monkeypatch.setattr(httpx.Client, "send", watched_sync)
    monkeypatch.setattr(httpx.AsyncClient, "send", watched_async)

    config = AgentConfig(base_url="http://router.test/v1", model="router-model", api_key="sk-x")
    model = build_model(
        config, http_client=httpx.AsyncClient(transport=httpx.MockTransport(router))
    )
    record = MemoryRecord()
    with caplog.at_level(logging.DEBUG):
        out = await make(model, [count_rows], record).run("count")
        get_trace_provider().force_flush()

    assert out.output == "There are 50 rows."
    # no trace left the process: the only processor is the local one, the only host 9Router
    assert get_trace_provider()._multi_processor._processors == (TRACES,)
    assert set(hosts) == {"router.test"} and len(hosts) == 2

    (usage,) = record.of_type("usage")
    spans = usage["spans"]
    kinds = [(s["type"], s["name"]) for s in spans]
    assert kinds.count(("generation", "router-model")) == 2
    assert ("function", "count_rows") in kinds
    assert ("agent", "logos") in kinds
    for span in spans:
        assert span["started_at"] <= span["ended_at"] and span["duration_ms"] >= 0
        assert span["error"] is False
        assert set(span) == {"type", "name", "started_at", "ended_at", "duration_ms", "error"}
    # every span is in the log on the SDK's logger, and no row value is in a span or the log
    logged = [r.getMessage() for r in caplog.records if r.name == "openai.agents"]
    assert sum(m.startswith("span generation name=router-model") for m in logged) == 2
    assert any(m.startswith("span function name=count_rows") for m in logged)
    # the record keeps what the model was sent (it passed ``Disclosure``); a span and the log never
    assert RAW_VALUE not in caplog.text and RAW_VALUE not in json.dumps(usage["spans"])

    # the tokens are what 9Router reported, cached and reasoning included
    assert (usage["input_tokens"], usage["output_tokens"]) == (83, 15)
    assert (usage["cached_tokens"], usage["reasoning_tokens"]) == (32, 4)
    assert [(c["cached_tokens"], c["reasoning_tokens"]) for c in usage["calls"]] == [
        (12, 4),
        (20, 0),
    ]
    # the times come from the spans
    timing = usage["timing"]
    model_ms = sum(s["duration_ms"] for s in spans if s["type"] == "generation")
    tool_ms = sum(s["duration_ms"] for s in spans if s["type"] == "function")
    assert timing["model_ms"] == round(model_ms, 3) and timing["tool_ms"] == round(tool_ms, 3)
    assert 0 <= timing["first_event_ms"] <= timing["first_token_ms"] <= timing["total_ms"]
    assert timing["approval_wait_ms"] == 0
    assert model_ms > 0
    assert timing["tokens_per_s"] == round(15 * 1000 / round(model_ms, 3), 3)


def sdk_usage(i: int, o: int, cached: int, reasoning: int) -> Usage:
    return Usage(
        requests=1,
        input_tokens=i,
        output_tokens=o,
        total_tokens=i + o,
        input_tokens_details=InputTokensDetails(cached_tokens=cached, cache_write_tokens=0),
        output_tokens_details=OutputTokensDetails(reasoning_tokens=reasoning),
    )


async def test_the_usage_event_is_the_sdk_usage_of_the_turn_through_an_approval():
    @tool(reads_outcome=False, changes_data="rows", decision=False, words={"dropped"})
    def drop_rows(rule: str) -> dict:
        """Drop the rows that match a rule."""
        return {"dropped": {"n": 3}}

    steps = [
        sdk_usage(40, 7, 10, 2),
        sdk_usage(55, 5, 30, 1),
    ]
    model = ScriptedModel(
        [
            {"output": [function_call("drop_rows", {"rule": "x"}, call_id="c1")],
             "usage": steps[0]},
            {"output": [assistant_message("Dropped.")], "usage": steps[1]},
        ]
    )  # fmt: skip
    record = MemoryRecord()
    rt = make(model, [drop_rows], record)
    waiting = await rt.run("drop")
    assert waiting.status == "waiting_approval"
    await rt.resume(waiting.state, approve=["c1"])

    first, second = record.of_type("usage")
    total = Usage()
    total.add(steps[0])
    assert _tokens(first) == _sdk_tokens(total)
    # the waiting turn's state carries the SDK's Usage on: the resumed run reports the turn's sum
    total.add(steps[1])
    assert _tokens(second) == _sdk_tokens(total)
    assert [c["input_tokens"] for c in second["calls"]] == [55]  # this run's calls
    assert second["timing"]["approval_wait_ms"] >= 0
    assert any(s["type"] == "function" and s["name"] == "drop_rows" for s in second["spans"])


def _tokens(event: dict) -> tuple:
    keys = ("requests", "input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens")
    return tuple(event[k] for k in keys) + (event["total_tokens"],)


def _sdk_tokens(usage: Usage) -> tuple:
    return (
        usage.requests,
        usage.input_tokens,
        usage.output_tokens,
        usage.input_tokens_details.cached_tokens,
        usage.output_tokens_details.reasoning_tokens,
        usage.total_tokens,
    )


async def test_a_runtime_run_inside_a_tool_keeps_its_own_spans():
    """A critic run from inside a tool of another turn (an answer check) has its own trace: each
    turn's ``usage`` holds one generation span for each of its model calls, never the other's."""
    inner_record = MemoryRecord()

    @tool(reads_outcome=False, changes_data=False, decision=False, words={"said"})
    async def ask_critic(question: str) -> dict:
        """Ask the critic."""
        critic = make(
            ScriptedModel([[assistant_message("Fine.")]], emit_traces=True), [], inner_record
        )
        out = await critic.run(question)
        return {"said": out.output}

    outer = ScriptedModel(
        [
            [function_call("ask_critic", {"question": "is it fine?"}, call_id="a")],
            [assistant_message("Done.")],
        ],
        emit_traces=True,
    )
    record = MemoryRecord()
    await make(outer, [ask_critic], record).run("check")
    for r in (record, inner_record):
        (usage,) = r.of_type("usage")
        generations = [s for s in usage["spans"] if s["type"] == "generation"]
        assert len(generations) == len(usage["calls"]), (len(generations), len(usage["calls"]))


async def test_a_turn_keeps_what_each_model_call_was_sent_and_each_tool_result_whole():
    """Not only hashes: the record holds each tool result as the model read it, and each model
    call's input, from which the whole input of every call is rebuilt."""
    model = ScriptedModel(
        [
            [function_call("count_rows", {"group": "a"}, call_id="t1")],
            [assistant_message("There are 50 rows.")],
        ]
    )
    record = MemoryRecord()
    await make(model, [count_rows], record).run("count the rows")
    (finished,) = record.of_type("tool.finished")
    assert json.loads(finished["sent_text"]) == {"count": {"n": 50}, "note": RAW_VALUE}
    (usage,) = record.of_type("usage")
    first, second = usage["calls"]
    assert first["input_kept"] == 0 and first["input_new"][0]["role"] == "system"
    assert any("count the rows" in json.dumps(i) for i in first["input_new"])
    # the second call was sent the first one's input, then the call and its result
    whole = first["input_new"][: second["input_kept"]] + second["input_new"]
    assert len(whole) == second["input_items"] > first["input_items"]
    outputs = [i for i in whole if i.get("type") == "function_call_output"]
    assert outputs and json.loads(outputs[0]["output"]) == json.loads(finished["sent_text"])
