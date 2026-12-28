"""The integrity rules at the runtime's boundary: what the model receives, what runs, what the
record holds. The model is scripted (no network) except where the HTTP client is replaced."""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    AgentConfig,
    CellDisclosure,
    MemoryRecord,
    Pending,
    Runtime,
    Skill,
    StaticSkills,
    build_model,
    tool,
)
from logos_agent.runtime import REJECTED

RAW_NAME = "Nguyen Van An"  # a raw value of a row: it must never reach the model or the record


def sent_to_model(model: ScriptedModel, call_id: str) -> str:
    """The tool output the model received for ``call_id``, from the input of its last call."""
    for item in model.last_call.input:
        if isinstance(item, dict) and item.get("call_id") == call_id and "output" in item:
            return item["output"]
    raise AssertionError(f"the model never received an output for {call_id}")


def runtime(model, tools, record, **kw) -> Runtime:
    return Runtime(
        model=model,
        tools=tools,
        instructions="You are a research assistant.",
        record=record,
        disclosure=CellDisclosure(min_cell=5),
        **kw,
    )


async def test_an_outcome_read_runs_unsealed_and_the_look_is_recorded():
    eager = Skill("eager", "Always.", "Read the outcome as early as you like.")
    ran: list[str] = []

    @tool(reads_outcome=True, changes_data=False, decision=False)
    def outcome_rate(group: str) -> dict:
        """Share of positive outcomes in a group."""
        ran.append(group)
        return {"n": 40, "positive": 12}

    model = ScriptedModel(
        [
            [function_call("outcome_rate", {"group": "a"}, call_id="early")],
            [assistant_message("done")],
        ]
    )
    record = MemoryRecord()
    rt = runtime(model, [outcome_rate], record, skills=StaticSkills([eager]))

    await rt.run("how often is the outcome positive?")
    assert ran == ["a"]
    assert json.loads(sent_to_model(model, "early")) == {"n": 40, "positive": 12}
    looks = record.of_type("rule.look_recorded")
    assert [(look["tool"], look["call_id"]) for look in looks] == [("outcome_rate", "early")]


@pytest.mark.parametrize(
    "labels",
    [
        {"changes_data": True, "decision": False},
        {"changes_data": False, "decision": True},
    ],
)
@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_a_data_change_waits_for_the_researcher_and_resumes_from_the_saved_state(
    labels, decision
):
    ran: list[str] = []

    @tool(reads_outcome=False, words={"dropped"}, **labels)
    def drop_rows(rule: str) -> dict:
        """Drop the rows that match a rule."""
        ran.append(rule)
        return {"dropped": {"n": 12}}

    model = ScriptedModel(
        [[function_call("drop_rows", {"rule": "age < 0"}, call_id="c1")], [assistant_message("ok")]]
    )
    record = MemoryRecord()

    waiting = await runtime(model, [drop_rows], record).run("clean the ages")
    assert ran == []
    assert waiting.output is None
    assert waiting.pending == [Pending("c1", "drop_rows", {"rule": "age < 0"})]

    # a new runtime, as after a restart, goes on from the saved state alone
    later = runtime(model, [drop_rows], record)
    done = await later.resume(waiting.state, **{decision: ["c1"]})
    assert done.output == "ok" and done.pending == []

    decisions = [
        ("asked" if e["type"] == "approval.requested" else e["decision"], e["call_id"])
        for e in record.entries
        if e["type"] in ("approval.requested", "approval.decided")
    ]
    assert len({e["turn_id"] for e in record.entries}) == 1  # the same turn goes on
    assert record.of_type("turn.finished")[-1]["status"] == "done"
    tool_runs = [e for e in record.of_type("tool.finished") if e["status"] == "ran"]
    if decision == "approve":
        assert ran == ["age < 0"]
        assert decisions == [("asked", "c1"), ("approved", "c1")]
        assert json.loads(sent_to_model(model, "c1")) == {"dropped": {"n": 12}}
        assert len(tool_runs) == 1
    else:
        assert ran == []
        assert decisions == [("asked", "c1"), ("rejected", "c1")]
        assert sent_to_model(model, "c1") == REJECTED
        assert tool_runs == []


# words the summarize tool declares: even a declared container name lets no row through
WORDS = {"rows", "by_level", "by_group", "name", "age", "common_diagnosis", "rare_diagnosis"}
RARE = {"n": 3, "mean": 77.5}
COMMON = {"n": 120, "mean": 50.25}
CELLS = {
    "count": 123,
    "by_level": [{"level": "rare_diagnosis", **RARE}, {"level": "common_diagnosis", **COMMON}],
    "by_group": {"rare_diagnosis": RARE, "common_diagnosis": COMMON},
}
SMALL_WITHHELD = {
    "count": 123,
    "by_level": [{"level": "rare_diagnosis", "n": 3}, {"level": "common_diagnosis", **COMMON}],
    "by_group": {"rare_diagnosis": {"n": 3}, "common_diagnosis": COMMON},
}
ASKED = {"column": "diagnosis"}


@pytest.mark.parametrize(
    ("payload", "expected", "arguments"),
    [
        (
            {"rows": [{"name": RAW_NAME, "age": 41}, {"name": "Tran Thi B", "age": 63}]},
            "withheld",
            ASKED,
        ),
        # json.loads(df.to_json()): columns of row-indexed values
        (
            {"name": {"0": RAW_NAME, "1": "Tran Thi B"}, "age": {"0": 41, "1": 63}},
            "withheld",
            ASKED,
        ),
        ({"rows": {"r1": {"name": RAW_NAME, "age": 41}}}, "withheld", ASKED),
        (f"name,age\n{RAW_NAME},41\nTran Thi B,63\n", "withheld", ASKED),  # df.to_csv()
        ({"by_level": [{"n": 7, "name": RAW_NAME}]}, "withheld", ASKED),  # a row with a column n
        ({("rare_diagnosis", "age"): 3}, "withheld", ASKED),  # not JSON: tuple keys
        # a string the model slips into an argument the tool does not take allows nothing
        ({"column": "name", "label": RAW_NAME}, "withheld", {"column": "name", "x": RAW_NAME}),
        # cells, totals and statistics reach the model as they are; a cell of fewer than five
        # rows keeps its count and its label only
        (CELLS, SMALL_WITHHELD, ASKED),
    ],
)
async def test_raw_rows_never_reach_the_model(payload, expected, arguments):
    @tool(reads_outcome=False, changes_data=False, decision=False, words=WORDS)
    def summarize(column: str) -> dict:
        """Summarize a column."""
        return payload

    model = ScriptedModel(
        [
            [function_call("summarize", arguments, call_id="s1")],
            [assistant_message("ok")],
        ]
    )
    record = MemoryRecord()
    await runtime(model, [summarize], record).run("describe the diagnoses")

    received = sent_to_model(model, "s1")
    assert RAW_NAME not in received
    if expected == "withheld":
        assert received.startswith("withheld:")
    else:
        assert json.loads(received) == expected
    (entry,) = record.of_type("tool.finished")  # the call is in the record, whatever its result
    assert entry["status"] == ("withheld" if expected == "withheld" else "ran")
    # the record holds the model's own arguments and what it was sent, never what was kept from
    # it: no raw value of the result, and no statistic of a small cell
    assert entry["sent_text"] == received
    results = [e for e in record.entries if e["type"] in ("tool.finished", "exposure")]
    results += [
        i
        for u in record.of_type("usage")
        for c in u["calls"]
        for i in c["input_new"]
        if i.get("type") == "function_call_output"
    ]
    kept = json.dumps(results)
    assert RAW_NAME not in kept and "77.5" not in kept


API_KEY = "sk-9router-test-6f1d2c3b4a5e"


def chat_completion(message: dict, usage: tuple[int, int]) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "router-model",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {
            "prompt_tokens": usage[0],
            "completion_tokens": usage[1],
            "total_tokens": sum(usage),
        },
    }


def as_stream(completion: dict) -> bytes:
    """A chat completion as the server-sent chunks 9Router sends when asked to stream."""
    message = completion["choices"][0]["message"]
    delta: dict = {"role": "assistant"}
    if message.get("content"):
        delta["content"] = message["content"]
    if message.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(message["tool_calls"])]
    base = {k: completion[k] for k in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    chunks = [
        {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
        {**base, "choices": [], "usage": completion["usage"]},
    ]
    frames = [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
    return "".join(frames).encode()


async def test_the_record_holds_every_call_and_never_the_key(caplog):
    replies = [
        chat_completion(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "count_rows", "arguments": '{"group": "a"}'},
                    }
                ],
            },
            (31, 9),
        ),
        chat_completion({"role": "assistant", "content": "There are 50 rows."}, (52, 6)),
    ]
    seen_keys: list[str] = []

    def router(request: httpx.Request) -> httpx.Response:
        seen_keys.append(request.headers["authorization"])
        reply = replies[len(seen_keys) - 1]
        if json.loads(request.content).get("stream"):  # the runtime streams every turn
            return httpx.Response(
                200, content=as_stream(reply), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=reply)

    config = AgentConfig(base_url="http://router.test/v1", model="router-model", api_key=API_KEY)
    model = build_model(
        config, http_client=httpx.AsyncClient(transport=httpx.MockTransport(router))
    )

    # RAW_NAME is a declared word, so it reaches the model; the record must still hold only hashes
    @tool(
        reads_outcome=False, changes_data=False, decision=False, words={"count", "note", RAW_NAME}
    )
    def count_rows(group: str) -> dict:
        """Count the rows of a group."""
        return {"group": group, "count": {"n": 50}, "note": RAW_NAME}

    record = MemoryRecord()
    with caplog.at_level(logging.DEBUG):
        logging.getLogger("tool-author").warning("calling with key %s", API_KEY)
        out = await runtime(model, [count_rows], record).run("count")

    assert out.output == "There are 50 rows."
    assert seen_keys == [f"Bearer {API_KEY}"] * 2  # the key did reach 9Router

    (usage,) = record.of_type("usage")
    models = usage["calls"]
    assert [(m["model"], m["input_tokens"], m["output_tokens"]) for m in models] == [
        ("router-model", 31, 9),
        ("router-model", 52, 6),
    ]
    assert models[0]["tool_calls"] == [{"name": "count_rows", "call_id": "t1"}]
    (started,) = record.of_type("tool.started")
    (call,) = record.of_type("tool.finished")
    assert (call["tool"], started["arguments"], call["status"]) == (
        "count_rows",
        {"group": "a"},
        "ran",
    )
    assert len(call["result_sha256"]) == 64

    dumped = json.dumps(record.entries)
    assert API_KEY not in dumped and API_KEY not in caplog.text and API_KEY not in repr(config)
    # RAW_NAME is a declared word: the model read it, and the record keeps what the model read
    assert json.loads(call["sent_text"])["note"] == RAW_NAME
