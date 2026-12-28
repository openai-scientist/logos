"""The events of a turn as the researcher sees them: their order, the rules that fire,
the approvals, cancelling, and that the record rebuilds what was sent. The model is scripted."""

from __future__ import annotations

import asyncio

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from agents.usage import Usage

from logos_agent import (
    CellDisclosure,
    MemoryRecord,
    Result,
    Role,
    Runtime,
    tool,
)

DELTA = "message.delta"


def usage(i: int, o: int) -> Usage:
    return Usage(requests=1, input_tokens=i, output_tokens=o, total_tokens=i + o)


def make(model, tools, *, record=None, **kw) -> Runtime:
    return Runtime(
        model=model,
        tools=tools,
        instructions="You are a research assistant.",
        record=record if record is not None else MemoryRecord(),
        disclosure=CellDisclosure(min_cell=5),
        **kw,
    )


async def collect(stream) -> list[dict]:
    return [event async for event in stream]


def types(events: list[dict]) -> list[str]:
    """The types in order, with a run of deltas shown once."""
    out: list[str] = []
    for e in events:
        if not (e["type"] == DELTA and out and out[-1] == DELTA):
            out.append(e["type"])
    return out


@tool(reads_outcome=False, changes_data=False, decision=False, title="Count the rows of {group}")
def count_rows(group: str) -> Result:
    """Count the rows of a group."""
    return Result({"count": {"n": 50}}, refs=[{"kind": "dataset", "id": "d1", "version": 2}])


async def test_a_turn_with_a_tool_streams_its_events_in_order_and_the_record_rebuilds_them():
    model = ScriptedModel(
        [
            {"output": [function_call("count_rows", {"group": "a"}, call_id="c1")],
             "usage": usage(30, 8)},
            {"output": [assistant_message("There are 50 rows.")], "usage": usage(50, 6)},
        ]
    )  # fmt: skip
    record = MemoryRecord()
    rt = make(model, [count_rows], record=record, role=Role.CRITIC)

    events = await collect(rt.stream("how many rows?"))

    assert types(events) == [
        "turn.started",
        "tool.started",
        "tool.finished",
        DELTA,
        "message.done",
        "usage",
        "turn.finished",
    ]
    assert events[-1]["status"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == DELTA) == "There are 50 rows."
    # every event is the agent's, says which agent, and reads as a sentence
    assert {(e["role"], e["model"], e["v"]) for e in events} == {("critic", "ScriptedModel", 1)}
    assert all(e["summary"] for e in events)
    started, finished = events[1], events[2]
    assert started["summary"] == "Started: Count the rows of a."
    assert (started["arguments"], finished["status"]) == ({"group": "a"}, "ran")
    assert finished["refs"] == [{"kind": "dataset", "id": "d1", "version": 2}]
    # the call's own time, not the time since the clock began
    assert 0 <= finished["duration_ms"] < 60_000
    (used,) = [e for e in events if e["type"] == "usage"]
    assert (used["calls_started"], used["input_tokens"], used["output_tokens"]) == (2, 80, 14)
    # the record holds every event but the deltas, in the order they were sent
    assert record.entries == [e for e in events if e["type"] != DELTA]
    assert rt.outcome.output == "There are 50 rows."


def change_tool(tier, ran: list, *, target=None):
    @tool(
        reads_outcome=False,
        changes_data=tier,
        decision=False,
        words={"changed"},
        title="Mend {dataset}",
        target=target,
    )
    def change(dataset: str, evidence: list[str]) -> dict:
        """Change values of a dataset."""
        ran.append(dataset)
        return {"changed": {"n": 3}}

    return change


def call_change(evidence: list[str]):
    return ScriptedModel(
        [
            [function_call("change", {"dataset": "d1", "evidence": evidence}, call_id="c1")],
            [assistant_message("ok")],
        ]
    )


@pytest.mark.parametrize(
    ("tier", "asks"),
    [
        ("format", False),
        ("value", False),  # with evidence the Study Record confirms
        ("rows", True),
        ("outcome", True),
    ],
)
async def test_the_tier_of_a_change_decides_whether_it_waits(tier, asks):
    record = MemoryRecord()
    record.put_object("d1", "dataset_version", 2)
    record.put_object(
        "f1", "finding", 1, based_on=[{"kind": "dataset_version", "id": "d1", "version": 2}]
    )
    ran: list[str] = []
    rt = make(call_change(["f1"]), [change_tool(tier, ran, target="dataset")], record=record)

    events = await collect(rt.stream("fix the values"))

    if asks:
        assert ran == []
        assert types(events)[-3:] == ["approval.requested", "usage", "turn.finished"]
        assert events[-1]["status"] == "waiting_approval"
    else:
        assert ran == ["d1"]
        assert events[-1]["status"] == "done"
        if tier == "value":  # the evidence that let it run is in the record
            (started,) = record.of_type("tool.started")
            assert started["evidence"] == ["f1"]


@pytest.mark.parametrize(
    "case", ["empty", "unknown_id", "not_a_finding", "other_version", "other_object"]
)
async def test_a_value_change_whose_evidence_does_not_hold_waits(case):
    record = MemoryRecord()
    record.put_object("d1", "dataset_version", 2)
    record.put_object("d9", "dataset_version", 1)
    based = {"other_version": ("d1", 1), "other_object": ("d9", 1)}.get(case, ("d1", 2))
    kind = "look" if case == "not_a_finding" else "finding"
    record.put_object(
        "f1", kind, 1, based_on=[{"kind": "dataset_version", "id": based[0], "version": based[1]}]
    )
    evidence = {"empty": [], "unknown_id": ["f404"]}.get(case, ["f1"])
    ran: list[str] = []
    rt = make(
        call_change(evidence),
        [change_tool("value", ran, target="dataset")],
        record=record,
    )

    events = await collect(rt.stream("fix the values"))

    assert ran == []
    assert events[-1]["status"] == "waiting_approval"
    assert "evidence" not in record.of_type("approval.requested")[0]


async def test_cancelling_lets_the_running_tool_finish_drops_its_result_and_leaves_nothing():
    started, release = asyncio.Event(), asyncio.Event()
    finished: list[str] = []

    @tool(reads_outcome=False, changes_data=False, decision=False)
    async def slow(group: str) -> dict:
        """A slow count."""
        started.set()
        await release.wait()
        finished.append(group)
        return {"n": 5}

    model = ScriptedModel(
        [[function_call("slow", {"group": "a"}, call_id="s1")], [assistant_message("never")]]
    )
    rt = make(model, [slow])
    events: list[dict] = []

    async def consume():
        async for event in rt.stream("count slowly"):
            events.append(event)

    consumer = asyncio.create_task(consume())
    await started.wait()
    cancelling = asyncio.create_task(rt.cancel())
    await asyncio.sleep(0.05)
    assert not cancelling.done()  # it waits for the running tool
    release.set()
    await cancelling
    await asyncio.wait_for(consumer, 5)

    assert finished == ["a"]
    assert types(events) == [
        "turn.started",
        "tool.started",
        "tool.finished",
        "usage",
        "turn.finished",
    ]
    assert events[2]["discarded"] is True
    assert events[-1]["status"] == "cancelled"
    assert rt.outcome.state is None
    assert model.remaining_steps == 1  # the model was not called again
    await asyncio.sleep(0)
    others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert others == []


async def test_a_failed_tool_leaves_its_error_type_and_where_it_was_raised_never_its_message(
    caplog,
):
    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read a paper")
    def read_paper(paper: str) -> str:
        """Read one paper of the searches."""
        raise ValueError(f"secret row {paper}")

    model = ScriptedModel(
        [[function_call("read_paper", {"paper": "p9"}, call_id="r")], [assistant_message("ok")]]
    )
    record = MemoryRecord()
    with caplog.at_level("WARNING", logger="logos_agent.runtime"):
        await make(model, [read_paper], record=record).run("read it")
    (finished,) = record.of_type("tool.finished")
    assert finished["status"] == "failed" and finished["error"] == "ValueError"
    (logged,) = [r.getMessage() for r in caplog.records if "read_paper" in r.getMessage()]
    assert "ValueError" in logged and "test_events.py:" in logged
    assert "secret" not in logged
