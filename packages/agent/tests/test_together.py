"""Several calls in one step: each checked and recorded as when it is made alone."""

from __future__ import annotations

import json

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import CellDisclosure, MemoryRecord, PhaseNow, Role, Runtime, tool
from logos_agent.runtime import BUDGET_SPENT, TOGETHER

WROTE: list[str] = []


@tool(reads_outcome=False, changes_data=False, decision=False, words={"count"})
def count_rows(group: str) -> dict:
    """Count the rows of a group."""
    return {"count": {"n": 50}}


@tool(reads_outcome=False, changes_data=False, decision=True)
def lock_plan(name: str) -> dict:
    """Lock the plan."""
    WROTE.append(name)
    return {"locked": {"n": 1}}


@tool(reads_outcome=False, changes_data=False, decision=False)
def broken() -> dict:
    """Fail."""
    raise RuntimeError("secret value")


def _calls(*calls):
    held = [{"tool": t, "why": "to know", "arguments": json.dumps(a)} for t, a in calls]
    return function_call(TOGETHER, {"calls": held}, call_id="t")


def _runtime(model, record, **more) -> Runtime:
    return Runtime(model=model, tools=[count_rows, lock_plan, broken], instructions="Work.",
                   record=record, disclosure=CellDisclosure(min_cell=5), **more)  # fmt: skip


async def _run(calls, **more):
    model = ScriptedModel([[_calls(*calls)], [assistant_message("done")]])
    record = MemoryRecord()
    outcome = await _runtime(model, record, **more).run("go")
    (sent,) = [i["output"] for i in model.last_call.input
               if isinstance(i, dict) and i.get("type") == "function_call_output"]  # fmt: skip
    return outcome, record, sent, model


async def test_calls_made_together_are_recorded_one_by_one_in_one_step():
    outcome, record, sent, model = await _run(
        [("count_rows", {"group": "a"}), ("broken", {}), ("count_rows", {"group": "b"})]
    )
    assert outcome.status == "done" and len(model.calls) == 2
    ended = [e for e in record.entries if e["type"] == "tool.finished"]
    assert [(e["tool"], e["call_id"], e["status"]) for e in ended] == [
        ("count_rows", "t.1", "ran"), ("broken", "t.2", "failed"), ("count_rows", "t.3", "ran"),
    ]  # fmt: skip
    assert all(e["why"] == "to know" for e in record.entries if e["type"] == "tool.started")
    assert sent.count('"n": 50') + sent.count('"n":50') == 2 and "secret" not in sent


async def test_a_call_that_waits_for_the_researcher_never_runs_in_a_group():
    WROTE.clear()
    _, record, sent, _ = await _run([("lock_plan", {"name": "p"}), ("count_rows", {"group": "a"}),
                                     ("exec_command", {"cmd": "ls"})])  # fmt: skip
    assert WROTE == [] and "call lock_plan alone" in sent and "no tool to run here" in sent
    ran = [e["tool"] for e in record.entries if e["type"] == "tool.started"]
    assert ran == ["count_rows"]


async def test_a_group_keeps_the_phase_and_the_budget():
    phase = PhaseNow(key="frame", text="")
    _, record, _, _ = await _run([("count_rows", {"group": "a"})], phase=lambda: phase)
    assert {e["phase"] for e in record.entries if e["type"] == "tool.started"} == {"frame"}
    _, record, sent, _ = await _run([("count_rows", {"group": "a"})], budget=lambda: True)
    assert "alone" in sent and not [e for e in record.entries if e["type"] == "tool.started"]


@pytest.mark.parametrize("role", [Role.CRITIC, Role.READER])
async def test_a_spent_budget_refuses_who_nobody_can_answer_and_never_pauses_them(role):
    group = {"tool": "count_rows", "why": "", "arguments": '{"group": "a"}'}
    calls = [function_call("count_rows", {"group": "a"}, call_id="c1")]
    if role == Role.READER:
        calls.append(function_call(TOGETHER, {"calls": [group]}, call_id="c2"))
    model, record = ScriptedModel([calls, [assistant_message("what I have")]]), MemoryRecord()
    done = await _runtime(model, record, role=role, budget=lambda: True).run("go")
    assert (done.status, done.output) == ("incomplete", "what I have")
    ends = [e for e in record.entries if e["type"] == "tool.finished"]
    assert len(ends) == len(calls) and {e["refusal"] for e in ends} == {BUDGET_SPENT}
    assert not [e for e in record.entries if e["type"] == "approval.requested"]


def test_only_the_assistant_groups_its_calls():
    def names(role):
        made = _runtime(ScriptedModel([]), MemoryRecord(), role=role)
        return {t.name for t in made.agent.tools}

    assert TOGETHER in names(Role.ASSISTANT)
    assert TOGETHER not in names(Role.CRITIC) | names(Role.TUTOR)
