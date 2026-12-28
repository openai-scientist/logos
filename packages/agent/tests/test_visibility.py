"""What the agent does and why: the reason of each call, the model's thoughts, the runs of the
sandbox held back and retried, and a turn that reaches its limit of model calls. Scripted model
and scripted sandbox."""

from __future__ import annotations

import json

import pytest
from agents.sandbox import SandboxRunConfig
from agents.sandbox.types import ExecResult
from agents.testing import ScriptedModel, assistant_message, function_call
from agents.testing.sandbox import scripted_sandbox_session
from agents.usage import Usage
from openai.types.responses import ResponseReasoningItem
from openai.types.responses.response_reasoning_item import Content, Summary
from openai.types.responses.response_usage import OutputTokensDetails

from logos_agent import (
    CellDisclosure,
    ExecDisclosure,
    MemoryRecord,
    Result,
    Runtime,
    Sandbox,
    shell,
    shell_guardrail,
    tool,
)

RAW_VALUE = "Le Thi Raw 1987-03-04"
received: list[dict] = []


@tool(reads_outcome=False, changes_data=False, decision=False, title="Count the rows of {group}")
def count_rows(group: str) -> Result:
    """Count the rows of a group."""
    received.append({"group": group})
    return Result({"count": {"n": 50}})


def usage(i: int, o: int, reasoning: int = 0) -> Usage:
    return Usage(
        requests=1,
        input_tokens=i,
        output_tokens=o,
        total_tokens=i + o,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=reasoning),
    )


def make(model, tools=(count_rows,), **kw) -> Runtime:
    return Runtime(
        model=model,
        tools=list(tools),
        instructions="You are a research assistant.",
        record=kw.pop("record", MemoryRecord()),
        disclosure=CellDisclosure(min_cell=5),
        **kw,
    )


def thought(text: str) -> ResponseReasoningItem:
    return ResponseReasoningItem(
        id="r1",
        type="reasoning",
        summary=[Summary(text=text, type="summary_text")],
        content=[Content(text=text, type="reasoning_text")],
    )


async def collect(stream) -> list[dict]:
    return [e async for e in stream]


def of(events, kind):
    return [e for e in events if e["type"] == kind]


async def test_a_thought_holding_a_value_of_a_row_is_withheld_and_keeps_only_its_tokens():
    model = ScriptedModel(
        [
            {"output": [thought(f"The first row is {RAW_VALUE}."), assistant_message("ok")],
             "usage": usage(10, 30, reasoning=12)},
        ]
    )  # fmt: skip
    record = MemoryRecord()
    events = await collect(make(model, record=record).stream("go"))
    (event,) = of(events, "agent.reasoning")
    assert event["withheld"] is True and event["tokens"] == 12 and "text" not in event
    assert "1987-03" not in json.dumps(record.entries)


def _exec(printed: str) -> dict:
    out = f"Chunk ID: a\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\n{printed}"
    return {"method": "exec", "result": ExecResult(stdout=out.encode(), stderr=b"", exit_code=0)}


async def test_the_turns_usage_counts_held_back_runs_retries_and_what_the_retries_cost():
    policy = ExecDisclosure(min_cell=5)
    runs = []
    guard = shell_guardrail(policy, lambda run: runs.append(run) or f"run-{len(runs)}",
                            lambda: {"age"})  # fmt: skip
    session = scripted_sandbox_session(
        [_exec('{"head": [[1, 2]]}'), _exec('{"age": {"n": 300, "mean": 41.0}}')]
    )
    sandbox = Sandbox(
        run_config=SandboxRunConfig(session=session),
        capabilities=[shell(guard, description=policy.policy())],
    )
    model = ScriptedModel(
        [
            {"output": [function_call("exec_command", {"cmd": "python3 a.py", "why": "Look."},
                                      call_id="x1")], "usage": usage(100, 10)},
            {"output": [function_call("exec_command", {"cmd": "python3 b.py", "why": "Again."},
                                      call_id="x2")], "usage": usage(200, 20)},
            {"output": [assistant_message("mean 41")], "usage": usage(300, 5)},
        ]
    )  # fmt: skip
    rt = make(model, sandbox=sandbox, price=lambda i, o: (i + o) / 1000)
    events = await collect(rt.stream("age?"))
    finished = of(events, "tool.finished")
    assert [(e["execution_status"], e["output_status"]) for e in finished] == [
        ("succeeded", "withheld"),
        ("succeeded", "shown"),
    ]
    assert finished[0]["status"] == "withheld"
    (started, _) = of(events, "tool.started")
    assert (started["why"], started["title"]) == ("Look.", "Run code in the sandbox")
    (used,) = of(events, "usage")
    retries = used["retries"]
    assert (retries["withheld_runs"], retries["retries"]) == (1, 1)
    assert (retries["input_tokens"], retries["output_tokens"]) == (200, 20)
    assert retries["cost_usd"] == pytest.approx(0.22)
    assert retries["duration_ms"] >= 0
    # the sandbox's tool, as the model is offered it: ``why`` required, the policy described
    (shell_tool,) = [t for t in model.calls[0].tools if t.name == "exec_command"]
    assert "why" in shell_tool.params_json_schema["required"]
    assert shell_tool.description == policy.policy()


def _count(group: str, why: str = "Count.", call_id: str = "c1") -> dict:
    return {"output": [function_call("count_rows", {"group": group, "why": why}, call_id=call_id)]}


async def test_a_spent_budget_pauses_the_turn_and_continue_runs_the_waiting_call_only():
    received.clear()
    spent = {"over": False}

    def budget():
        return spent["over"]

    model = ScriptedModel(
        [
            _count("a", call_id="c1"),
            _count("b", call_id="c2"),
            {"output": [assistant_message("both counted")]},
        ]
    )
    rt = make(model, budget=budget)
    stream = rt.stream("count a and b")
    events = []
    async for event in stream:
        events.append(event)
        if event["type"] == "tool.finished":
            spent["over"] = True  # the first call used up the budget
    assert events[-1]["status"] == "paused" and rt.outcome.status == "paused"
    (asked,) = of(events, "approval.requested")
    assert asked["reason"] == "budget" and asked["done"] == ["Count the rows of a"]
    assert asked["next"] == "Count the rows of b"
    assert received == [{"group": "a"}]
    spent["over"] = False  # the budget was raised
    again = make(model, budget=budget)
    resumed = await collect(again.resume_stream(rt.outcome.state, approve=["c2"]))
    assert resumed[-1]["status"] == "done"
    assert received == [{"group": "a"}, {"group": "b"}]  # a did not run again
    assert "Count the rows of a" not in json.dumps(of(resumed, "tool.started"))


async def test_the_same_call_twice_answers_with_the_first_result_and_runs_once():
    received.clear()
    model = ScriptedModel(
        [
            _count("a", call_id="c1"),
            _count("a", why="Again.", call_id="c2"),
            {"output": [assistant_message("done")]},
        ]
    )
    events = await collect(make(model).stream("count a twice"))
    assert received == [{"group": "a"}]
    first, second = of(events, "tool.finished")
    assert second.get("repeated") is True and first.get("repeated") is None
    # how long the call took, not where the machine's clock stands
    assert all(e["duration_ms"] < 60_000 for e in (first, second))
    sent = json.dumps(model.calls[2].input, default=str)
    assert "already ran" in sent


async def test_a_read_runs_again_once_a_write_came_between_the_two_calls():
    states = iter(["before", "after"])

    @tool(
        reads_outcome=False, changes_data=False, decision=False, words=["state", "before", "after"]
    )
    def look() -> Result:
        """Read the study."""
        return Result({"state": next(states)})

    @tool(reads_outcome=False, changes_data=False, decision=False)
    def revise() -> Result:
        """Revise the study."""
        return Result({})

    model = ScriptedModel([
        {"output": [function_call("look", {"why": "Look."}, call_id="l1")]},
        {"output": [function_call("revise", {"why": "Revise."}, call_id="r1")]},
        {"output": [function_call("look", {"why": "Look."}, call_id="l2")]},
        {"output": [assistant_message("done")]},
    ])  # fmt: skip
    events = await collect(make(model, tools=(look, revise)).stream("look, revise, look"))
    assert [e.get("repeated") for e in of(events, "tool.finished")] == [None, None, None]
    assert "after" in json.dumps(model.calls[3].input, default=str)
