"""A decision of the researcher the agent applies provisionally (a ``guided`` tool) never stops the
turn in together or auto mode; in guided mode, which the researcher chose, it waits, and the
tool reads with ``approved_of`` that the researcher approved it. A tool that reads the outcome
while a seal proposed waits for the researcher's click is refused with that reason. An option
carries a structured value. Scripted model."""

from __future__ import annotations

from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    CellDisclosure,
    Change,
    MemoryRecord,
    MemorySeal,
    Mode,
    Result,
    Runtime,
    approved_of,
    option_value,
    tool,
)
from logos_agent.runtime import REFUSED_SEAL_WAITING

seen: list[bool] = []


@tool(
    reads_outcome=False, changes_data=Change.VALUE, decision=False, guided=True,
    words=["applied"], title="Áp dụng bước {step}",
)  # fmt: skip
def apply_step(step: str) -> Result:
    """Apply a step: provisional unless the researcher approved this call."""
    seen.append(approved_of())
    return Result({"applied": {"n": 1}})


@tool(reads_outcome=True, changes_data=False, decision=False, words=["n"], title="Xem outcome")
def look_outcome() -> Result:
    """Read the outcome."""
    return Result({"n": {"n": 1}})


class WaitingSeal(MemorySeal):
    def proposed(self) -> bool:
        return True


def _run(mode: Mode, calls, seal=None) -> Runtime:
    model = ScriptedModel([*([c] for c in calls), [assistant_message("done")]])
    return Runtime(
        model=model,
        tools=[apply_step, look_outcome],
        instructions="You are a research assistant.",
        record=MemoryRecord(),
        seal=seal or MemorySeal(True),
        disclosure=CellDisclosure(),
        mode=mode,
    )


def _call(name, args, call_id):
    return function_call(name, {**args, "why": "because"}, call_id=call_id)


async def test_a_guided_tool_runs_at_once_in_together_and_auto_mode():
    for mode in (Mode.TOGETHER, Mode.AUTO):
        seen.clear()
        rt = _run(mode, [_call("apply_step", {"step": "s1"}, "a")])
        outcome = await rt.run("go")
        assert outcome.status == "done" and outcome.pending == []
        assert seen == [False]  # nobody approved it: the tool records it provisional


async def test_in_guided_mode_it_waits_and_the_tool_knows_the_researcher_approved():
    seen.clear()
    rt = _run(Mode.GUIDED, [_call("apply_step", {"step": "s1"}, "a")])
    outcome = await rt.run("go")
    assert outcome.status == "waiting_approval" and [p.call_id for p in outcome.pending] == ["a"]
    assert seen == []
    again = await rt.resume(outcome.state, approve=["a"], predictions={"a": "it changes s1"})
    assert again.status == "done" and seen == [True]


async def test_reading_the_outcome_while_a_seal_waits_for_the_click_says_so():
    record = MemoryRecord()
    model = ScriptedModel([[_call("look_outcome", {}, "o")], [assistant_message("done")]])
    rt = Runtime(
        model=model, tools=[look_outcome], instructions="x", record=record,
        seal=WaitingSeal(False), disclosure=CellDisclosure(), mode=Mode.TOGETHER,
    )  # fmt: skip
    outcome = await rt.run("go")
    assert outcome.status == "done"
    (finished,) = [e for e in record.of_type("tool.finished") if e["call_id"] == "o"]
    assert finished["status"] == "refused" and "click" in REFUSED_SEAL_WAITING
    assert finished["refusal"].startswith(REFUSED_SEAL_WAITING[:60])


def test_an_option_carries_its_value():
    arguments = {"options": [{"label": "Cột y", "value": "y"}, {"label": "Không biết"}]}
    assert option_value(arguments, "Cột y") == "y"
    assert option_value(arguments, "Không biết") is None
