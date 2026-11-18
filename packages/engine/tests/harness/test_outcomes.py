"""A repair task can own an outcome: a group of contract items with one goal. The task may change
any object of its group, including one whose item is already met, and it ends when the group is
met."""

import re
from dataclasses import replace
from itertools import takewhile
from typing import Any

import pytest
from logos_contract.actions import ActionGroup, ActionType, PermissionPolicy, Presence, Preset
from pydantic import BaseModel

from logos_engine.agent import Tool
from logos_engine.context import RunInterrupted
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    CheckResult,
    ContractItem,
    ContractOutcome,
    HarnessSettings,
    HarnessTool,
    ItemState,
    Outcome,
    Workspace,
    current_workspace,
    work,
)
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.spec import outcome_problems
from logos_engine.testing import tool_reply

from .toy_engine import TOY, ScriptedLLM, ToyCtx

SET_A = ActionType(name="toy.set_a", group=ActionGroup.read_compute)
SET_B = ActionType(name="toy.set_b", group=ActionGroup.read_compute)


class UnitArgs(BaseModel):
    unit: str


def _setter(name: str) -> Tool[Any]:
    def run(ctx: Any, args: UnitArgs) -> dict[str, Any]:
        current_workspace().put(name, {"unit": args.unit}, Actor.agent)
        return {"ok": True}

    return Tool(f"set_{name}", f"Set the unit of {name}.", UnitArgs, run)


def _check_a(ws: Workspace) -> CheckResult:
    return CheckResult(ws.get("a") is not None, "a is missing")


def _check_b(ws: Workspace) -> CheckResult:
    a, b = ws.get("a") or {}, ws.get("b")
    if b is None:
        return CheckResult(False, "b is missing")
    if a.get("unit") != "m" or b["unit"] != "m":
        return CheckResult(False, "b is in metres and needs a in metres")
    return CheckResult(True)


def _a_in_centimetres(ctx: Any, ws: Workspace) -> None:
    ws.put("a", {"unit": "cm"}, Actor.code)


# a is met from the start (in centimetres); b can only be met when a changes to metres
ALONE = replace(
    TOY,
    contract=[ContractItem("a", "a", _check_a), ContractItem("b", "b", _check_b)],
    prelude=[_a_in_centimetres],
    tools=[HarnessTool(_setter("a"), SET_A.name), HarnessTool(_setter("b"), SET_B.name)],
    actions={SET_A.name: SET_A, SET_B.name: SET_B},
)
UNITS = ContractOutcome("units", "every object is in metres")
PAIR = replace(
    ALONE,
    contract=[replace(item, outcome="units") for item in ALONE.contract],
    outcomes=[UNITS],
)


def _owned(task: str) -> list[str]:
    """The items a task gives its agent: the one item it names, or every item of its outcome
    that is part of the task."""
    if found := re.match(r"Repair contract item (\w+)\.", task):
        return [found.group(1)]
    lines = task.split("Items of the outcome:\n", 1)[1].splitlines()
    return [
        line[2:].split(":", 1)[0]
        for line in takewhile(lambda line: line.startswith("- "), lines)
        if "not part of this task" not in line
    ]


class FollowsTask(ScriptedLLM):
    """A model that changes the objects of the items its task gives it, and no other: in its
    first turn it sets each of them in metres, then it calls finish."""

    def __init__(self) -> None:
        super().__init__([])
        self.tasks: list[str] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.calls += 1
        task = messages[1]["content"]
        if not any(m["role"] == "assistant" for m in messages):
            self.tasks.append(task)
            calls = [(f"set_{key}", {"unit": "m"}) for key in _owned(task)]
            return tool_reply(*calls)
        return tool_reply(("finish", {"note": "set in metres"}))


def _pipeline(ctx, ws, guards=(), journal=None) -> ActionPipeline:
    policy = PermissionPolicy(presets={"toy": Preset.autopilot}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", list(guards), lambda: None, journal)


def _ctx(model: ScriptedLLM, **settings: Any) -> ToyCtx:
    ctx = ToyCtx([], budget=100_000)
    ctx.llm = model
    ctx.settings = HarnessSettings(**settings)
    return ctx


async def test_an_item_alone_cannot_reach_the_object_of_a_met_item_and_goes_to_the_researcher():
    ctx = _ctx(FollowsTask())
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    journal = Journal(ctx, HarnessState(), persist=False)
    status = await work(ctx, replace(ALONE, repair_turns=2), ws, pipeline, journal)
    assert status["a"].state is ItemState.green and ws.get("a") == {"unit": "cm"}
    assert status["b"].state is ItemState.needs_you
    assert journal.state.attempts == {"b": 3}
    assert pipeline.inbox()[-1].why.startswith("It stayed unmet after 3 repair tasks.")


async def test_a_task_for_the_outcome_changes_the_met_item_too_and_both_end_green():
    model = FollowsTask()
    ctx = _ctx(model)
    ws = Workspace(ctx)
    journal = Journal(ctx, HarnessState(), persist=False)
    status = await work(ctx, PAIR, ws, _pipeline(ctx, ws), journal)
    assert {k: s.state for k, s in status.items()} == {"a": ItemState.green, "b": ItemState.green}
    assert ws.get("a") == {"unit": "m"} and ws.get("b") == {"unit": "m"}
    assert journal.state.attempts == {"units": 1} and journal.state.tried == {
        "units": ["set_a", "set_b"]
    }
    assert journal.state.spent["units"] > 0 and status["b"].spent_tokens == 0
    (task,) = model.tasks
    assert task.startswith("Reach outcome units: every object is in metres.\n")
    assert "Repair contract item" not in task
    # red items first, each with its state and reason
    assert "Items of the outcome:\n- b: red (b is missing)\n- a: green (a is missing)\n" in task
    assert "Current value of b: (not written yet)\n" in task  # the object of each red item
    assert "Current value of a:" not in task
    assert "including one whose item is green" in task


async def test_finish_in_a_task_for_the_outcome_waits_for_every_item_of_it():
    # sets b only, then calls finish: a stays in centimetres, so b stays red
    replies = [tool_reply(("set_b", {"unit": "m"})), tool_reply(("finish", {"note": "done"}))]
    ctx = _ctx(ScriptedLLM(replies), item_max_attempts=1)
    ws = Workspace(ctx)
    status = await work(ctx, replace(PAIR, repair_turns=3), ws, _pipeline(ctx, ws))
    assert status["b"].state is ItemState.needs_you
    answers = [m["content"] for sent, _ in ctx.llm.sent for m in sent if m.get("role") == "tool"]
    assert any("b is in metres and needs a in metres" in a for a in answers)
    assert ctx.llm.calls == 3  # one item red: the turns of one item


async def test_cannot_repair_in_a_task_for_the_outcome_names_an_item_of_the_outcome():
    replies = [
        tool_reply(("cannot_repair", {"reason": "no unit tool"})),
        tool_reply(("cannot_repair", {"reason": "no unit tool", "item": "greeting"})),
        tool_reply(("cannot_repair", {"reason": "no unit tool", "item": "b"})),
        tool_reply(("finish", {"note": "handed b to the researcher"})),
    ]
    ctx = _ctx(ScriptedLLM(replies))
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    journal = Journal(ctx, HarnessState(), persist=False)
    status = await work(ctx, PAIR, ws, pipeline, journal)
    answers = [m["content"] for sent, _ in ctx.llm.sent for m in sent if m.get("role") == "tool"]
    assert any("no item: name the item you cannot repair, one of a, b" in a for a in answers)
    assert any("'greeting' is not an item of this outcome" in a for a in answers)
    assert status["b"].state is ItemState.needs_you and status["b"].reason == "no unit tool"
    assert status["a"].state is ItemState.green
    assert pipeline.inbox()[-1].object_ref == "b"
    assert pipeline.inbox()[-1].why == "The agent said its tools cannot repair it."
    assert journal.state.notes["units"][0].note.startswith("cannot repair b: no unit tool")
    assert ctx.llm.calls == 4  # the finish after the give-up of the one red item is accepted


class CutAfterFirstTurn(FollowsTask):
    """Answers the first turn, then the run stops, as a pause or a restart stops it."""

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        if any(m["role"] == "assistant" for m in messages):
            raise RunInterrupted("paused")
        return super().complete(messages, tools)


async def test_a_cut_task_for_the_outcome_resumes_with_its_task_and_its_attempt():
    ctx = _ctx(CutAfterFirstTurn())
    journal = Journal(ctx, HarnessState(), persist=False)
    ws = Workspace(ctx, journal)
    with pytest.raises(RunInterrupted):
        await work(ctx, PAIR, ws, _pipeline(ctx, ws, journal=journal), journal)
    pending = journal.state.pending
    assert pending is not None and pending["outcome"] == "units" and "item" not in pending
    assert pending["max_turns"] == PAIR.repair_turns  # one red item: the turns of one item

    model = FollowsTask()
    ctx.llm = model
    ws = Workspace(ctx, journal)
    status = await work(ctx, PAIR, ws, _pipeline(ctx, ws, journal=journal), journal)
    assert model.tasks == [pending["task"]]  # the same task, not a new one
    assert journal.state.attempts == {"units": 1} and journal.state.pending is None
    assert {k: s.state for k, s in status.items()} == {"a": ItemState.green, "b": ItemState.green}


def _lock_of_a(ws: Workspace):
    def guard(action: ActionType, args: dict[str, Any]) -> str | None:
        if action.name == SET_A.name and ws.get("lock") is not None:
            return "a is locked: no tool changes it after the lock"
        return None

    return guard


@pytest.mark.parametrize("locked", [True, False])
async def test_a_task_for_the_outcome_cannot_change_a_locked_object(locked):
    ctx = _ctx(FollowsTask(), item_max_attempts=1)
    ws = Workspace(ctx)
    if locked:
        ws.put("lock", {"a": "cm"}, Actor.user)
    pipeline = _pipeline(ctx, ws, [_lock_of_a(ws)])
    status = await work(ctx, replace(PAIR, repair_turns=2), ws, pipeline)
    outcomes = {e.action: e.outcome for e in pipeline.entries()}
    if locked:
        assert outcomes[SET_A.name] is Outcome.refused and ws.get("a") == {"unit": "cm"}
        assert status["b"].state is ItemState.needs_you
    else:  # positive control: the same call on an unlocked object runs
        assert outcomes[SET_A.name] is Outcome.done and ws.get("a") == {"unit": "m"}
        assert status["b"].state is ItemState.green


def _nothing(ctx: Any, ws: Workspace) -> None:
    """No prelude value: both items start red."""


@pytest.mark.parametrize(("cap", "calls"), [(36, 4), (3, 3)])
async def test_a_task_for_the_outcome_gets_the_turns_of_each_red_item_up_to_the_cap(cap, calls):
    model = ScriptedLLM([tool_reply(("set_b", {"unit": "cm"}))])  # never calls finish
    ctx = _ctx(model, item_max_attempts=1, outcome_max_turns=cap)
    ws = Workspace(ctx)
    spec = replace(PAIR, prelude=[_nothing], repair_turns=2)
    await work(ctx, spec, ws, _pipeline(ctx, ws))
    assert ctx.llm.calls == calls  # two red items of two turns each, at most the cap


def test_an_outcome_needs_a_goal_two_items_and_known_names():
    items = [replace(item, outcome="units") for item in ALONE.contract]
    assert outcome_problems(items, [UNITS]) == []
    assert outcome_problems(ALONE.contract, []) == []  # no outcome: every item alone
    assert outcome_problems(items[:1] + ALONE.contract[1:], [UNITS]) == [
        "outcome 'units' has 1 items; an outcome groups at least two"
    ]
    assert outcome_problems(items, [ContractOutcome("units", " ")]) == [
        "outcome 'units' has no goal"
    ]
    assert outcome_problems(items, [ContractOutcome("units", "one. Two")]) == [
        "the goal of outcome 'units' is one sentence with no final full stop"
    ]
    assert outcome_problems(items, []) == [
        "item 'a' names an unknown outcome 'units'",
        "item 'b' names an unknown outcome 'units'",
    ]
    assert "outcome 'a' has the key of a contract item" in outcome_problems(
        [replace(item, outcome="a") for item in ALONE.contract], [ContractOutcome("a", "x")]
    )


def _b_by_code(ws: Workspace):
    """Code writes b in metres once a is in metres: a call that takes no judgment."""
    if (ws.get("a") or {}).get("unit") != "m":
        return None
    return "set_b", UnitArgs(unit="m")


@pytest.mark.parametrize("by_code", [True, False])
async def test_a_task_for_the_outcome_leaves_a_red_item_to_its_call_by_code(by_code):
    a, b = PAIR.contract
    spec = replace(
        PAIR, contract=[a, replace(b, by_code=_b_by_code if by_code else None)], repair_turns=3
    )
    replies = [tool_reply(("set_a", {"unit": "m"})), tool_reply(("finish", {"note": "a done"}))]
    ctx = _ctx(ScriptedLLM(replies), item_max_attempts=1)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    journal = Journal(ctx, HarnessState(), persist=False)
    status = await work(ctx, spec, ws, pipeline, journal)
    answers = [m["content"] for sent, _ in ctx.llm.sent for m in sent if m.get("role") == "tool"]
    refused = any("b: b is missing" in answer for answer in answers)
    if by_code:  # the finish after a is accepted, and code writes b
        assert not refused and ctx.llm.calls == 2
        assert [(e.action, e.outcome) for e in pipeline.entries()] == [
            (SET_A.name, Outcome.done),
            (SET_B.name, Outcome.done),
        ]
        assert {k: s.state for k, s in status.items()} == {
            "a": ItemState.green,
            "b": ItemState.green,
        }
        assert journal.state.attempts == {"units": 1}
    else:  # positive control: without the call by code the same finish is refused
        assert refused and ctx.llm.calls == 3
        assert status["b"].state is ItemState.needs_you


async def test_an_item_whose_call_code_can_make_now_goes_before_the_agent_task_of_an_earlier_one():
    a, b = ALONE.contract
    coded = replace(b, by_code=lambda ws: ("set_b", UnitArgs(unit="m")))
    spec = replace(ALONE, contract=[a, coded], prelude=[_nothing])  # both items are red
    replies = [tool_reply(("set_a", {"unit": "m"})), tool_reply(("finish", {"note": "a done"}))]
    ctx = _ctx(ScriptedLLM(replies), item_max_attempts=1)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    await work(ctx, spec, ws, pipeline, Journal(ctx, HarnessState(), persist=False))
    # b comes first although a is first in the contract: no agent turn is spent before the call of
    # code, so a question that call puts to the researcher is the first thing that happens
    actions = [e.action for e in pipeline.entries()]
    assert actions[0] == SET_B.name and actions.index(SET_B.name) < actions.index(SET_A.name)
    # positive control: with no call by code the order is the order of the contract
    ctx = _ctx(ScriptedLLM(replies), item_max_attempts=1)
    ws = Workspace(ctx)
    plain = _pipeline(ctx, ws)
    await work(
        ctx,
        replace(ALONE, prelude=[_nothing]),
        ws,
        plain,
        Journal(ctx, HarnessState(), persist=False),
    )
    assert [e.action for e in plain.entries()][:1] == [SET_A.name]
