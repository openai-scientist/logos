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
from logos_engine.answering import under_answer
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
    contract=[
        ContractItem("a", "a", _check_a, boundary="S2"),
        ContractItem("b", "b", _check_b, boundary="S2"),
    ],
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
    if found := re.match(r"Task of contract item (\w+)\.", task):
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
        with under_answer("gate:lock"):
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
