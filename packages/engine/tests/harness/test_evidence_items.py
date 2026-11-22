"""An item that protects no boundary is evidence: left unmet it becomes a stated limit and the
items that need it go on. An item that protects a boundary must be met first."""

from dataclasses import replace

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.harness import (
    ActionPipeline,
    CheckResult,
    ContractItem,
    HarnessTool,
    ItemState,
    Workspace,
    work,
)
from logos_engine.testing import tool_reply

from .toy_engine import FINISH, GIVE_UP_REPLIES, SET_GREETING, TOY, ToyCtx, set_greeting_tool


def _unmet_a(ws: Workspace) -> CheckResult:
    return CheckResult(False, "a is missing")


def _b(ws: Workspace) -> CheckResult:
    return CheckResult(ws.get("greeting") is not None, "b is missing")


def _spec(boundary: str):
    items = [
        ContractItem("a", "a", _unmet_a, boundary=boundary),
        ContractItem("b", "b", _b, requires=("a",)),
    ]
    return replace(TOY, contract=items, tools=[HarnessTool(set_greeting_tool, SET_GREETING.name)])


async def _run(boundary: str):
    ctx = ToyCtx(
        [*GIVE_UP_REPLIES, tool_reply(("set_greeting", {"text": "Hello"})), tool_reply(FINISH)]
    )
    ws = Workspace(ctx)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    status = await work(ctx, _spec(boundary), ws, pipeline)
    return ctx, ws, status


def _b_was_tasked(ctx: ToyCtx) -> bool:
    return any("contract item b" in str(m) for msgs, _ in ctx.llm.sent for m in msgs)


@pytest.mark.parametrize(
    ("boundary", "b_goes_on"),
    [("", True), ("S2", False)],  # the second row is the positive control
)
async def test_only_an_item_with_a_boundary_holds_back_the_items_that_need_it(boundary, b_goes_on):
    ctx, ws, status = await _run(boundary)
    assert status["a"].state is (ItemState.red if not boundary else ItemState.needs_you)
    assert _b_was_tasked(ctx) is b_goes_on
    assert (status["b"].state is ItemState.green) is b_goes_on
    rows = ws.get("stated_limits") or []
    assert [r["item"] for r in rows] == (["a"] if not boundary else [])
