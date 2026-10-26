import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.harness import ActionPipeline, InboxKind, ItemState, Outcome, Workspace, work

from .toy_engine import (
    GOOD_REPLIES,
    PINNED_REPLIES,
    STUBBORN_REPLIES,
    TOY,
    TOY_SPEC_PRELUDE_ONLY,
    TOY_WITH_PINNED,
    ToyCtx,
)


def _pipeline(ctx, ws, preset=Preset.co_work, presence=Presence.present) -> ActionPipeline:
    policy = PermissionPolicy(presets={"toy": preset}, presence=presence)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)


@pytest.fixture
def toy_ctx() -> ToyCtx:
    return ToyCtx(GOOD_REPLIES)


async def test_red_item_is_repaired_and_trace_shows_it(toy_ctx):
    ws = Workspace(toy_ctx)
    pipeline = _pipeline(toy_ctx, ws)
    status = await work(toy_ctx, TOY, ws, pipeline)
    assert status["greeting"].state is ItemState.green
    assert [e["type"] for e in toy_ctx.events if e["type"].endswith(".item")] == [
        "toy.item",
        "toy.item",
    ]
    assert [e["state"] for e in toy_ctx.events if e["type"] == "toy.item"] == ["red", "green"]
    assert status["greeting"].spent_tokens > 0
    assert [(e.action, e.outcome) for e in pipeline.entries()] == [
        ("toy.set_greeting", Outcome.done)
    ]


async def test_item_that_never_greens_becomes_needs_you():
    ctx = ToyCtx(STUBBORN_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    status = await work(ctx, TOY, ws, pipeline)
    assert status["greeting"].state is ItemState.needs_you
    assert status["greeting"].spent_tokens >= 200  # 0.2 of the 1000 tokens at the start
    item = pipeline.inbox()[-1]
    assert item.kind is InboxKind.needs_you and "greeting is missing" in item.question
    assert [e["type"] for e in ctx.events[-2:]] == ["toy.item", "toy.inbox_item"]
    assert ctx.events[-2]["state"] == "needs_you"


async def test_prelude_alone_can_satisfy_the_contract(toy_ctx):
    ws = Workspace(toy_ctx)
    status = await work(toy_ctx, TOY_SPEC_PRELUDE_ONLY, ws, _pipeline(toy_ctx, ws))
    assert all(s.state is ItemState.green for s in status.values()) and toy_ctx.llm_calls == 0


async def test_a_queued_pinned_action_returns_its_outcome_to_the_agent():
    ctx = ToyCtx(PINNED_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws, Preset.milestones, Presence.away)
    status = await work(ctx, TOY_WITH_PINNED, ws, pipeline)
    assert status["greeting"].state is ItemState.green
    assert ws.get("selection") is None  # queued: the tool body did not run
    assert [e.outcome for e in pipeline.entries()] == [Outcome.done, Outcome.queued]
    assert pipeline.inbox()[0].kind is InboxKind.question


async def test_an_exhausted_run_budget_stops_the_loop():
    ctx = ToyCtx(GOOD_REPLIES, budget=0)
    ws = Workspace(ctx)
    status = await work(ctx, TOY, ws, _pipeline(ctx, ws))
    assert status["greeting"].state is ItemState.red and ctx.llm_calls == 0
