"""A task that a limit ends before it finishes leaves its continuation: the next task of its item
starts from what it wrote, what was refused, its last words and what is still red."""

import time
from dataclasses import replace
from typing import Any

from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine import Tool
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    Budgets,
    HarnessSettings,
    HarnessTool,
    ItemState,
    Workspace,
    current_workspace,
    work,
)
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.testing import tool_reply

from .toy_engine import FINISH, SET_GREETING, TOY, GreetingArgs, ToyCtx


def _slow_greeting(ctx: Any, args: GreetingArgs) -> dict[str, Any]:
    time.sleep(0.3)  # longer than the task's time limit: the next turn is never started
    current_workspace().put("greeting", {"text": args.text}, Actor.agent)
    return {"ok": True}


SLOW = replace(
    TOY,
    tools=[
        HarnessTool(
            Tool("set_greeting", "Set it.", GreetingArgs, _slow_greeting), SET_GREETING.name
        )
    ],
    budgets=Budgets(task_s=0.15),
)
REPLIES = [
    tool_reply(("set_greeting", {"text": "Hi"}), content="I set a short greeting first."),
    tool_reply(("set_greeting", {"text": "Hello world"})),
    tool_reply(FINISH),
]


async def _run(continue_tasks: bool) -> tuple[ToyCtx, Journal, Any]:
    ctx = ToyCtx(REPLIES, budget=100_000)
    ctx.settings = HarnessSettings(
        enforce_budgets=True, item_max_attempts=2, continue_tasks=continue_tasks
    )
    journal = Journal(ctx, HarnessState(), persist=False)
    ws = Workspace(ctx, journal)
    policy = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, journal)
    status = await work(ctx, SLOW, ws, pipeline, journal)
    return ctx, journal, status


def _task_text(ctx: ToyCtx, call: int) -> str:
    messages, _ = ctx.llm.sent[call]
    return next(m["content"] for m in messages if m["role"] == "user")


async def test_a_task_cut_by_its_time_limit_leaves_a_continuation_the_next_task_starts_from():
    ctx, journal, status = await _run(continue_tasks=True)
    first = journal.state.notes["greeting"][0]
    assert first.stopped == "time"
    assert first.written == {"greeting": 1}
    assert first.last_words == "I set a short greeting first."
    assert first.red == ["greeting: greeting must start with Hello"]
    text = _task_text(ctx, 1)  # the first call of the second task
    assert "ended before it finished (it ran out of time)" in text
    assert "start with a change, not with a read" in text
    assert "it wrote greeting (version 1)" in text and '"text": "Hi"' in text
    assert '"I set a short greeting first."' in text
    assert "still red: greeting: greeting must start with Hello" in text
    assert status["greeting"].state is ItemState.green


async def test_without_the_setting_the_next_task_starts_from_the_beginning():
    ctx, journal, _ = await _run(continue_tasks=False)
    assert journal.state.notes["greeting"][0].stopped == "time"  # recorded all the same
    assert "ended before it finished" not in _task_text(ctx, 1)


async def test_a_task_that_finished_leaves_no_continuation():
    from .toy_engine import GOOD_REPLIES

    ctx = ToyCtx(GOOD_REPLIES, budget=100_000)
    ctx.settings = HarnessSettings(continue_tasks=True)
    journal = Journal(ctx, HarnessState(), persist=False)
    ws = Workspace(ctx, journal)
    policy = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.present)
    await work(ctx, TOY, ws, ActionPipeline(ctx, ws, policy, "toy", [], lambda: None), journal)
    (note,) = journal.state.notes["greeting"]
    assert note.stopped == "" and note.written == {} and note.last_words == ""


async def test_a_continuation_names_only_what_its_own_task_wrote():
    from logos_engine.harness import CheckResult, ContractItem
    from logos_engine.harness.derive import Derive

    def loud(ctx: Any, ws: Workspace) -> Any:
        greeting = ws.get("greeting")
        return greeting["text"].upper() if greeting else "NONE"

    spec = replace(
        SLOW,
        contract=[
            *SLOW.contract,
            ContractItem("loud", "loud", lambda ws: CheckResult(True), needs=("loud",)),
        ],
        derives=[Derive("loud", ("greeting",), loud)],
    )
    ctx = ToyCtx(REPLIES, budget=100_000)
    ctx.settings = HarnessSettings(enforce_budgets=True, item_max_attempts=2, continue_tasks=True)
    journal = Journal(ctx, HarnessState(), persist=False)
    ws = Workspace(ctx, journal)
    policy = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.present)
    await work(ctx, spec, ws, ActionPipeline(ctx, ws, policy, "toy", [], lambda: None), journal)
    assert len(ws.history("loud")) > 1  # the derived object was computed again after the task
    # the object derived from the greeting was written by code, not by the task
    assert journal.state.notes["greeting"][0].written == {"greeting": 1}
