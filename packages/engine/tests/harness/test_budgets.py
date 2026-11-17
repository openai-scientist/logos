"""The time limits of a stage hold: a task ends on its own time limit, a stage past its limit
leaves its red items as gaps, and a task cut by a pause resumes."""

from dataclasses import replace

from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine import AgentLimits, Finish
from logos_engine.agent import run_agent
from logos_engine.harness import (
    ActionPipeline,
    Budgets,
    HarnessSettings,
    ItemState,
    Workspace,
    work,
)
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.loop import LIMIT_GAP, TIME_LIMIT, Repaired

from .toy_engine import GOOD_REPLIES, STUBBORN_REPLIES, TOY, ToyCtx


class Ticking:
    """A clock that moves ``step`` seconds each time it is read."""

    def __init__(self, step: float) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def _pipeline(ctx, ws):
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)


async def test_a_task_past_its_time_limit_stops_with_time_before_its_next_model_call():
    ctx = ToyCtx(STUBBORN_REPLIES, budget=100_000)
    result = await run_agent(
        ctx,
        "repair-greeting",
        role="stage",
        system="s",
        task="t",
        tools=[],
        finish=Finish(Repaired, lambda out, trace: ["not yet"]),
        limits=AgentLimits(max_turns=50),
        time_limit_s=2.5,
        clock=Ticking(1.0),
    )
    assert result.stopped == "time" and "2.5 s" in result.reason
    assert 0 < ctx.llm_calls < 50


async def test_a_stage_past_its_time_limit_leaves_its_red_items_as_gaps_and_starts_no_task():
    for enforce, calls in ((True, 0), (False, 2)):
        ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
        ctx.settings = HarnessSettings(enforce_budgets=enforce)
        ws = Workspace(ctx)
        spec = replace(TOY, budgets=Budgets(stage_s=0))
        status = await work(ctx, spec, ws, _pipeline(ctx, ws))
        assert ctx.llm_calls == calls
        if enforce:
            assert status["greeting"].state is ItemState.red
            assert TIME_LIMIT.format(seconds=0) in status["greeting"].reason
            assert status["greeting"].reason.endswith(LIMIT_GAP)
        else:  # the control: the same stage without enforcement repairs the item
            assert status["greeting"].state is ItemState.green


# -- the limit of one call is cut at the client --------------------------------------------------


async def test_a_task_cut_by_a_pause_resumes_before_the_stage_ends_on_its_time_limit():
    ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
    ctx.settings = HarnessSettings(enforce_budgets=True)
    # the step stopped inside a repair task, which may hold an action the researcher answered
    state = HarnessState(
        prelude_done=True,
        pending={
            "item": "greeting",
            "attempt": 1,
            "task": "Fix the greeting.",
            "max_tokens": 1_000,
            "max_turns": 5,
            "used_before": 0,
            "entries_before": 0,
        },
    )
    journal = Journal(ctx, state, persist=False)
    ws = Workspace(ctx, journal)
    spec = replace(TOY, budgets=Budgets(stage_s=0))
    status = await work(ctx, spec, ws, _pipeline(ctx, ws), journal)
    assert ctx.llm_calls > 0  # the task ran to its end
    assert status["greeting"].state is ItemState.green
