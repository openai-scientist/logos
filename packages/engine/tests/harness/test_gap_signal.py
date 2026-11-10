"""An item the agent gives up becomes a stage_gap signal whose words code writes."""

from dataclasses import replace

from logos_contract.actions import PermissionPolicy, Presence, Preset
from logos_contract.artifacts import SignalKind

from logos_engine.harness import ActionPipeline, Workspace, work
from logos_engine.harness.signals import signals_of

from .toy_engine import GIVE_UP_REPLIES, TOY, ToyCtx

REASON = "no tool can write a greeting in this language"


def _pipeline(ctx, ws) -> ActionPipeline:
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)


async def test_an_accepted_give_up_records_a_stage_gap_with_the_label_and_the_check_reason():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    await work(ctx, TOY, ws, _pipeline(ctx, ws))
    (signal,) = [s for s in signals_of(ws) if s.kind is SignalKind.stage_gap]
    item = TOY.contract[0]
    reason = item.check(ws).reason
    assert reason and signal.detail == f"{item.plain_label}: {reason}"
    assert signal.refs.object == item.key and signal.stage == "toy"
    assert REASON not in signal.detail  # the agent's words stay out of it


async def test_a_refused_give_up_records_no_signal():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    item = replace(TOY.contract[0], give_up_refusal=lambda _ws: "a round is free: search again")
    await work(ctx, replace(TOY, contract=[item, *TOY.contract[1:]]), ws, _pipeline(ctx, ws))
    assert not [s for s in signals_of(ws) if s.kind is SignalKind.stage_gap]
