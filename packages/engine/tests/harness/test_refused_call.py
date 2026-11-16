"""A call refused before its tool runs (by a guard or by the researcher) reads as failed in the
``agent.tool`` event, as a refusal the tool returns itself does; a call that ran or waits for an
answer reads ok."""

from dataclasses import replace

from logos_contract.actions import Level, PermissionPolicy, Presence, Preset

from logos_engine.harness import ActionPipeline, HarnessTool, Outcome, Workspace, work
from logos_engine.testing import tool_reply

from .toy_engine import FINISH, SET_GREETING, TOY, ToyCtx, set_greeting_tool

NOT_NOPE = "the greeting is not 'nope'"


def _no_nope(action, args) -> str | None:
    return NOT_NOPE if args.get("text") == "nope" else None


def _calls(ctx: ToyCtx) -> list[dict]:
    return [
        e
        for e in ctx.events
        if e["type"].endswith("agent.tool") and e.get("tool") == "set_greeting"
    ]


async def _run(spec, replies, guards=(), preset=Preset.autopilot, presence=Presence.present):
    ctx = ToyCtx(replies, budget=10_000)
    ws = Workspace(ctx)
    policy = PermissionPolicy(presets={"toy": preset}, presence=presence)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", list(guards), lambda: None)
    await work(ctx, spec, ws, pipeline)
    return ctx, ws, pipeline


async def test_a_call_a_guard_refuses_reads_failed_with_its_reason():
    replies = [
        tool_reply(("set_greeting", {"text": "nope"})),
        tool_reply(("set_greeting", {"text": "Hello world"})),
        tool_reply(FINISH),
    ]
    ctx, ws, pipeline = await _run(TOY, replies, guards=[_no_nope])
    refused, ran = _calls(ctx)
    assert refused["ok"] is False and refused["cause"] == "refused"
    assert NOT_NOPE in refused["error"]
    # positive control: the same tool, called so that the guard lets it run, reads ok
    assert ran["ok"] is True and "cause" not in ran
    assert [e.outcome for e in pipeline.entries()][:2] == [Outcome.refused, Outcome.done]
    assert ws.get("greeting") == {"text": "Hello world"}


async def test_a_call_waiting_for_the_researcher_still_reads_ok():
    # control: a queued call is not a refusal; only a refused one turns ok to false
    ask = HarnessTool(set_greeting_tool, SET_GREETING.name, hint=lambda _: Level.must_ask)
    replies = [tool_reply(("set_greeting", {"text": "Hello world"})), tool_reply(FINISH)]
    ctx, ws, pipeline = await _run(replace(TOY, tools=[ask]), replies, presence=Presence.away)
    assert [e.outcome for e in pipeline.entries()][:1] == [Outcome.queued]
    (queued, *_) = _calls(ctx)
    assert queued["ok"] is True and "cause" not in queued
