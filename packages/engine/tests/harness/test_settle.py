"""Work that a tool defers is done before anyone reads: the next call of another tool, a look of
an agent, a check of the contract and the release of the tools."""

import asyncio
from dataclasses import replace

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.harness import (
    ActionPipeline,
    HarnessTool,
    ItemState,
    Workspace,
    bound_tools,
    bound_workspace,
    current_tools,
    work,
)
from logos_engine.harness.loop import _builtins, agent_tools, peek

from .toy_engine import GOOD_REPLIES, SET_GREETING, TOY, ToyCtx, set_greeting_tool


class RuntimeInterrupt(Exception):
    pass


def _spec(done: list[str], defers: tuple[bool, bool]):
    def settle(ctx, ws) -> None:
        done.append("settled")

    first = HarnessTool(set_greeting_tool, SET_GREETING.name, defers=defers[0])
    return replace(TOY, tools=[first], settle=settle)


def _run(tool, ctx, args):
    return asyncio.run(tool.run(ctx, args))


def test_a_call_that_defers_settles_nothing_and_another_call_settles_first(ctx, ws, pipeline):
    done: list[str] = []
    for defers, expected in ((True, []), (False, ["settled"])):
        done.clear()
        spec = _spec(done, (defers, False))
        with bound_workspace(ws), bound_tools(spec, pipeline):
            tool = next(t for t in current_tools() if t.name == set_greeting_tool.name)
            _run(tool, ctx, set_greeting_tool.args(text="hi"))
            assert done == expected


def test_a_look_of_an_agent_and_a_check_of_the_contract_settle_first(ctx, ws):
    done: list[str] = []
    spec = _spec(done, (True, False))
    looks = {t.name: t for t in _builtins(spec, ws, [])}
    looks["read_object"].run(ctx, looks["read_object"].args(name="greeting"))
    looks["contract_status"].run(ctx, looks["contract_status"].args())
    assert done == ["settled", "settled"]
    assert peek(spec.contract, ws)


def _settle_that_waits_on_the_loop(done: list[str]):
    """A settle that waits for a coroutine of the running loop, as a runner job does. On the thread
    of the loop that wait can never end, so it times out here instead of hanging."""
    loop = asyncio.get_running_loop()

    def settle(ctx, ws) -> None:
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=2)
        done.append("settled")

    return settle


async def test_the_tools_that_are_released_settle_what_the_last_call_left(ctx, ws, pipeline):
    done: list[str] = []
    spec = replace(_spec(done, (True, False)), settle=_settle_that_waits_on_the_loop(done))
    async with agent_tools(spec, pipeline, ctx, ws):
        assert done == []
    assert done == ["settled"]


async def test_a_stop_of_the_agent_leaves_the_deferred_work_due(ctx, ws, pipeline):
    done: list[str] = []
    spec = _spec(done, (True, False))
    with pytest.raises(RuntimeInterrupt):
        async with agent_tools(spec, pipeline, ctx, ws):
            raise RuntimeInterrupt
    assert done == []


async def test_the_repair_loop_leaves_the_event_loop_free_for_a_settle():
    done: list[str] = []
    toy_ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
    ws = Workspace(toy_ctx)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(toy_ctx, ws, policy, "toy", [], lambda: None)
    spec = replace(TOY, settle=_settle_that_waits_on_the_loop(done))

    status = await work(toy_ctx, spec, ws, pipeline)

    assert status["greeting"].state is ItemState.green
    assert done


def test_a_settle_that_names_its_work_emits_one_event_with_the_work_and_the_milliseconds(ctx, ws):
    spec = replace(
        _spec([], (True, False)), settle=lambda c, w: {"screening": 120, "map_draft": 35}
    )
    looks = {t.name: t for t in _builtins(spec, ws, [])}
    looks["contract_status"].run(ctx, looks["contract_status"].args())
    (event,) = [p for t, p in ctx.emitted if t == "toy.settle"]
    assert event["work"] == {"screening": 120, "map_draft": 35} and event["ms"] >= 0


def test_a_settle_that_is_instant_and_names_no_work_leaves_no_event(ctx, ws):
    spec = _spec([], (True, False))
    looks = {t.name: t for t in _builtins(spec, ws, [])}
    looks["contract_status"].run(ctx, looks["contract_status"].args())
    assert not [t for t, _ in ctx.emitted if t == "toy.settle"]


def test_a_value_outside_the_enum_of_now_is_refused_and_the_tool_does_not_run(ctx, ws, pipeline):
    from logos_engine.harness.loop import outside_enum

    ran: list[str] = []
    open_ids = ["a", "b"]

    def schema(w):
        return {
            "type": "object",
            "properties": {"text": {"type": "string", "enum": list(open_ids)}},
        }

    def run(c, args):
        ran.append(args.text)
        return {"ok": True}

    tool = replace(set_greeting_tool, run=run)
    spec = replace(TOY, tools=[HarnessTool(tool, SET_GREETING.name, schema=schema)], settle=None)
    with bound_workspace(ws), bound_tools(spec, pipeline):
        wrapped = next(t for t in current_tools() if t.name == tool.name)
        assert _run(wrapped, ctx, tool.args(text="a")) == {"ok": True}
        open_ids.remove("a")  # the workspace changed after the task opened
        refused = _run(wrapped, ctx, tool.args(text="a"))
    assert ran == ["a"]
    assert "not one of the values" in refused["error"] and "Use one of: b" in refused["error"]
    # a list property is checked item by item
    listed = {"properties": {"ids": {"type": "array", "items": {"enum": ["x"]}}}}
    assert outside_enum(listed, {"ids": ["x", "y"]}).startswith("ids 'y'")
    assert outside_enum(listed, {"ids": ["x"]}) == ""


def test_a_value_the_deferred_work_makes_is_accepted_by_the_next_tool(ctx, ws, pipeline):
    open_ids = ["a"]

    def settle(c, w) -> None:
        if "b" not in open_ids:
            open_ids.append("b")  # the work a tool left: it makes the value the next call uses

    def schema(w):
        return {
            "type": "object",
            "properties": {"text": {"type": "string", "enum": list(open_ids)}},
        }

    ran: list[str] = []
    tool = replace(set_greeting_tool, run=lambda c, args: ran.append(args.text) or {"ok": True})
    spec = replace(TOY, tools=[HarnessTool(tool, SET_GREETING.name, schema=schema)], settle=settle)
    with bound_workspace(ws), bound_tools(spec, pipeline):
        wrapped = next(t for t in current_tools() if t.name == tool.name)
        assert _run(wrapped, ctx, tool.args(text="b")) == {"ok": True}
    assert ran == ["b"]


def test_a_call_code_can_refuse_is_refused_before_the_pipeline_asks_anything(ctx, ws, pipeline):
    ran: list[str] = []
    tool = replace(set_greeting_tool, run=lambda c, args: ran.append(args.text) or {"ok": True})
    ht = HarnessTool(
        tool,
        SET_GREETING.name,
        precheck=lambda args: "no one waits for this" if not args.text else None,
    )
    spec = replace(TOY, tools=[ht], settle=None)
    with bound_workspace(ws), bound_tools(spec, pipeline):
        wrapped = next(t for t in current_tools() if t.name == tool.name)
        refused = _run(wrapped, ctx, tool.args(text=""))
        assert refused == {"error": "no one waits for this"}
        assert ran == [] and not pipeline.entries()  # nothing was asked, nothing was recorded
        assert _run(wrapped, ctx, tool.args(text="hi")) == {"ok": True}
