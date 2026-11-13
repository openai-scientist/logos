"""Derived objects: computed again only when what they read changes, in the background when units
run at once, waited for only by the readers that need them, never taken for met while they are
still being computed."""

import asyncio
import threading
import time
from dataclasses import replace

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.harness import (
    ActionPipeline,
    Actor,
    Budgets,
    CheckResult,
    ContractItem,
    HarnessSettings,
    HarnessTool,
    ItemState,
    Workspace,
    bound_workspace,
    work,
)
from logos_engine.harness.derive import Derivations, Derive, bound_derivations
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.loop import NOT_JUDGED, _builtins, _call, _wrapped
from logos_engine.harness.spec import to_engine_spec
from logos_engine.spec import SpecError

from .conftest import FakeCtx
from .toy_engine import GOOD_REPLIES, SET_GREETING, TOY, ToyCtx, set_greeting_tool


def _derivations(ctx, ws, derives, background, known=None):
    known = known if known is not None else {}
    return Derivations(ctx, ws, derives, "1", background=background, known=known)


def _screening(log: list[str]):
    """The two parts of a screening: one reads the recipe, one the recipe and the outcome."""

    def base(ctx, ws):
        log.append("base")
        return {"recipe": ws.get("recipe")}

    def by_outcome(ctx, ws):
        log.append("outcome")
        return {"outcome": ws.get("outcome")}

    return [
        Derive("screening_base", ("recipe",), base),
        Derive("screening_outcome", ("recipe", "outcome"), by_outcome),
    ]


async def test_a_put_outside_the_reads_computes_nothing_and_an_outcome_reruns_only_its_part():
    ctx, log = FakeCtx(), []
    ws = Workspace(ctx)
    ws.put("recipe", {"steps": 1}, Actor.code)
    ws.put("outcome", "salary", Actor.code)
    d = _derivations(ctx, ws, _screening(log), background=False)
    d.start()
    await d.settle_all()
    assert sorted(log) == ["base", "outcome"]
    ws.put("intent", {"question": "why"}, Actor.code)
    await d.settle_all()
    assert d.runs == {"screening_base": 1, "screening_outcome": 1}
    ws.put("outcome", "hours", Actor.code)
    await d.settle_all()
    assert d.runs == {"screening_base": 1, "screening_outcome": 2}
    assert ws.get("screening_outcome") == {"outcome": "hours"}
    await d.close()


async def test_a_key_already_computed_is_not_computed_again_on_a_rerun():
    ctx, log = FakeCtx(), []
    ws = Workspace(ctx)
    ws.put("recipe", {"steps": 1}, Actor.code)
    known: dict[str, str] = {}
    first = _derivations(ctx, ws, _screening(log)[:1], background=False, known=known)
    await first.settle_all()
    again = _derivations(ctx, ws, _screening(log)[:1], background=False, known=known)
    await again.settle_all()
    assert log == ["base"] and again.runs["screening_base"] == 0


def _meeting(started: list[str], both: threading.Event, seen: list[bool]):
    """Two computations that each wait (up to a second) until the other has started."""

    def compute(name):
        def run(ctx, ws):
            started.append(name)
            if len(started) == 2:
                both.set()
            seen.append(both.wait(timeout=1.0 if len(started) == 1 else 0.0) or both.is_set())
            return {"done": name}

        return run

    return [
        Derive("left", ("recipe",), compute("left")),
        Derive("right", ("recipe",), compute("right")),
    ]


@pytest.mark.parametrize("background", [True, False])
async def test_two_independent_derived_objects_overlap_only_in_the_background(background):
    ctx = FakeCtx()
    ws = Workspace(ctx)
    started, seen = [], []
    d = _derivations(ctx, ws, _meeting(started, threading.Event(), seen), background=background)
    d.start()
    ws.put("recipe", {"steps": 1}, Actor.code)
    await d.settle_all()
    # in the background both start before either ends; one at a time, the first never sees
    # the second start
    assert seen[0] is background
    await d.close()


async def test_a_result_whose_inputs_changed_while_it_ran_is_dropped_and_computed_again():
    ctx = FakeCtx()
    ws = Workspace(ctx)
    ws.put("recipe", {"steps": 1}, Actor.code)
    gate = threading.Event()

    def slow(ctx_, ws_):
        seen = ws_.get("recipe")["steps"]
        if seen == 1:
            gate.wait(timeout=2)
        return {"steps_seen": seen}

    d = _derivations(ctx, ws, [Derive("card", ("recipe",), slow)], background=True)
    d.start()
    await asyncio.sleep(0.05)
    ws.put("recipe", {"steps": 2}, Actor.code)
    gate.set()
    await d.settle_all()
    assert ws.versions("card") == [{"steps_seen": 2}]  # the result for the old recipe never landed
    spans = [p["result"] for t, p in ctx.emitted if t == "toy.span"]
    assert spans == ["cancelled", "accepted"]
    await d.close()


async def test_a_tool_that_needs_nothing_does_not_wait_and_one_that_needs_it_does():
    ctx = ToyCtx(GOOD_REPLIES)
    ws = Workspace(ctx)
    release = threading.Event()

    def slow(ctx_, ws_):
        release.wait(timeout=5)
        return {"ready": True}

    d = _derivations(ctx, ws, [Derive("card", ("recipe",), slow)], background=True)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    free = _wrapped(HarnessTool(set_greeting_tool, SET_GREETING.name), SET_GREETING, pipeline)
    held = _wrapped(
        HarnessTool(set_greeting_tool, SET_GREETING.name, needs=("card",)), SET_GREETING, pipeline
    )
    with bound_workspace(ws), bound_derivations(d):
        d.start()
        ws.put("recipe", {"steps": 1}, Actor.code)
        await asyncio.sleep(0.01)
        began = time.monotonic()
        answer = await free.run(ctx, set_greeting_tool.args(text="Hello"))
        assert answer == {"ok": True} and time.monotonic() - began < 1
        assert ws.get("card") is None  # the derived object was still being computed
        waiting = asyncio.ensure_future(held.run(ctx, set_greeting_tool.args(text="Hello again")))
        await asyncio.sleep(0.1)
        assert not waiting.done()
        release.set()
        assert await waiting == {"ok": True}
        assert ws.get("card") == {"ready": True}
        await d.close()


async def test_a_reader_that_waits_past_the_limit_goes_on_with_the_old_version_named_stale():
    ctx = FakeCtx()
    ws = Workspace(ctx)
    release = threading.Event()

    def slow(ctx_, ws_):
        release.wait(timeout=5)
        return {"words": "late"}

    d = Derivations(
        ctx,
        ws,
        [Derive("plain", ("recipe",), slow, slot="model")],
        "1",
        background=True,
        known={},
        model_wait_s=0.05,
    )
    d.start()
    ws.put("recipe", {"steps": 1}, Actor.code)
    assert await d.ready(["plain"]) == ["plain"]
    release.set()
    assert await d.ready(["plain"]) == []
    await d.close()


# -- in the repair loop ----------------------------------------------------------------------------


def _greeting_count(ws):
    card = ws.get("card")
    if card is None:
        return CheckResult(False, "no card")
    return CheckResult(card["greeting"] is not None, "the card has no greeting")


def _card(ctx, ws):
    greeting = ws.get("greeting")
    return {"greeting": greeting["text"] if greeting else None}


DERIVED_TOY = replace(
    TOY,
    contract=[*TOY.contract, ContractItem("card", "card", _greeting_count, needs=("card",))],
    derives=[Derive("card", ("greeting",), _card)],
)


def _settings(concurrency: int) -> HarnessSettings:
    return HarnessSettings(concurrency=concurrency)


@pytest.mark.parametrize("concurrency", [1, 2])
async def test_the_repair_loop_derives_what_its_items_need_one_at_a_time_or_at_once(concurrency):
    ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
    ctx.settings = _settings(concurrency)
    ws = Workspace(ctx)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    status = await work(ctx, DERIVED_TOY, ws, pipeline)
    assert status["greeting"].state is ItemState.green
    assert status["card"].state is ItemState.green
    assert ws.get("card") == {"greeting": "Hello world"}


async def test_the_repair_loop_keeps_waiting_for_a_model_derived_object_past_the_call_limit():
    """A reader of a derived object a model computes waits at most the call limit at a time;
    the repair loop waits again while it still runs instead of ending with its item unjudged."""
    ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
    ctx.settings = _settings(2)
    ws = Workspace(ctx)
    ws.put("greeting", {"text": "Hello world"}, Actor.code)

    def slow(ctx_, ws_):
        time.sleep(0.5)
        return _card(ctx_, ws_)

    spec = replace(
        DERIVED_TOY,
        derives=[Derive("card", ("greeting",), slow, slot="model")],
        budgets=Budgets(call_s=0.1),
    )
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    status = await work(ctx, spec, ws, pipeline)
    assert status["card"].state is ItemState.green, status["card"].reason


async def test_an_item_whose_derived_object_is_being_computed_is_not_judged_met():
    from logos_engine.harness.loop import settled_refresh

    ctx = ToyCtx(GOOD_REPLIES)
    ctx.settings = _settings(2)
    ws = Workspace(ctx)
    ws.put("greeting", {"text": "Hello"}, Actor.code)
    ws.put("card", {"greeting": "Hello"}, Actor.code)  # an old version that would pass
    release = threading.Event()

    def slow(ctx_, ws_):
        release.wait(timeout=5)
        return _card(ctx_, ws_)

    spec = replace(DERIVED_TOY, derives=[Derive("card", ("greeting",), slow)])
    d = _derivations(ctx, ws, spec.derives, background=True)
    with bound_derivations(d):
        d.start()
        status = await settled_refresh(ctx, spec, ws, {})
        assert status["card"].state is ItemState.red
        assert status["card"].reason == NOT_JUDGED.format(names="card")
        release.set()
        await d.settle_all()
        status = await settled_refresh(ctx, spec, ws, status)
        assert status["card"].state is ItemState.green  # the same check, once computed
        await d.close()


async def test_a_stage_past_its_time_limit_leaves_no_gap_for_an_item_still_being_judged():
    ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
    ctx.settings = HarnessSettings(concurrency=2, enforce_budgets=True)
    ws = Workspace(ctx)
    ws.put("greeting", {"text": "Hello"}, Actor.code)

    def slow(ctx_, ws_):
        time.sleep(0.3)
        return _card(ctx_, ws_)

    spec = replace(
        DERIVED_TOY, derives=[Derive("card", ("greeting",), slow)], budgets=Budgets(stage_s=0)
    )
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    status = await work(ctx, spec, ws, pipeline)
    assert status["card"].state is ItemState.green
    assert "time limit" not in status["card"].reason
    assert not [e for e in pipeline.entries() if e.reason.startswith("card is left as a gap")]


async def test_a_rerun_of_the_step_does_not_derive_again_what_its_journal_holds():
    ctx = ToyCtx(GOOD_REPLIES, budget=2_000)
    ws = Workspace(ctx)
    runs: list[str] = []

    def counted(ctx_, ws_):
        runs.append("card")
        return _card(ctx_, ws_)

    spec = replace(DERIVED_TOY, derives=[Derive("card", ("greeting",), counted)])
    state = HarnessState()
    journal = Journal(ctx, state, persist=False)
    ws = Workspace(ctx, journal)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    await work(ctx, spec, ws, pipeline, journal)
    count = len(runs)
    await work(ctx, spec, ws, pipeline, journal)
    assert len(runs) == count and state.derived["card"]


def test_a_spec_whose_reader_needs_an_unknown_derived_object_is_refused():
    broken = replace(
        TOY, tools=[HarnessTool(set_greeting_tool, SET_GREETING.name, needs=("nowhere",))]
    )
    with pytest.raises(SpecError, match="nowhere"):
        to_engine_spec(broken)
    with pytest.raises(SpecError, match="reads itself"):
        to_engine_spec(replace(TOY, derives=[Derive("card", ("card",), _card)]))


async def test_a_version_a_derived_object_puts_records_the_unit_that_computed_it():
    ctx = FakeCtx()
    state = HarnessState()
    ws = Workspace(ctx, Journal(ctx, state, persist=False))
    ws.put("greeting", {"text": "Hello"}, Actor.code)
    d = _derivations(ctx, ws, [Derive("card", ("greeting",), _card)], background=False)
    await d.settle_all()
    assert state.put_units["card"] == {"1": "derive:card"}


async def test_every_computation_emits_a_derive_span():
    ctx = FakeCtx()
    ws = Workspace(ctx)
    ws.put("greeting", {"text": "Hello"}, Actor.code)
    d = _derivations(ctx, ws, [Derive("card", ("greeting",), _card)], background=False)
    await d.settle_all()
    (span,) = [p for t, p in ctx.emitted if t == "toy.span"]
    assert span["kind"] == "derive" and span["name"] == "card" and span["result"] == "accepted"
    assert span["ms"] >= 0


async def test_a_look_of_the_agent_waits_for_the_derived_objects_the_stage_names_for_looks():
    ctx = ToyCtx(GOOD_REPLIES)
    ws = Workspace(ctx)
    release = threading.Event()

    def slow(ctx_, ws_):
        release.wait(timeout=5)
        return {"ready": True}

    d = _derivations(ctx, ws, [Derive("card", ("recipe",), slow)], background=True)
    named = replace(TOY, look_needs=("card",))
    plain = {t.name: t for t in _builtins(TOY, ws, [])}
    held = {t.name: t for t in _builtins(named, ws, [])}
    with bound_workspace(ws), bound_derivations(d):
        d.start()
        ws.put("recipe", {"steps": 1}, Actor.code)
        await asyncio.sleep(0.01)
        # a stage that names nothing is not held: the look answers while the object computes
        free = await asyncio.wait_for(_call(plain["read_object"], ctx, {"name": "card"}), 1)
        assert "error" in free  # not computed yet: there is no such object
        waiting = asyncio.ensure_future(_call(held["read_object"], ctx, {"name": "card"}))
        status = asyncio.ensure_future(_call(held["contract_status"], ctx, None))
        await asyncio.sleep(0.1)
        assert not waiting.done() and not status.done()
        release.set()
        assert '"ready": true' in (await waiting)["value"]
        await status
        await d.close()


@pytest.mark.parametrize("background", [False, True])
async def test_a_derived_object_never_makes_itself_due_by_what_it_writes_into_its_own_reads(
    background,
):
    ctx = FakeCtx()
    ws = Workspace(ctx)
    ws.put("recipe", {"steps": 1}, Actor.code)

    def screen(ctx_, ws_):
        ws_.put("notes", ["a gap"], Actor.code)  # an object the computation reads and writes
        return {"found": 1}

    d = _derivations(ctx, ws, [Derive("screening", ("recipe", "notes"), screen)], background)
    d.start()
    await asyncio.wait_for(d.settle_all(), 5)  # a derived object that wakes itself never ends
    assert d.runs["screening"] == 1 and not d.due("screening")
    ws.put("notes", ["a gap of a tool"], Actor.code)  # another writer still makes it due
    assert d.due("screening")
    await asyncio.wait_for(d.settle_all(), 5)  # a derived object that wakes itself never ends
    assert d.runs["screening"] == 2
    await d.close()


async def test_waiting_for_the_first_of_two_objects_returns_when_one_ends_and_the_other_runs_on():
    ctx = FakeCtx()
    ws = Workspace(ctx)
    ws.put("recipe", {"steps": 1}, Actor.code)
    release = threading.Event()

    def slow(ctx, ws):
        release.wait(timeout=5)
        return {"slow": 1}

    d = _derivations(
        ctx,
        ws,
        [Derive("slow", ("recipe",), slow), Derive("fast", ("recipe",), lambda c, w: {"fast": 1})],
        background=True,
    )
    d.start()
    try:
        # the contrast: waiting for both is waiting for the slow one
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(d.ready(["slow", "fast"]), 0.3)
        await asyncio.wait_for(d.first_ready(["slow", "fast"]), 3)
        assert ws.get("fast") == {"fast": 1} and ws.get("slow") is None
        assert d.running() == {"slow"}
    finally:
        release.set()
        await d.close()


async def test_waiting_for_the_first_object_returns_at_once_when_none_is_computing():
    ctx = FakeCtx()
    ws = Workspace(ctx)
    ws.put("recipe", {"steps": 1}, Actor.code)
    d = _derivations(ctx, ws, [Derive("one", ("recipe",), lambda c, w: {"one": 1})], False)
    d.start()
    await asyncio.wait_for(d.first_ready(["one"]), 1)  # not in the background: nothing runs
    await d.close()
