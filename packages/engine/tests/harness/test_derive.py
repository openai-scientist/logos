"""Derived objects: an item is never taken for met while its derived object is still being
computed, and a rerun does not derive again what the journal holds."""

import threading
from dataclasses import replace

from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.harness import (
    ActionPipeline,
    Actor,
    CheckResult,
    ContractItem,
    HarnessSettings,
    ItemState,
    Workspace,
    work,
)
from logos_engine.harness.derive import Derivations, Derive, bound_derivations
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.loop import NOT_JUDGED

from .toy_engine import GOOD_REPLIES, TOY, ToyCtx


def _derivations(ctx, ws, derives, background, known=None):
    known = known if known is not None else {}
    return Derivations(ctx, ws, derives, "1", background=background, known=known)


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
