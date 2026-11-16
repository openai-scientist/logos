"""The researcher accepts the final claim of each main hypothesis, after the unseal and the
interpretation, with a sentence of their own words. Code stores the sentence and who gave it; an
agent alone, a missing sentence and an absent researcher never make an acceptance."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from logos_contract.actions import FLOORS, ActionGroup, Level, PermissionPolicy, Presence, Preset
from logos_engine.harness import ActionPipeline, Actor, Outcome, Workspace
from logos_engine.harness.actions import _answer_text, _answered_by
from logos_engine.harness.spec import _gaps
from logos_engine.testing import ProbeCtx

from logos_execution import handoff, items
from logos_execution.checkpoints import CHECKPOINTS
from logos_execution.engine import ENGINE_KEY
from logos_execution.tools.acceptance import ACCEPT_CLAIM, KEY, _claim_words, open_hypotheses
from logos_execution.workspace import listing, put
from tests.support import world

SENTENCE = "The two columns go together in this table; it does not show that one causes the other."


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("acceptance"))


@pytest.fixture
def opened(w):
    """A run after the unseal and the interpretation."""
    ctx, ws = world.prepared(w)
    world.call(ctx, ws, "request_unseal")
    put(ws, "interpretation", {"readings": [], "findings": []})
    return ctx, ws


@contextmanager
def answered(by: str, text: str = ""):
    """The words the pipeline gives a tool when the one who approved it has answered."""
    who, said = _answered_by.set(by), _answer_text.set(text)
    try:
        yield
    finally:
        _answered_by.reset(who)
        _answer_text.reset(said)


def accept(ctx, ws, hid="H1"):
    return world.call(ctx, ws, "accept_claim", hypothesis_id=hid)


def test_a_claim_is_accepted_with_the_sentence_the_researcher_typed(opened):
    ctx, ws = opened
    with answered("researcher", SENTENCE):
        done = accept(ctx, ws)
    assert done["ok"] and done["still_open"] == ["H2"]
    (entry,) = listing(ws, KEY)
    assert entry["hypothesis_id"] == "H1" and entry["accepted"] is True
    assert entry["teach_back"] == SENTENCE and entry["by"] == "user"
    bundle = handoff.build_bundle(ws)
    (kept,) = bundle.claim_acceptances
    assert (kept.hypothesis_id, kept.teach_back, kept.by, kept.accepted) == (
        "H1",
        SENTENCE,
        "user",
        True,
    )
    assert kept.at == entry["at"]


def test_the_question_shows_the_estimate_the_margin_and_the_strongest_limit(opened):
    ctx, ws = opened
    (verdict,) = [v for v in handoff.layered_verdicts(ws) if v["experiment_id"] == "H1-main"]
    asked = _claim_words(ws, "H1")
    estimate = next(
        r["estimate"] for r in handoff.all_results(ws).values() if r["experiment_id"] == "H1-main"
    )
    assert f"What the data show: {verdict['headline']['text']}" in asked
    assert f"{estimate['value']:.3g}" in asked and f"{estimate['ci_low']:.3g}" in asked
    assert "margin that matters" in asked
    # the verdict and the assessment come after what the data show, never first
    assert asked.index("What the data show") < asked.index("(Verdict ")


def test_a_teach_back_that_names_no_limit_is_accepted_with_a_warning(opened):
    ctx, ws = opened
    silent = "Home support goes with higher recovery."
    with answered("researcher", silent):
        done = accept(ctx, ws)
    # never a refusal: the claim is accepted, and the warning quotes the limit it left out
    assert done["ok"] and done["warning"].startswith("the sentence does not name the strongest")
    (kept,) = handoff.build_bundle(ws).claim_acceptances
    assert kept.teach_back == silent and kept.warning == done["warning"]


def test_a_teach_back_that_names_the_limit_carries_no_warning(opened):
    ctx, ws = opened
    (verdict,) = [v for v in handoff.layered_verdicts(ws) if v["experiment_id"] == "H1-main"]
    assert verdict["headline"]["limit"] == "association"
    with answered("researcher", SENTENCE):
        done = accept(ctx, ws)
    assert "warning" not in done
    (kept,) = handoff.build_bundle(ws).claim_acceptances
    assert kept.warning == "" and "warning" not in kept.model_dump()


def test_an_agent_alone_cannot_accept_a_claim(opened):
    ctx, ws = opened
    # no researcher answered: the default of the pipeline is the agent
    assert "only the researcher" in accept(ctx, ws)["error"]
    # an answer the agent gave itself, with words, is still no researcher's answer
    with answered("agent", SENTENCE):
        assert "only the researcher" in accept(ctx, ws)["error"]
    assert listing(ws, KEY) == []
    assert handoff.build_bundle(ws).claim_acceptances == []


def test_an_approval_without_the_sentence_accepts_nothing(opened):
    ctx, ws = opened
    with answered("researcher", ""):
        assert "one sentence of their own words" in accept(ctx, ws)["error"]
    assert listing(ws, KEY) == []


def test_a_claim_is_refused_before_the_unseal_the_interpretation_and_once_accepted(w):
    ctx, ws = world.prepared(w)
    with answered("researcher", SENTENCE):
        assert "sealed" in accept(ctx, ws)["error"]
        world.call(ctx, ws, "request_unseal")
        assert "interpretation is not written" in accept(ctx, ws)["error"]
        put(ws, "interpretation", {"readings": [], "findings": []})
        assert "not a hypothesis of the plan" in accept(ctx, ws, "H9")["error"]
        assert accept(ctx, ws)["ok"]
        assert "accepted already" in accept(ctx, ws)["error"]
    assert [a["hypothesis_id"] for a in listing(ws, KEY)] == ["H1"]


def test_the_item_is_red_until_every_claim_is_accepted_and_code_asks_for_the_first_open(opened):
    ctx, ws = opened
    assert "H1 has no accepted claim" in items.check_claim_acceptance(ws).reason
    call = items.claim_acceptance_call(ws)
    assert call is not None and call[0] == "accept_claim" and call[1].hypothesis_id == "H1"
    with answered("researcher", SENTENCE):
        accept(ctx, ws, "H1")
    assert open_hypotheses(ws) == ["H2"]
    assert items.claim_acceptance_call(ws)[1].hypothesis_id == "H2"
    with answered("researcher", SENTENCE):
        accept(ctx, ws, "H2")
    assert items.check_claim_acceptance(ws).ok and items.claim_acceptance_call(ws) is None


def test_a_claim_is_pinned_so_no_preset_lets_the_agent_accept_it():
    assert ACCEPT_CLAIM.group is ActionGroup.pinned and FLOORS[ActionGroup.pinned] is Level.must_ask
    assert "execution.accept_claim" in CHECKPOINTS


async def test_an_absent_researcher_leaves_the_claim_open_and_the_run_with_the_gap():
    ctx = ProbeCtx(ENGINE_KEY, [])
    ws = Workspace(ctx)
    away = PermissionPolicy(presets={ENGINE_KEY: Preset.autopilot}, presence=Presence.away)
    pipeline = ActionPipeline(ctx, ws, away, ENGINE_KEY, [], lambda: None, checkpoints=CHECKPOINTS)
    ran = []

    async def run():
        ran.append(True)

    outcome = await pipeline.submit(ACCEPT_CLAIM, {"hypothesis_id": "H1"}, Actor.agent, run)
    assert outcome is Outcome.queued and ran == []
    assert ws.get(KEY) is None  # no acceptance of anyone is stored
    state = SimpleNamespace(status={}, entries=pipeline.entries(), review=None, stage_review=None)
    assert "ready_to_accept_claim" in _gaps(state)
