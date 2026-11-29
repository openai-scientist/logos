"""The researcher accepts the final claim of each main hypothesis, after the unseal and the
interpretation, with a sentence of their own words. Code stores the sentence and who gave it; an
agent alone, a missing sentence and an absent researcher never make an acceptance."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from logos_contract.actions import FLOORS, ActionGroup, Level, PermissionPolicy, Presence, Preset
from logos_engine.answering import under_answer
from logos_engine.harness import ActionPipeline, Actor, Outcome, Workspace
from logos_engine.harness.actions import _answer_text, _answered_by
from logos_engine.harness.spec import _gaps
from logos_engine.testing import ProbeCtx
from logos_engine.testing.gate import answered as held_answer

from logos_execution import handoff
from logos_execution.checkpoints import CHECKPOINTS
from logos_execution.engine import ENGINE_KEY
from logos_execution.tools.acceptance import ACCEPT_CLAIM, KEY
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
def answered(ws, by: str, text: str = ""):
    """The words the pipeline gives a tool when the one who approved it has answered."""
    who, said = _answered_by.set(by), _answer_text.set(text)
    if by == "researcher":
        held_answer(ws._ctx, option_id="accept", label="accept", text=text, by=by, gate_id="test")
    try:
        with under_answer("gate:test" if by == "researcher" else ""):
            yield
    finally:
        _answered_by.reset(who)
        _answer_text.reset(said)


def accept(ctx, ws, hid="H1"):
    return world.call(ctx, ws, "accept_claim", hypothesis_id=hid)


def test_a_claim_is_accepted_with_the_sentence_the_researcher_typed(opened):
    ctx, ws = opened
    with answered(ws, "researcher", SENTENCE):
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


def test_an_agent_alone_cannot_accept_a_claim(opened):
    ctx, ws = opened
    # no researcher answered: the default of the pipeline is the agent
    assert "only the researcher" in accept(ctx, ws)["error"]
    # an answer the agent gave itself, with words, is still no researcher's answer
    with answered(ws, "agent", SENTENCE):
        assert "only the researcher" in accept(ctx, ws)["error"]
    assert listing(ws, KEY) == []
    assert handoff.build_bundle(ws).claim_acceptances == []


def test_an_approval_without_the_sentence_accepts_nothing(opened):
    ctx, ws = opened
    with answered(ws, "researcher", ""):
        assert "one sentence of their own words" in accept(ctx, ws)["error"]
    assert listing(ws, KEY) == []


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


def test_a_prior_look_declared_after_the_lock_limits_the_claim_and_keeps_the_plan(opened):
    from logos_analysis.verdict import weak_confirmation
    from logos_contract.handoff_decisions import PRIOR_LOOK, PRIOR_LOOK_SUBJECT
    from logos_engine import decisions

    from logos_execution.report.claims import failed_musts, with_declared_prior
    from logos_execution.workspace import plan_of, snapshot_of

    _, ws = opened
    base = plan_of(ws)
    plan = base.model_copy(
        update={
            "hypotheses": [
                {**h, "workbench": False, "prior_knowledge": {"status": "not_recorded"}}
                for h in base.hypotheses
            ]
        }
    )

    def judged():
        now = with_declared_prior(plan, decisions.of_workspace(ws, plan.decisions))
        h = next(h for h in now.hypotheses if h["id"] == "H1")
        kinds = {m.kind for m in failed_musts(snapshot_of(ws), h)}
        return weak_confirmation(h), "prior_knowledge_not_recorded" in kinds, now

    before = judged()
    assert before[0] is None and before[1] is True  # control: no declaration, nothing changes
    decisions.note(
        ws,
        plan.decisions,
        stage="execution",
        kind=PRIOR_LOOK,
        subject=PRIOR_LOOK_SUBJECT,
        value="seen",
        by="researcher",
        reason="An earlier run already showed the result.",
        answer=held_answer(
            ws._ctx,
            option_id="accept",
            label="accept",
            text="",
            by="researcher",
            gate_id="teach-back",
        ),
    )
    weak, unrecorded, _now = judged()
    assert weak is not None and unrecorded is False
    # the locked plan is never rewritten
    assert {h["prior_knowledge"]["status"] for h in plan.hypotheses} == {"not_recorded"}
