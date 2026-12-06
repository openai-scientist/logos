"""The researcher accepts the final claim of each main hypothesis, after the unseal and the
interpretation, with a sentence of their own words. Code stores the sentence and who gave it; an
agent alone, a refusal and a missing sentence never make an acceptance, and each claim not
accepted is a stated gap."""

from __future__ import annotations

import pytest
from logos_contract.handoff_decisions import CLAIM
from logos_engine.testing.gate import answered as held_answer

from logos_execution import assembly, handoff
from logos_execution.tools.acceptance import KEY
from logos_execution.workspace import listing, put, sealed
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


def accept(ctx, ws, hid="H1"):
    return world.call(ctx, ws, "accept_claim", hypothesis_id=hid)


def test_a_claim_is_accepted_with_the_sentence_the_researcher_typed(opened):
    ctx, ws = opened
    ctx.said = SENTENCE
    assert len(assembly.open_claims(ws)) == 2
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
    # the claim the researcher did not accept is the one left open
    assert [g for g in assembly.open_claims(ws)] == [
        "the final claim of H2 is not accepted by the researcher; it stays open"
    ]


@pytest.mark.parametrize(
    ("who", "option", "said", "reason"),
    [
        # an answer the agent or a default gave, with words, is no researcher's answer
        ("agent", "approve", SENTENCE, "only the researcher"),
        # the researcher declined, with words of their own
        ("researcher", "reject", SENTENCE, "did not approve"),
        # the researcher approved without writing their sentence
        ("researcher", "approve", "", "one sentence of their own words"),
    ],
)
def test_no_acceptance_is_made_without_the_researchers_approval_and_sentence(
    opened, who, option, said, reason
):
    ctx, ws = opened
    ctx.reply, ctx.said = (who, option), said
    assert reason in accept(ctx, ws)["error"]
    assert listing(ws, KEY) == []
    assert handoff.build_bundle(ws).claim_acceptances == []
    # the claims stay open as stated gaps, and the claim words code read are unchanged
    assert len(assembly.open_claims(ws)) == 2
    assert {r.subject for r in handoff.build_bundle(ws).decisions if r.kind == CLAIM} <= {
        "H1",
        "H2",
    }


def test_a_rejected_claim_is_published_apart_from_the_acceptances(opened):
    ctx, ws = opened
    ctx.reply, ctx.said = ("agent", "reject"), SENTENCE
    accept(ctx, ws)
    assert handoff.build_bundle(ws).claim_rejections == []  # control: no researcher said it
    ctx.reply = ("researcher", "reject")
    accept(ctx, ws, "H2")
    bundle = handoff.build_bundle(ws)
    (kept,) = bundle.claim_rejections
    assert (kept.hypothesis_id, kept.teach_back, kept.by, kept.accepted) == (
        "H2",
        SENTENCE,
        "user",
        False,
    )
    assert bundle.claim_acceptances == []
    assert len(assembly.open_claims(ws)) == 2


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


@pytest.mark.parametrize(
    ("tool", "args", "who", "option", "approved"),
    [
        # an answer the agent or a default gave, or a no of the researcher, changes nothing
        ("request_unseal", {}, "agent", "approve", False),
        ("request_unseal", {}, "researcher", "not_now", False),
        (
            "redesign",
            {"hypothesis_id": "H1", "reason": "H1 without covariates", "covariates": []},
            "agent",
            "approve",
            False,
        ),
        (
            "redesign",
            {"hypothesis_id": "H1", "reason": "H1 without covariates", "covariates": []},
            "researcher",
            "reject",
            False,
        ),
        (
            "deviate",
            {"what": "H1 uses a rank test", "why": "skew in H1"},
            "agent",
            "approve",
            False,
        ),
        (
            "deviate",
            {"what": "H1 uses a rank test", "why": "skew in H1"},
            "researcher",
            "reject",
            False,
        ),
        # the controls: the researcher's approval lets the same call through
        ("request_unseal", {}, "researcher", "approve", True),
        (
            "redesign",
            {"hypothesis_id": "H1", "reason": "H1 without covariates", "covariates": []},
            "researcher",
            "approve",
            True,
        ),
        (
            "deviate",
            {"what": "H1 uses a rank test", "why": "skew in H1"},
            "researcher",
            "approve",
            True,
        ),
    ],
)
def test_a_change_to_the_lock_or_the_unseal_needs_the_researchers_approval(
    w, tool, args, who, option, approved
):
    ctx, ws = world.prepared(w)
    if tool != "request_unseal":
        world.call(ctx, ws, "request_unseal")
    ctx.reply = (who, option)
    done = world.call(ctx, ws, tool, **args)
    assert bool(done.get("ok")) is approved, done
    if tool == "request_unseal":
        assert sealed(ws) is not approved
    elif tool == "redesign":
        assert len(listing(ws, "redesigns")) == int(approved)
    else:
        (entry,) = listing(ws, "deviations")
        assert entry["approval"] == ("approved by the researcher" if approved else "not approved")
    if not approved:
        assert "not approved" in done["error"] or "researcher" in done["error"]


def test_the_question_prints_each_number_mark_of_the_explanation_and_refuses_one_that_names_none(
    opened,
):
    from logos_execution.tools import acceptance, finding
    from logos_execution.tools.acceptance import AcceptArgs

    _, ws = opened
    said = "It rests on {{ref:H1.estimate}} within {{ref:H1.interval}}."
    asked = acceptance._question(ws, AcceptArgs(hypothesis_id="H1", explanation=said))
    assert "{{ref:" not in asked
    filled, unresolved = finding.fill_marks(ws, said)
    assert unresolved == [] and filled in asked and filled != said
    # control: a mark that names no number of a result is refused before the question is asked
    bad = AcceptArgs(hypothesis_id="H1", explanation="It rests on {{ref:H9.estimate}}.")
    assert "H9.estimate" in (acceptance._precheck(ws, bad) or "")
