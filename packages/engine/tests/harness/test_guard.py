import json

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset
from logos_contract.handoff_decisions import ADJUSTMENT_SET, COVARIATE_ROLE

from logos_engine.agent import Reply, Usage
from logos_engine.decisions import record
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    Verification,
    Workspace,
    agent_fix,
    bound_tools,
    bound_workspace,
    no_fix,
    object_guard,
    review_loop,
)

from .toy_engine import (
    PINNED_REPLIES,
    TOY_WITH_PINNED,
    ToyCtx,
)

OBJECT = {
    "hypotheses": [
        {"statement": "Remote work raises pay", "tags": ["pay", "work"]},
        {"statement": "Age is linked to pay", "tags": []},
    ],
    "n": 12,
    "ok": True,
    "note": None,
}


def _answer(*findings: dict) -> Reply:
    return Reply(content=json.dumps({"findings": list(findings)}), usage=Usage(10, 5))


def _found(**changes) -> dict:
    values = {
        "category": "overclaim",
        "severity": "blocking",
        "anchor": "[hypotheses.0.statement]",
        "evidence": "Remote work raises pay",
        "failure_scenario": "causal wording",
        "fix": "say associated with",
    }
    return {**values, **changes}


def _guard(render=lambda ws: OBJECT, max_chars=10_000):
    return object_guard(
        "the Skeptic",
        {"overclaim"},
        "Look for claims stronger than their evidence.",
        render,
        object_name="set",
        max_chars=max_chars,
    )


def _ctx(*replies: Reply) -> ToyCtx:
    return ToyCtx(list(replies))


def _ws(ctx) -> Workspace:
    return Workspace(ctx)


async def test_a_confirmed_finding_is_anchored_at_the_object():
    toy = _ctx(_answer(_found()))
    ws = _ws(toy)
    with bound_workspace(ws):
        out = await review_loop(toy, "set", ws, [_guard()], no_fix, max_rounds=1)
    [finding] = out.findings
    assert finding.anchor == "set.hypotheses.0.statement"
    assert finding.verification is Verification.confirmed
    assert [f.anchor for f in out.known_risks] == ["set.hypotheses.0.statement"]


_ROLE = record(
    [],
    kind=COVARIATE_ROLE,
    subject="hours->score:need",
    value="not_a_cause",
    by="agent",
    stage="design",
    reason="need is judged after the hours",
)[0]
# the plan holds a hypothesis H1: its adjustment set is recorded, so H1 names a hypothesis it holds
_HELD = record(
    _ROLE,
    kind=ADJUSTMENT_SET,
    subject="H1",
    value=["need"],
    by="code",
    stage="design",
    reason="the set of the plan",
)[0]


@pytest.mark.parametrize(
    ("named", "verdict"),
    [
        ("covariate_role:hours->score:need#1", Verification.confirmed),  # a record it holds
        ("adjustment_set:H9", Verification.confirmed),  # a premise that is missing
        ("analysis:H1", Verification.confirmed),  # the analysis of a hypothesis the plan holds
        ("estimand:H1", Verification.confirmed),  # the quantity it estimates
        ("analysis:H9", Verification.rejected),  # no hypothesis H9 in the plan
        ("estimand:H9", Verification.rejected),
        ("analysis:", Verification.rejected),  # an anchor with no subject
        ("fitness:table#1", Verification.rejected),  # no such record
        ("H1", Verification.rejected),
        (None, Verification.rejected),
    ],
)
async def test_a_finding_that_names_no_known_record_is_refused(named, verdict):
    toy = _ctx(_answer(_found(record=named)))
    ws = _ws(toy)
    guard = object_guard(
        "the Skeptic",
        {"overclaim"},
        "Look for claims stronger than their evidence.",
        lambda ws: OBJECT,
        object_name="set",
        max_chars=10_000,
        addresses=lambda ws: _HELD,
    )
    with bound_workspace(ws):
        out = await review_loop(toy, "set", ws, [guard], no_fix, max_rounds=1)
    [finding] = out.findings
    assert finding.verification is verdict


async def test_a_finding_outside_the_taxonomy_or_without_evidence_is_dropped():
    toy = _ctx(_answer(_found(category="style"), _found(evidence=" ")))
    ws = _ws(toy)
    with bound_workspace(ws):
        out = await review_loop(toy, "set", ws, [_guard()], no_fix)
    assert out.findings == [] and out.rounds == 1


async def test_a_model_with_no_answer_is_recorded_and_finds_nothing():
    toy = _ctx(Reply(content="not json", usage=Usage(10, 5)))
    ws = _ws(toy)
    with bound_workspace(ws):
        out = await review_loop(toy, "set", ws, [_guard()], no_fix)
    assert out.findings == []
    assert list(ws.get("reviewers_failed")) == ["the Skeptic"]


async def test_the_fix_agent_cannot_run_a_pinned_action_without_the_researcher():
    toy = _ctx(*PINNED_REPLIES)
    ws = _ws(toy)
    ws.put("greeting", {"text": "Hi"}, Actor.code)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.away)
    pipeline = ActionPipeline(toy, ws, policy, "toy", [], lambda: None)
    fix = agent_fix("fix it", lambda w: {"greeting": w.get("greeting")}, turns=4)
    with bound_workspace(ws), bound_tools(TOY_WITH_PINNED, pipeline):
        await fix(toy, ws, [])
    assert ws.get("selection") is None  # the pinned tool was queued, its body did not run
    assert [e.outcome.value for e in pipeline.entries()] == ["done", "queued"]
