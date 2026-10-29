import json

from logos_contract.actions import PermissionPolicy, Presence, Preset
from logos_contract.base import Severity

from logos_engine.agent import Reply, Usage
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    HarnessFinding,
    Verification,
    Workspace,
    agent_fix,
    bound_tools,
    bound_workspace,
    flatten,
    no_fix,
    object_guard,
    review_loop,
)
from logos_engine.harness.guard import VALUE_CHARS, verify_in

from .toy_engine import GOOD_REPLIES, TOY, ToyCtx, set_greeting_tool

OBJECT = {
    "hypotheses": [
        {"statement": "Remote work raises pay", "tags": ["pay", "work"]},
        {"statement": "Age is linked to pay", "tags": []},
    ],
    "n": 12,
    "ok": True,
    "note": None,
}
GOOD_QUOTE = "remote work raises pay"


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


def test_flatten_gives_dotted_paths_with_indices_in_order():
    assert flatten(OBJECT) == {
        "hypotheses.0.statement": "Remote work raises pay",
        "hypotheses.0.tags.0": "pay",
        "hypotheses.0.tags.1": "work",
        "hypotheses.1.statement": "Age is linked to pay",
        "hypotheses.1.tags": "[]",
        "n": "12",
        "ok": "true",
        "note": "null",
    }


def test_verify_confirms_a_quote_at_the_path_or_under_it():
    lines = flatten(OBJECT)
    assert verify_in(lines, "hypotheses.0.statement", GOOD_QUOTE) is Verification.confirmed
    assert verify_in(lines, "hypotheses.0", "“Remote work” RAISES pay.") is Verification.confirmed


def test_verify_is_plausible_when_only_the_path_exists():
    lines = flatten(OBJECT)
    assert verify_in(lines, "hypotheses.1.statement", GOOD_QUOTE) is Verification.plausible


def test_verify_rejects_a_path_that_is_not_shown():
    lines = flatten(OBJECT)
    assert verify_in(lines, "hypotheses.7.statement", GOOD_QUOTE) is Verification.rejected
    assert verify_in(lines, "hypo", GOOD_QUOTE) is Verification.rejected


async def test_a_confirmed_finding_is_anchored_at_the_object():
    toy = _ctx(_answer(_found()))
    ws = _ws(toy)
    with bound_workspace(ws):
        out = await review_loop(toy, "set", ws, [_guard()], no_fix, max_rounds=1)
    [finding] = out.findings
    assert finding.anchor == "set.hypotheses.0.statement"
    assert finding.verification is Verification.confirmed
    assert [f.anchor for f in out.known_risks] == ["set.hypotheses.0.statement"]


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


async def test_nothing_to_render_means_no_call_and_no_findings():
    toy = _ctx(_answer(_found()))
    ws = _ws(toy)
    with bound_workspace(ws):
        out = await review_loop(toy, "set", ws, [_guard(lambda ws: None)], no_fix)
    assert out.findings == [] and toy.llm.calls == 0 and ws.get("reviewers_failed") is None


async def test_the_task_shows_paths_and_says_what_was_cut():
    toy = _ctx(_answer())
    ws = _ws(toy)
    long = {"a": "x" * (VALUE_CHARS + 50), "b": "second", "c": "third"}
    with bound_workspace(ws):
        await _guard(lambda ws: long, max_chars=VALUE_CHARS + 12).review(toy, None)
    task = toy.llm.sent[0][0][-1]["content"]
    assert "[a] " + "x" * VALUE_CHARS + " [cut]" in task
    assert "[b]" not in task and "2 more lines were cut" in task


async def test_a_fix_reports_the_top_level_fields_that_changed():
    toy = ToyCtx(GOOD_REPLIES)
    ws = _ws(toy)
    ws.put("greeting", {"text": "Hi"}, Actor.code)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(toy, ws, policy, "toy", [], lambda: None)
    render = lambda w: {"greeting": w.get("greeting"), "other": 1}  # noqa: E731
    fix = agent_fix("fix it", render, turns=4)
    finding = HarnessFinding(
        category="overclaim",
        severity=Severity.blocking,
        anchor="set.hypotheses.0.statement",
        evidence="Remote work raises pay",
        failure_scenario="causal wording",
        fix="say associated with",
    )
    with bound_workspace(ws), bound_tools(TOY, pipeline):
        changed = await fix(toy, ws, [finding])
    assert changed == {"greeting"} and set_greeting_tool.name in str(toy.llm.sent[0][1])
    task = toy.llm.sent[0][0][-1]["content"]
    assert "set.hypotheses.0.statement" in task and "causal wording" in task


async def test_no_fix_changes_nothing():
    toy = _ctx()
    assert await no_fix(toy, _ws(toy), []) == set()
