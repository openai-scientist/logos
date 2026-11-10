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
from logos_engine.harness import guard as guard_module
from logos_engine.harness.guard import VALUE_CHARS, verify_in
from logos_engine.harness.review import REVIEWERS_FAILED

from .toy_engine import (
    GOOD_REPLIES,
    PINNED_REPLIES,
    TOY,
    TOY_WITH_PINNED,
    ToyCtx,
    set_greeting_tool,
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


def test_verify_never_confirms_part_of_a_leaf_in_fewer_than_three_words():
    lines = flatten(OBJECT)
    assert verify_in(lines, "hypotheses.0.statement", "pay") is Verification.plausible
    assert verify_in(lines, "hypotheses.0.statement", "Remote work") is Verification.plausible


def test_verify_confirms_a_short_quote_that_is_the_whole_leaf():
    lines = {
        "unit": "USD",
        "arm": "random",
        "ok": "true",
        "n": "12",
        "h.0.a": "pay",
        "h.0.b": "x y",
    }
    assert verify_in(lines, "unit", "usd") is Verification.confirmed
    assert verify_in(lines, "arm", "“Random”.") is Verification.confirmed
    assert verify_in(lines, "ok", "true") is Verification.confirmed
    assert verify_in(lines, "n", "12") is Verification.confirmed
    assert verify_in(lines, "h.0", "pay") is Verification.confirmed  # whole text of one leaf
    assert verify_in(lines, "unit", "US") is Verification.plausible  # part of a word
    assert verify_in(lines, "unit", "EUR") is Verification.plausible
    assert verify_in({"s": "pay is high", "t": "pay"}, "s", "pay") is Verification.plausible
    assert verify_in({"a": "pay", "b": "pay"}, "", "pay") is Verification.rejected
    assert verify_in({"h.0.a": "pay", "h.0.b": "pay"}, "h.0", "pay") is Verification.plausible


def test_verify_is_plausible_for_a_long_quote_that_is_not_in_the_leaf():
    lines = flatten(OBJECT)
    assert verify_in(lines, "hypotheses.1.statement", GOOD_QUOTE) is Verification.plausible


def test_verify_rejects_an_unknown_list_index_and_a_prefix_without_a_dot():
    lines = flatten(OBJECT)
    assert verify_in(lines, "hypotheses.7.statement", GOOD_QUOTE) is Verification.rejected
    assert verify_in(lines, "hypotheses.7", GOOD_QUOTE) is Verification.rejected
    assert verify_in(lines, "hypo", GOOD_QUOTE) is Verification.rejected
    longer = {"planned.a": "remote work raises pay"}
    assert verify_in(longer, "plan", GOOD_QUOTE) is Verification.rejected
    assert verify_in(longer, "planned", GOOD_QUOTE) is Verification.confirmed


async def test_a_blocking_finding_on_a_one_word_leaf_is_confirmed_by_the_guard():
    toy = _ctx(_answer(_found(anchor="[n]", evidence="12", category="overclaim")))
    ws = _ws(toy)
    with bound_workspace(ws):
        out = await review_loop(toy, "set", ws, [_guard()], no_fix, max_rounds=1)
    [finding] = out.findings
    assert finding.verification is Verification.confirmed
    assert [f.anchor for f in out.known_risks] == ["set.n"]


async def test_the_guard_prompt_states_the_whole_leaf_rule():
    toy = _ctx(_answer())
    ws = _ws(toy)
    with bound_workspace(ws):
        await _guard().review(toy, None)
    system = toy.llm.sent[0][0][0]["content"]
    assert "or the whole text of the line when that is shorter" in system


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


async def test_nothing_to_render_means_no_call_no_findings_and_a_failed_reviewer():
    toy = _ctx(_answer(_found()))
    ws = _ws(toy)
    with bound_workspace(ws):
        out = await review_loop(toy, "set", ws, [_guard(lambda ws: None)], no_fix)
    assert out.findings == [] and toy.llm.calls == 0
    assert ws.get(REVIEWERS_FAILED) == {"the Skeptic": "nothing to review"}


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


async def test_the_fix_agent_can_read_the_objects_but_cannot_give_an_item_up():
    """The system prompt tells every agent of the stage to read objects: the fix agent has the
    two read-only looks of a repair task, and no cannot_repair (it has no item to hand over)."""
    toy = ToyCtx(GOOD_REPLIES)
    ws = _ws(toy)
    ws.put("greeting", {"text": "Hi"}, Actor.code)
    pipeline = ActionPipeline(
        toy, ws, PermissionPolicy(presets={"toy": Preset.co_work}), "toy", [], lambda: None
    )
    fix = agent_fix("fix it", lambda w: {"greeting": w.get("greeting")}, turns=4)
    with bound_workspace(ws), bound_tools(TOY, pipeline):
        await fix(toy, ws, [])
    offered = set(toy.llm.sent[0][1])
    assert {"read_object", "contract_status", set_greeting_tool.name} <= offered
    assert "cannot_repair" not in offered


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


async def test_the_fix_agent_has_a_token_cap_from_the_item_share(monkeypatch):
    given = []
    real = guard_module.run_agent

    async def spy(*args, **kwargs):
        given.append(kwargs["limits"])
        return await real(*args, **kwargs)

    monkeypatch.setattr(guard_module, "run_agent", spy)
    toy = _ctx(*GOOD_REPLIES)
    ws = _ws(toy)
    ws.put("greeting", {"text": "Hi"}, Actor.code)
    pipeline = ActionPipeline(
        toy, ws, PermissionPolicy(presets={"toy": Preset.co_work}), "toy", [], lambda: None
    )
    fix = agent_fix("fix it", lambda w: {"greeting": w.get("greeting")}, turns=4)
    with bound_workspace(ws), bound_tools(TOY, pipeline):
        await fix(toy, ws, [])
    assert [limit.max_tokens for limit in given] == [200]  # 0.2 of the 1000 tokens left


async def test_no_fix_changes_nothing():
    toy = _ctx()
    assert await no_fix(toy, _ws(toy), []) == set()
