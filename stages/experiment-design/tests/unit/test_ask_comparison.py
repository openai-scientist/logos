"""ask_comparison: code asks, for each hypothesis with a categorical exposure, whom the researcher
wants to compare with whom, and translates the reply into the contrast of the estimand."""

import re

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset
from logos_engine.harness import Actor

from logos_experiment_design import answer_findings
from logos_experiment_design.tools import comparison
from logos_experiment_design.tools.comparison import (
    UNKNOWN,
    asked_hypotheses,
    comparison_options,
    comparison_pending,
)
from logos_experiment_design.tools.estimands import DefineArgs, describe_estimands
from logos_experiment_design.tools.lock import lock_refusal
from logos_experiment_design.workspace import digest, mapping, put
from tests.support import world
from tests.support.world import call

METHOD_WORDS = re.compile(r"estimand|\bATE\b|\bATT\b|contrast|marginal|conditional", re.I)
PROPOSED = world.ESTIMANDS["estimands"][0]


@pytest.fixture
def at_levels(tmp_path):
    """A workspace whose exposure levels were released, with nothing defined yet."""
    ctx, ws = world.world(tmp_path)
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    return ctx, ws


def levels_of(ws, variable):
    return comparison._levels(ws, variable)


def reply(ctx, *answers):
    """The researcher answers the questions in order: ``(option id, typed words)`` each; the id
    ``auto`` is an answer the agent gave itself."""
    queue = list(answers)

    def ask(question, options, recommended, why, **kwargs):
        ctx.asked.append(question)
        option_id, text = queue.pop(0)
        by = "agent" if option_id == "auto" else "researcher"
        return world.Answer(option_id=option_id, label=option_id, text=text, by=by)

    ctx.ask = ask


def every(answer):
    """The same answer to the three questions, one for each hypothesis."""
    return [answer] * 3


def stored_of(ws, hid):
    return mapping(ws, "estimands")[hid]


def test_the_options_are_the_two_orders_of_the_two_largest_groups_and_i_dont_know(at_levels):
    _, ws = at_levels
    first, second = levels_of(ws, "RemoteWork")[:2]
    options = comparison_options(ws, "RemoteWork")
    assert [o.label for o in options[:2]] == [
        f"{first} compared with {second}",
        f"{second} compared with {first}",
    ]
    assert options[-1].id == UNKNOWN and len(options) == 3


def test_each_option_maps_to_the_contrast_and_leaves_the_population(tmp_path):
    for option, flip in (("pair_0", False), ("pair_1", True)):
        folder = tmp_path / option
        folder.mkdir()
        ctx, ws = world.world(folder)
        call(ctx, ws, "show_levels", **world.LEVELS)
        first, second = levels_of(ws, "RemoteWork")[:2]
        reply(ctx, *every((option, "")))
        assert call(ctx, ws, "ask_comparison")["status"] == "researcher"
        assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]
        # pair_0 is the first level compared with the second: [reference, comparison]
        expected = [first, second] if flip else [second, first]
        assert stored_of(ws, "H1")["exposure"]["contrast"] == expected
        assert stored_of(ws, "H1")["population"] == PROPOSED["population"]
        assert answer_findings.findings_of(ws, "H1") == []


def test_words_that_name_two_levels_map_to_reference_and_comparison(at_levels):
    ctx, ws = at_levels
    first, second = levels_of(ws, "RemoteWork")[:2]
    reply(ctx, *every(("other", f"{second.lower()} vs {first}")))
    call(ctx, ws, "ask_comparison")
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]
    assert stored_of(ws, "H1")["exposure"]["contrast"] == [first, second]
    assert answer_findings.findings_of(ws, "H1") == []


def test_an_answer_that_maps_to_nothing_keeps_the_proposal_and_records_a_finding(at_levels):
    ctx, ws = at_levels
    reply(ctx, *every(("other", "the happy ones against the rest")))
    assert call(ctx, ws, "ask_comparison")["status"] == "researcher"
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]
    assert stored_of(ws, "H1")["exposure"]["contrast"] == PROPOSED["exposure"]["contrast"]
    (found,) = answer_findings.findings_of(ws, "H1")
    assert found["kind"] == "comparison" and "the agent's proposal stands" in found["text"]


def test_a_reply_that_conflicts_with_the_estimand_keeps_the_proposal(at_levels):
    ctx, ws = at_levels
    entry = {"variable": "RemoteWork", "contrast": ["Nowhere", "Elsewhere"], "unread": []}
    put(ws, "comparison", {"status": "researcher", "hypotheses": {"H1": entry}}, Actor.user)
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]
    assert stored_of(ws, "H1")["exposure"]["contrast"] == ["In-person", "Remote"]
    (found,) = answer_findings.findings_of(ws, "H1")
    assert "does not fit" in found["text"] and "Nowhere" in found["text"]


def test_i_dont_know_keeps_the_proposal_without_a_finding(at_levels):
    ctx, ws = at_levels
    reply(ctx, *every((UNKNOWN, "")))
    assert call(ctx, ws, "ask_comparison")["status"] == "researcher"
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]
    assert stored_of(ws, "H1")["exposure"]["contrast"] == ["In-person", "Remote"]
    assert answer_findings.findings_of(ws, "H1") == []


def test_an_auto_answer_is_not_confirmed_and_still_settles_the_question(at_levels):
    ctx, ws = at_levels
    reply(ctx, *every(("auto", "")))
    assert call(ctx, ws, "ask_comparison")["status"] == "not_confirmed"
    assert comparison_pending(ws) is None


def test_a_reply_after_the_estimands_is_applied_to_them_and_keeps_their_approval(at_levels):
    ctx, ws = at_levels
    first, second = levels_of(ws, "RemoteWork")[:2]
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]
    put(ws, "estimand_approval", digest(mapping(ws, "estimands")), Actor.code)
    reply(ctx, *every(("pair_1", "")))
    call(ctx, ws, "ask_comparison")
    assert stored_of(ws, "H1")["exposure"]["contrast"] == [first, second]
    assert ws.get("estimand_approval") == digest(mapping(ws, "estimands"))


def test_the_lock_waits_for_the_question_and_it_is_asked_once(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="comparison")
    assert [h["id"] for h in asked_hypotheses(ws)] == ["H1", "H2", "H3"]
    assert comparison_pending(ws)
    reply(ctx, *every((UNKNOWN, "")))
    assert call(ctx, ws, "ask_comparison")["ok"]
    assert comparison_pending(ws) is None
    assert "ask_comparison" not in (lock_refusal(ws) or "")
    assert "error" in call(ctx, ws, "ask_comparison")


def numeric_exposures(ws, unit=""):
    """Every exposure of the set is a numeric scale: no hypothesis gets the question."""
    rows = [
        {**row, "type": "numeric", "measure": "scale", "unit": unit}
        if row["column"] in ("RemoteWork", "AISelect")
        else row
        for row in ws.get("variables")
    ]
    put(ws, "variables", rows, Actor.code)


def test_a_numeric_only_plan_asks_nothing_and_is_not_pending(at_levels):
    ctx, ws = at_levels
    numeric_exposures(ws)
    assert asked_hypotheses(ws) == []
    assert comparison_pending(ws) is None
    assert call(ctx, ws, "ask_comparison")["status"] == "not_confirmed"
    assert ctx.asked == []


def test_a_numeric_exposure_reads_one_more_unit_with_its_unit_in_the_approval_text(at_levels):
    _, ws = at_levels
    numeric_exposures(ws, unit="days")
    exposure = {"variable": "RemoteWork", "contrast": "per unit"}
    body = {"estimands": [{**PROPOSED, "exposure": exposure}]}
    text = describe_estimands(DefineArgs.model_validate(body), ws)
    assert "per one more unit of RemoteWork (days)" in text


def test_no_question_holds_a_method_word(at_levels):
    ctx, ws = at_levels
    reply(ctx, *every((UNKNOWN, "")))
    call(ctx, ws, "ask_comparison")
    assert len(ctx.asked) == 3
    assert not [q for q in ctx.asked if METHOD_WORDS.search(q)]
    labels = [o.label for o in comparison_options(ws, "RemoteWork")]
    assert not [label for label in labels if METHOD_WORDS.search(label)]
    text = describe_estimands(DefineArgs.model_validate(world.ESTIMANDS), ws)
    assert not METHOD_WORDS.search(text)


def test_the_approval_question_shows_the_estimand_with_the_reply_applied(at_levels):
    ctx, ws = at_levels
    first, second = levels_of(ws, "RemoteWork")[:2]
    reply(ctx, *every(("pair_1", "")))
    call(ctx, ws, "ask_comparison")
    text = describe_estimands(DefineArgs.model_validate(world.ESTIMANDS), ws)
    assert f"{second} compared with {first}" in text


def test_an_away_researcher_is_not_asked_and_the_proposal_stands(at_levels):
    ctx, ws = at_levels
    ctx.request.permission_policy = PermissionPolicy(
        presets={"experiment_design": Preset.milestones}, presence=Presence.away
    )
    assert call(ctx, ws, "ask_comparison")["status"] == "not_confirmed"
    assert ctx.asked == [] and len(ctx.assumed) == 1
    assert comparison_pending(ws) is None
    assert call(ctx, ws, "define_estimands", **world.ESTIMANDS)["ok"]
    assert stored_of(ws, "H1")["exposure"]["contrast"] == ["In-person", "Remote"]


def test_the_question_needs_the_levels_of_a_categorical_exposure(fresh):
    ctx, ws = fresh
    assert "show_levels" in call(ctx, ws, "ask_comparison")["error"]
