"""The margin and the timing labels are asked sealed. Where the researcher's margin differs from
the agent's own pick, the plan lists one finding; the answer still decides the value."""

import pytest

from logos_experiment_design.answer_findings import findings_of
from logos_experiment_design.plan import assemble
from logos_experiment_design.timing import ranked_columns
from logos_experiment_design.tools.timing import OPTIONS, _drop, question_words
from logos_experiment_design.workspace import mapping
from tests.support import world
from tests.support.world import call


@pytest.fixture
def at_rules(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="decision_rules")
    return ctx, ws


@pytest.fixture
def at_timing():
    ctx, ws = world.filled("timing")
    world.open_timeline(ws, "Country", "WorkExp", "Age", "EdLevel", "OrgSize")
    return ctx, ws


def typed(ctx, ws, text, rule=None):
    """The researcher types ``text`` as the answer to the sealed margin question of H2, whose
    proposal is 0.1."""
    ctx.reply = ("researcher", "other", text)
    return call(ctx, ws, "set_decision_rule", **(rule or world.RULES[1]))


def test_the_margin_question_is_sealed_and_names_no_value(at_rules):
    ctx, ws = at_rules
    assert call(ctx, ws, "set_decision_rule", **world.RULES[1])["ok"]
    assert len(ctx.sealed) == 1 and ctx.sealed == ctx.asked
    assert "0.1" not in ctx.asked[0] and "what is the smallest" in ctx.asked[0]


def test_a_typed_margin_far_from_the_proposal_gives_one_finding_and_the_answer_decides(at_rules):
    ctx, ws = at_rules
    assert "propose 0.3" in typed(ctx, ws, " 0.3 ")["error"]
    (found,) = findings_of(ws, "H2")
    assert (found["kind"], found["agent"], found["researcher"]) == ("margin", 0.1, 0.3)
    assert assemble(ws).hypotheses[1]["answer_findings"] == [found]
    # the agent proposes the researcher's value: it is kept and asked no more
    asked = len(ctx.asked)
    assert call(ctx, ws, "set_decision_rule", **{**world.RULES[1], "sesoi": 0.3})["ok"]
    assert len(ctx.asked) == asked and ws.get("decision_rules")["H2"]["sesoi"] == 0.3
    assert len(findings_of(ws, "H2")) == 1


def test_a_typed_margin_close_to_the_proposal_gives_none_and_keeps_the_proposal(at_rules):
    ctx, ws = at_rules
    assert typed(ctx, ws, "0.11")["ok"]
    assert findings_of(ws, "H2") == []
    assert ws.get("decision_rules")["H2"]["sesoi"] == 0.1
    assert "answer_findings" not in assemble(ws).hypotheses[1]


@pytest.mark.parametrize("text", ["about 0.3", "0.3 or so", "3e-1", "0,3", "0.3 0.4", "", "nan"])
def test_an_answer_that_is_not_exactly_one_number_is_not_compared(at_rules, text):
    ctx, ws = at_rules
    assert "did not accept 0.1" in typed(ctx, ws, text)["error"]
    assert findings_of(ws, "H2") == [] and "H2" not in mapping(ws, "sesoi_statements")


def test_a_yes_to_the_proposal_gives_none(at_rules):
    ctx, ws = at_rules
    ctx.reply = ("researcher", "approve", "")
    assert call(ctx, ws, "set_decision_rule", **world.RULES[1])["ok"]
    assert findings_of(ws, "H2") == []


def ask_timing(ctx, ws, reply):
    ctx.reply = reply
    return call(ctx, ws, "confirm_timing")


def test_the_timing_questions_are_sealed(at_timing):
    ctx, ws = at_timing
    assert ask_timing(ctx, ws, world.timing_reply(ws))["ok"]
    timing = [q for q in ctx.asked if "Expert view:" in q]
    assert len(timing) == 1 and timing[0] in ctx.sealed


def test_the_timing_question_and_options_do_not_depend_on_what_the_plan_holds(at_timing):
    ctx, ws = at_timing
    ranked = ranked_columns(ws)
    marked = question_words(ws, ranked)
    # the plan holds Country no longer; the question reads the same
    assert "Country" in mapping(ws, "programs")["H1"]["covariates"]
    for hid in ("H1", "H2"):
        _drop(ws, hid, ["Country"])
    question = question_words(ws, ranked)
    assert question == marked
    assert "Code's default" not in question and "dictionary" not in question
    assert [o.label for o in OPTIONS][1] == "I don't know any of them"
    assert not any(r.column in o.label for r in ranked for o in OPTIONS)
