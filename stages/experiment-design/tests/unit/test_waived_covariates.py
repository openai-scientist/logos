"""The researcher can override an adjustment set: a typed refusal lets set_program leave out a
named covariate, the waiver is a limitation of the plan, and code refuses it without the words."""

import pytest
from logos_engine.harness.journal import HarnessState, Journal

from logos_experiment_design import items
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.tools.lock import LOCK_PLAN, plan_words
from tests.support import world
from tests.support.world import call, refused_with

WORDS = "Drop the last variable from the adjustment set of the primary hypothesis"
LAST = world.COVARIATES[-1]
KEPT = world.COVARIATES[:-1]


@pytest.fixture
def asked(tmp_path):
    """A world whose journal records what the researcher typed; H1 has estimands and a diagram."""
    journal = Journal(None, HarnessState(), persist=False)  # type: ignore[arg-type]
    ctx, ws = world.world(tmp_path, journal=journal)
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    call(ctx, ws, "set_dag", **world.DAG)
    return ctx, ws, journal


def _waive(ctx, ws, reason=f'The researcher wrote: "{WORDS}"', name=LAST, **change):
    program = {
        **world.PROGRAMS[0],
        "covariates": KEPT,
        "waived_covariates": [{"name": name, "reason": reason}],
        **change,
    }
    return call(ctx, ws, "set_program", **program)


def test_a_waiver_without_a_typed_refusal_is_refused(asked):
    ctx, ws, _ = asked
    result = _waive(ctx, ws)
    assert "typed none" in result["error"] and ws.get("programs") is None


def test_a_refusal_of_any_action_lets_the_researcher_waive(asked):
    ctx, ws, journal = asked
    refused_with(journal, LOCK_PLAN, WORDS)
    assert _waive(ctx, ws)["ok"]
    assert ws.get("waivers") == {"H1": {LAST: f'The researcher wrote: "{WORDS}"'}}
    assert items.check_adjustment(ws).ok


def test_without_the_waiver_a_dropped_covariate_stays_red(asked):
    ctx, ws, journal = asked
    refused_with(journal, LOCK_PLAN, WORDS)
    call(ctx, ws, "set_program", **{**world.PROGRAMS[0], "covariates": KEPT})
    assert "must equal the adjustment set" in items.check_adjustment(ws).reason


def test_the_reason_must_quote_the_researcher(asked):
    ctx, ws, journal = asked
    refused_with(journal, LOCK_PLAN, WORDS)
    result = _waive(ctx, ws, reason="it seemed unnecessary")
    assert "must quote the researcher's words" in result["error"] and WORDS in result["error"]
    assert ws.get("programs") is None


def test_a_name_outside_the_adjustment_set_cannot_be_waived(asked):
    ctx, ws, journal = asked
    refused_with(journal, LOCK_PLAN, WORDS)
    result = _waive(ctx, ws, name="Pay", covariates=world.COVARIATES)
    assert "Pay is not a covariate the claim adjusts for" in result["error"]


def test_the_waiver_is_a_limitation_in_the_plan_the_sap_and_the_lock_question(asked):
    ctx, ws, journal = asked
    refused_with(journal, LOCK_PLAN, WORDS)
    assert _waive(ctx, ws)["ok"]
    item = assemble(ws).hypotheses[0]
    assert item["waived_covariates"] == {LAST: f'The researcher wrote: "{WORDS}"'}
    assert item["program"]["covariates"] == KEPT
    sap = render_sap(assemble(ws))
    assert f"Limitation: the researcher asked to leave {LAST} out of the adjustment" in sap
    assert f"Left out at your request: {LAST}" in plan_words(ws)


def test_a_waiver_turns_red_when_the_words_are_gone(asked):
    ctx, ws, journal = asked
    refused_with(journal, LOCK_PLAN, WORDS)
    assert _waive(ctx, ws)["ok"]
    journal.state.entries.clear()
    assert "typed none" in items.check_adjustment(ws).reason


def test_a_new_program_without_the_waiver_clears_it(asked):
    ctx, ws, journal = asked
    refused_with(journal, LOCK_PLAN, WORDS)
    assert _waive(ctx, ws)["ok"]
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    assert ws.get("waivers") == {}
    assert items.check_adjustment(ws).ok


def test_the_lock_question_lists_each_open_problem_with_its_consequence_and_one_advice(asked):
    from logos_experiment_design.tools.lock import LOCK_NOTE, lock_question_words, open_problems

    ctx, ws, journal = asked
    full = {**world.PROGRAMS[0], "covariates": world.COVARIATES}
    assert call(ctx, ws, "set_program", **full)["ok"]
    left_out = f"{LAST} is left out of the adjustment"
    # positive control: without a waiver the matcher finds nothing
    assert not any(left_out in p for p in open_problems(ws))
    refused_with(journal, LOCK_PLAN, WORDS)
    assert _waive(ctx, ws)["ok"]
    text = lock_question_words(ws)
    waived = [p for p in open_problems(ws) if left_out in p]
    assert len(waived) == 1 and "can still bias the result" in waived[0]
    assert f"- {waived[0]}" in text and "Suggested: lock only if you accept each problem" in text
    assert text.count("Suggested:") == 1 and LOCK_NOTE in text
