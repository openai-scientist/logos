"""confirm_timing: only the researcher's reply, or a time axis of file or codebook on every column
of the planned set, confirms the timing; a typed reply takes the columns it names out of the set."""

import re

import pytest
from logos_contract.actions import CATALOGUE
from logos_engine.harness import Actor, bound_workspace

from logos_experiment_design import adjustment, items
from logos_experiment_design.guards import GUARDS
from logos_experiment_design.plan import assemble
from logos_experiment_design.timing import timing_of
from logos_experiment_design.tools.lock import lock_refusal, open_problems
from logos_experiment_design.tools.timing import (
    TimingArgs,
    match_columns,
    timing_pending,
)
from logos_experiment_design.workspace import mapping, put, variables_of
from tests.support import world
from tests.support.world import call

LOCK = CATALOGUE["experiment_design.lock_plan"]


@pytest.fixture
def at_timing(tmp_path):
    """A workspace with every part of the plan written up to confirm_timing."""
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="timing")
    return ctx, ws


def asked(ctx, ws, by, option, text=""):
    ctx.reply = (by, option, text)
    return call(ctx, ws, "confirm_timing")


def entry_of(ws, hid="H1"):
    return assemble(ws).robustness[hid]


def test_the_agent_passes_no_text():
    assert TimingArgs.model_json_schema().get("properties", {}) == {}


def test_the_lock_is_refused_until_the_tool_was_called(at_timing):
    ctx, ws = at_timing
    assert items.unmet(ws) == []
    assert "confirm_timing" in lock_refusal(ws)
    with bound_workspace(ws):
        reasons = [r for guard in GUARDS if (r := guard(LOCK, {}))]
    assert reasons and "confirm_timing" in reasons[0]
    assert "confirm_timing" in items.check_lock(ws).reason
    assert timing_pending(ws)
    assert asked(ctx, ws, "researcher", "approve")["ok"]
    assert timing_pending(ws) is None
    assert "confirm_timing" not in (lock_refusal(ws) or "")


@pytest.mark.parametrize(
    ("by", "option", "text"),
    [("agent", "approve", ""), ("agent", "other", "Age came first"), ("researcher", "reject", "")],
)
def test_a_model_answer_a_skip_and_auto_mode_confirm_nothing(at_timing, by, option, text):
    ctx, ws = at_timing
    assert asked(ctx, ws, by, option, text)["status"] == "not_confirmed"
    entry = entry_of(ws)
    assert entry["timing_confirmed"] is False and entry["timing_source"] == "not_confirmed"


def test_the_skip_is_the_recommended_option(at_timing):
    ctx, ws = at_timing
    seen = {}
    real = ctx.ask

    def ask(question, options, recommended, why, **kwargs):
        seen["recommended"], seen["counted"] = recommended, kwargs.get("counted")
        return real(question, options, recommended, why, **kwargs)

    ctx.ask = ask
    asked(ctx, ws, "researcher", "approve")
    assert seen == {"recommended": "reject", "counted": False}


def test_a_researcher_answer_confirms_every_adjusting_hypothesis(at_timing):
    ctx, ws = at_timing
    assert asked(ctx, ws, "researcher", "approve")["status"] == "researcher"
    for hid in ("H1", "H2"):
        entry = entry_of(ws, hid)
        assert entry["timing_confirmed"] is True and entry["timing_source"] == "researcher"
    assert asked(ctx, ws, "researcher", "approve")["error"]  # asked once


def test_a_typed_reply_takes_the_named_columns_out_of_the_planned_set(at_timing):
    ctx, ws = at_timing
    reply = "Age may have changed, OrgSize and a column that is not there"
    result = asked(ctx, ws, "researcher", "other", reply)
    assert result["status"] == "researcher"
    for hid in ("H1", "H2"):
        covariates = mapping(ws, "programs")[hid]["covariates"]
        assert "Age" not in covariates and "OrgSize" not in covariates
        assert "WorkExp" in covariates
    assert "Age" not in mapping(ws, "dags")["H1"]["adjustment_set"]
    stored = ws.get("timing")
    assert stored["matched"] == ["Age", "OrgSize"]
    assert stored["unmatched"] == ["a column that is not there"]
    assert stored["removed"]["H1"] == ["Age", "OrgSize"]
    assert entry_of(ws)["timing_confirmed"] is True
    # the wide comparison still holds them
    others = adjustment.wide_set(ws, mapping(ws, "programs")["H1"])
    assert "Age" in others and "OrgSize" in others


def test_a_typed_reply_that_names_no_column_confirms_nothing(at_timing):
    ctx, ws = at_timing
    before = mapping(ws, "programs")["H1"]["covariates"]
    assert asked(ctx, ws, "researcher", "other", "everything is fine")["status"] == "not_confirmed"
    assert mapping(ws, "programs")["H1"]["covariates"] == before
    assert ws.get("timing")["unmatched"] == ["everything is fine"]


def test_the_question_names_sets_and_holds_no_estimate(at_timing):
    ctx, ws = at_timing
    asked(ctx, ws, "researcher", "approve")
    question = ctx.asked[-1]
    assert "Could the exposure have changed any of these columns?" in question
    assert "RemoteWork" in question and "WorkExp" in question
    assert "The wide comparison also adjusts for" in question
    lowered = question.lower()
    assert "p value" not in lowered and "estimate" not in lowered and "p =" not in lowered
    assert not re.search(r"\d\.\d", question)


def test_a_time_axis_from_the_file_or_a_codebook_confirms_a_non_empty_planned_set(at_timing):
    _, ws = at_timing
    assert timing_of(ws, "H1") == (False, "not_confirmed")
    rows = [
        {**row, "source_marks": {**row["source_marks"], "time_axis": "codebook"}}
        for row in ws.get("variables")
    ]
    put(ws, "variables", rows, Actor.code)
    assert timing_of(ws, "H1") == (True, "file_or_codebook")
    # a model mark confirms nothing, and one such column is enough to leave the set unconfirmed
    rows[2]["source_marks"]["time_axis"] = "model"
    put(ws, "variables", rows, Actor.code)
    planned = mapping(ws, "programs")["H1"]["covariates"]
    assert any(variables_of(ws)[c]["source_marks"]["time_axis"] == "model" for c in planned) == (
        timing_of(ws, "H1")[0] is False
    )


def test_an_empty_planned_set_needs_the_researcher(at_timing):
    _, ws = at_timing
    program = {**mapping(ws, "programs")["H1"], "covariates": []}
    put(ws, "programs", {**mapping(ws, "programs"), "H1": program})
    rows = [
        {**row, "source_marks": {**row["source_marks"], "time_axis": "file"}}
        for row in ws.get("variables")
    ]
    put(ws, "variables", rows, Actor.code)
    assert timing_of(ws, "H1") == (False, "not_confirmed")


def test_the_lock_question_lists_an_unconfirmed_timing_as_a_problem(at_timing):
    ctx, ws = at_timing
    asked(ctx, ws, "researcher", "reject")
    assert any("timing of the columns is not confirmed" in p for p in open_problems(ws))
    assert call(ctx, ws, "record_prior_knowledge")["ok"]
    assert call(ctx, ws, "lock_plan")["ok"]


def test_match_columns_reads_names_case_insensitively_and_keeps_the_rest():
    known = ["Age", "OrgSize", "Age group"]
    assert match_columns("age; ORGSIZE", known) == (["Age", "OrgSize"], [])
    assert match_columns("Age group and nothing", known) == (["Age group"], ["nothing"])
    assert match_columns("", known) == ([], [])
