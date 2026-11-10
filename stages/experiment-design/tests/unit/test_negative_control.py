"""The negative control is picked by rules over code facts: each excluded kind of column is
refused, a qualifying column is accepted, and a table with no qualifying column gets a plan that
says there is no negative control."""

import pytest

from logos_experiment_design import covariates
from logos_experiment_design.tools import robustness
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call
from tests.unit.test_tools import estimated


@pytest.fixture
def programmed(fresh):
    ctx, ws = fresh
    estimated(ctx, ws)
    call(ctx, ws, "set_program", **world.PROGRAMS[0])
    return ctx, ws


def _body(variable, **more):
    return {**world.ROBUSTNESS[0], "negative_control_variable": variable, **more}


def _row(ws, name, **change):
    put(
        ws,
        "variables",
        [{**r, **change} if r["column"] == name else r for r in ws.get("variables")],
    )


def _record(ws, **change):
    stored = mapping(ws, covariates.DEFAULTS)
    put(ws, covariates.DEFAULTS, {**stored, "H1": {**stored["H1"], **change}})


def test_a_qualifying_column_is_accepted(programmed):
    ctx, ws = programmed
    assert robustness.qualifying_controls(ws, "H1") == ["AISelect"]
    assert call(ctx, ws, "set_robustness", **_body("AISelect"))["ok"]


def test_a_key_is_refused(programmed):
    ctx, ws = programmed
    _row(ws, "AISelect", role="key")
    assert "is a key" in call(ctx, ws, "set_robustness", **_body("AISelect"))["error"]


def test_an_outcome_of_any_hypothesis_is_refused(programmed):
    ctx, ws = programmed
    for outcome in ("JobSat", "ConvertedCompYearly"):
        error = call(ctx, ws, "set_robustness", **_body(outcome))["error"]
        assert "is an outcome of a hypothesis" in error


def test_a_near_copy_of_an_outcome_is_refused(programmed):
    ctx, ws = programmed
    world.add_finding(ws, world.near_copy("JobSat", "AISelect"))
    error = call(ctx, ws, "set_robustness", **_body("AISelect"))["error"]
    assert "near copy of an outcome" in error


def test_the_exposure_is_refused(programmed):
    ctx, ws = programmed
    assert "is the exposure" in call(ctx, ws, "set_robustness", **_body("RemoteWork"))["error"]


def test_a_column_of_the_adjustment_set_is_refused(programmed):
    ctx, ws = programmed
    put(ws, "dags", {"H1": {"adjustment_set": ["AISelect"]}})
    error = call(ctx, ws, "set_robustness", **_body("AISelect"))["error"]
    assert "is in the adjustment set" in error


def test_a_known_cause_of_the_exposure_is_refused(programmed):
    ctx, ws = programmed
    # the column is dated before the exposure and the screen relates it to the exposure; the
    # adjustment set is emptied so that only this rule can refuse it
    put(ws, "programs", {"H1": {**mapping(ws, "programs")["H1"], "covariates": []}})
    _record(ws, chosen=[])
    assert covariates.record_of(ws, "H1")["tested"]["Age"] < 0.05
    error = call(ctx, ws, "set_robustness", **_body("Age"))["error"]
    assert "known cause of the exposure" in error


def test_a_column_the_exposure_screen_did_not_test_is_refused(programmed):
    ctx, ws = programmed
    record = covariates.record_of(ws, "H1")
    assert "AISelect" in {**record["tested"], **record["not_before_tested"]}  # positive control
    late = {k: v for k, v in record["not_before_tested"].items() if k != "AISelect"}
    _record(
        ws,
        tested={k: v for k, v in record["tested"].items() if k != "AISelect"},
        not_before_tested=late,
        left_out=[{"column": "AISelect", "why": "filled in fewer than half of the rows"}],
    )
    error = call(ctx, ws, "set_robustness", **_body("AISelect"))["error"]
    assert "cannot be checked against the exposure" in error and "fewer than half" in error


def test_a_table_with_no_qualifying_column_gets_a_plan_with_no_negative_control(programmed):
    ctx, ws = programmed
    _record(ws, tested={}, not_before_tested={}, failed="the screen could not run")
    body = {k: v for k, v in _body(None).items() if k != "negative_control_reason"}
    assert robustness.qualifying_controls(ws, "H1") == []
    assert call(ctx, ws, "set_robustness", **body)["ok"]
    control = mapping(ws, "robustness")["H1"]["negative_control"]
    assert control == {"none_reason": robustness.NO_QUALIFYING_CONTROL}


def test_no_variable_and_no_reason_is_refused_while_a_column_qualifies(programmed):
    ctx, ws = programmed
    body = {k: v for k, v in _body(None).items() if k != "negative_control_reason"}
    assert "give a none_reason" in call(ctx, ws, "set_robustness", **body)["error"]
