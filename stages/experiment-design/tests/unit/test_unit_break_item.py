"""A column the snapshot records with a unit break stays in a program only when the program's
population filters on the context column of the break, or the program leaves the column out. The
unit_breaks item is red otherwise and names the column; a break that the repair could not remove is
kept and stated as a limitation of the plan, and does not hold the lock."""

import json
from pathlib import Path

import pytest

from logos_experiment_design import items, programs
from logos_experiment_design.engine import SYSTEM_PROMPT
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.tools.lock import plan_words
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import call

FILTER = [{"variable": "Country", "levels": [], "min": None, "max": 18.0}]
CLINIC = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "clinic_unit_break.json").read_text(encoding="utf-8")
)


@pytest.fixture
def broken(tmp_path):
    """WorkExp has a unit break by Country; H1 reads it as a covariate."""
    ctx, ws = world.world(tmp_path, unit_break=True)
    call(ctx, ws, "show_levels", variables=["RemoteWork", "AISelect", "Country", "OrgSize"])
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    return ctx, ws


def _set(ctx, ws, **change):
    return call(ctx, ws, "set_program", **{**world.PROGRAMS[0], **change})


def test_the_prelude_reads_the_column_the_context_column_and_the_cut(broken):
    _, ws = broken
    assert ws.get("unit_breaks") == [{"column": "WorkExp", "by": "Country", "cut": 19.0}]


def test_a_program_with_the_break_column_as_covariate_is_red_and_names_it(broken):
    ctx, ws = broken
    assert _set(ctx, ws)["ok"]
    result = items.check_unit_breaks(ws)
    assert not result.ok
    assert "H1: WorkExp changes sharply where Country reaches 19" in result.reason
    assert "population filter on Country" in result.reason


def test_the_same_program_with_a_filter_on_the_context_column_is_green(broken):
    ctx, ws = broken
    assert _set(ctx, ws, population=FILTER)["ok"]
    assert items.check_unit_breaks(ws).ok
    assert assemble(ws).hypotheses[0]["break_limitations"][0]["how"] == "handled"


def test_each_side_of_the_cut_counts_as_handled(broken):
    _, ws = broken
    for bound in ({"max": 18.0}, {"min": 19.0}, {"min": 25.0, "max": 40.0}):
        population = [{"variable": "Country", **bound}]
        program = {**world.PROGRAMS[0], "population": population}
        found = programs.break_limitations(ws, "H1", program)
        assert [b["how"] for b in found] == ["handled"], bound


def test_a_filter_that_spans_the_cut_does_not_handle_it(broken):
    ctx, ws = broken
    for bound in ({"min": 10.0, "max": 30.0}, {"max": 19.0}, {"min": 5.0}, {"max": 40.0}):
        population = [{"variable": "Country", "levels": [], **bound}]
        assert _set(ctx, ws, population=population)["ok"], bound
        result = items.check_unit_breaks(ws)
        assert not result.ok, bound
        assert "H1: WorkExp changes sharply where Country reaches 19" in result.reason


def test_a_filter_by_levels_is_not_judged_and_does_not_handle_it(broken):
    ctx, ws = broken
    levels = [{"variable": "Country", "levels": ["US", "DE"]}]
    assert _set(ctx, ws, population=levels)["ok"]
    assert not items.check_unit_breaks(ws).ok


def test_a_filter_on_another_column_does_not_handle_it(broken):
    ctx, ws = broken
    assert _set(ctx, ws, population=[{"variable": "OrgSize", "levels": ["Small", "Large"]}])["ok"]
    assert not items.check_unit_breaks(ws).ok


def test_a_program_that_drops_the_column_is_green(broken):
    ctx, ws = broken
    covariates = [c for c in world.COVARIATES if c != "WorkExp"]
    assert _set(ctx, ws, covariates=covariates)["ok"]
    assert items.check_unit_breaks(ws).ok
    assert "break_limitations" not in assemble(ws).hypotheses[0]


def test_the_item_reads_the_exposure_and_the_outcome_too(broken):
    _, ws = broken
    found = programs.break_limitations(ws, "H1", {"outcome": ["WorkExp"], "exposure": ["Age"]})
    assert [b["how"] for b in found] == ["open"]
    found = programs.break_limitations(ws, "H1", {"outcome": ["JobSat"], "exposure": ["WorkExp"]})
    assert [b["how"] for b in found] == ["open"]


def test_a_break_that_stays_is_kept_and_reaches_the_limitations(broken):
    ctx, ws = broken
    assert _set(ctx, ws)["ok"]
    assert items.keep_unit_breaks(ws) is True
    assert items.check_unit_breaks(ws).ok
    assert items.keep_unit_breaks(ws) is False
    assert assemble(ws).hypotheses[0]["break_limitations"][0]["how"] == "kept"
    assert "values on the two sides may be in different units" in render_sap(assemble(ws))
    assert "WorkExp changes sharply where Country reaches 19" in plan_words(ws)


def test_a_plan_without_a_break_is_unchanged(tmp_path):
    ctx, ws = world.world(tmp_path)
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    assert ws.get("unit_breaks") == []
    result = items.check_unit_breaks(ws)
    assert result.ok and result.not_applicable
    assert "break_limitations" not in assemble(ws).hypotheses[0]
    assert items.keep_unit_breaks(ws) is False


def test_the_saved_clinic_programs_are_red(tmp_path):
    """The run that showed the break kept baseline_weight_kg as a covariate with no filter."""
    _, ws = world.world(tmp_path)
    anomaly = CLINIC["anomaly"]
    put(
        ws,
        "unit_breaks",
        [{"column": anomaly["columns"][0], "by": anomaly["columns"][1], "cut": anomaly["cut"]}],
    )
    put(ws, "programs", {"H1": CLINIC["programs"]["H3"]})
    result = items.check_unit_breaks(ws)
    assert not result.ok
    assert "baseline_weight_kg changes sharply where enrol_month reaches 19" in result.reason
    # the clinic program that does not read the column stays green
    put(ws, "programs", {"H1": CLINIC["programs"]["H1"]})
    assert items.check_unit_breaks(ws).ok


def test_the_prompt_states_the_rule_and_the_item_waits_on_programs():
    assert "unit_breaks item is red until then" in " ".join(SYSTEM_PROMPT.split())
    (item,) = [i for i in items.CONTRACT if i.key == "unit_breaks"]
    assert item.requires == ("programs",) and item.last_resort is items.keep_unit_breaks
