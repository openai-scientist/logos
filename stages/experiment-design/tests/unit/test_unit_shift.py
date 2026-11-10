"""A column the snapshot flags as recorded in another unit in some rows enters a program only when
its population filters the flagged rows away by the context column, or the researcher typed a
refusal that keeps them. The filter or the waiver is a limitation of the plan and the lock
question."""

import pytest
from logos_engine.harness.journal import HarnessState, Journal

from logos_experiment_design import items, programs
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.tools.lock import LOCK_PLAN, plan_words
from tests.support import world
from tests.support.world import call, refused_with

WORDS = "Keep every row of work experience whatever the country recorded"
FILTER = [{"variable": "Country", "levels": ["US", "DE", "BR"]}]


@pytest.fixture
def shifted(tmp_path):
    """WorkExp is flagged as recorded in another unit where Country is IN; H1 reads it."""
    journal = Journal(None, HarnessState(), persist=False)  # type: ignore[arg-type]
    ctx, ws = world.world(tmp_path, journal=journal, unit_shift=True)
    call(ctx, ws, "show_levels", variables=["RemoteWork", "AISelect", "Country", "OrgSize"])
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    call(ctx, ws, "set_dag", **world.DAG)
    return ctx, ws, journal


def _set(ctx, ws, **change):
    return call(ctx, ws, "set_program", **{**world.PROGRAMS[0], **change})


def test_the_prelude_reads_the_context_column_and_levels_of_the_anomaly(shifted):
    _, ws, _ = shifted
    assert ws.get("unit_shifts") == [{"column": "WorkExp", "by": "Country", "levels": ["IN"]}]


def test_a_program_reading_the_column_without_a_filter_is_refused_with_what_to_do(shifted):
    ctx, ws, _ = shifted
    error = _set(ctx, ws)["error"]
    assert "WorkExp looks recorded in another unit where Country is IN" in error
    assert "population filter on Country" in error and "waived_units" in error
    assert ws.get("programs") is None


def test_a_filter_that_leaves_the_flagged_rows_out_passes(shifted):
    ctx, ws, _ = shifted
    assert _set(ctx, ws, population=FILTER)["ok"]


@pytest.mark.parametrize(
    "population",
    [
        [{"variable": "Country", "levels": ["US", "IN"]}],
        [{"variable": "OrgSize", "levels": ["Small", "Large"]}],
    ],
)
def test_a_filter_that_keeps_a_flagged_row_or_names_another_column_is_refused(shifted, population):
    ctx, ws, _ = shifted
    assert "another unit" in _set(ctx, ws, population=population)["error"]


def test_a_program_that_does_not_read_the_column_is_not_asked(shifted):
    ctx, ws, _ = shifted
    covariates = [c for c in world.COVARIATES if c != "WorkExp"]
    assert _set(ctx, ws, covariates=covariates)["ok"]


def test_a_waiver_needs_a_typed_refusal(shifted):
    ctx, ws, _ = shifted
    waiver = [{"name": "WorkExp", "reason": f'The researcher wrote: "{WORDS}"'}]
    assert "typed none" in _set(ctx, ws, waived_units=waiver)["error"]


def test_a_typed_refusal_keeps_the_column_and_the_plan_records_it(shifted):
    ctx, ws, journal = shifted
    refused_with(journal, LOCK_PLAN, WORDS)
    waiver = [{"name": "WorkExp", "reason": f'The researcher wrote: "{WORDS}"'}]
    assert _set(ctx, ws, waived_units=waiver)["ok"]
    assert ws.get("unit_waivers") == {"H1": {"WorkExp": f'The researcher wrote: "{WORDS}"'}}
    assert "another unit" not in (items.check_programs(ws).reason or "")
    item = assemble(ws).hypotheses[0]
    assert item["unit_limitations"][0]["how"] == "keeps"
    assert "the researcher asked to keep those rows" in render_sap(assemble(ws))
    assert "Kept at your request: WorkExp is recorded in another unit" in plan_words(ws)


def test_the_reason_must_quote_the_researcher_and_name_a_flagged_column(shifted):
    ctx, ws, journal = shifted
    refused_with(journal, LOCK_PLAN, WORDS)
    vague = [{"name": "WorkExp", "reason": "it seemed fine"}]
    assert "must quote the researcher's words" in _set(ctx, ws, waived_units=vague)["error"]
    other = [{"name": "Age", "reason": f'The researcher wrote: "{WORDS}"'}]
    assert "not flagged" in _set(ctx, ws, waived_units=other)["error"]


def test_a_filter_is_a_limitation_of_the_sap_and_the_lock_question(shifted):
    ctx, ws, _ = shifted
    assert _set(ctx, ws, population=FILTER)["ok"]
    item = assemble(ws).hypotheses[0]
    assert item["unit_limitations"] == [
        {"column": "WorkExp", "by": "Country", "levels": ["IN"], "how": "excludes", "reason": ""}
    ]
    assert "the population excludes those rows" in render_sap(assemble(ws))
    assert "the population excludes those rows" in plan_words(ws)


def test_a_plan_without_a_flagged_column_is_unchanged(tmp_path):
    ctx, ws = world.world(tmp_path)
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    assert "unit_limitations" not in assemble(ws).hypotheses[0]
    assert programs.unit_limitations(ws, "H1", ws.get("programs")["H1"]) == []
