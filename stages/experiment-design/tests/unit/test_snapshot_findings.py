"""The plan reads the facts the dataset stage measured: a missing-data note must cite each
completeness finding on a column its program reads, a pile at an end of an outcome's scale is a
limitation of the plan, a request to analyse a column both ways travels in the plan, and a count is
a number when the families are chosen."""

import pytest

from logos_experiment_design import families
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import ROBUSTNESS, call

MISSING = 'screen:missing_model:["JobSat", "Age"]'
CEILING = 'screen:floor_ceiling:["JobSat"]'


def _finding(fid: str, check_id: str, category: str, columns: list[str], **extra):
    return {"id": fid, "check_id": check_id, "category": category, "columns": columns, **extra}


def _ceiling(column: str) -> dict:
    statistic = {"name": "ceiling_share", "value": 0.2}
    return _finding(CEILING, "floor_ceiling", "plausibility", [column], statistic=statistic)


def _request(column: str) -> dict:
    return {
        "id": f"mnar:{column}",
        "column": column,
        "kind": "missing_not_at_random",
        "reason": f"{column} has empty cells",
    }


@pytest.fixture
def before_robustness(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="robustness")
    return ctx, ws


@pytest.fixture
def before_timing(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="timing")
    return ctx, ws


def _h1(ws) -> dict:
    return next(h for h in assemble(ws).hypotheses if h["id"] == "H1")


def test_a_note_that_leaves_out_a_missing_finding_on_a_read_column_is_refused(before_robustness):
    ctx, ws = before_robustness
    put(ws, "findings", [_finding(MISSING, "missing_model", "completeness", ["JobSat", "Age"])])
    refused = call(ctx, ws, "set_robustness", **ROBUSTNESS[0])
    assert MISSING in refused["error"] and "anomaly_ids" in refused["error"]
    cited = call(ctx, ws, "set_robustness", **{**ROBUSTNESS[0], "anomaly_ids": [MISSING]})
    assert cited["ok"]


def test_a_missing_finding_on_a_column_no_program_reads_needs_no_citation(before_robustness):
    ctx, ws = before_robustness
    put(ws, "findings", [_finding("f1", "value_completeness", "completeness", ["AISelect"])])
    assert call(ctx, ws, "set_robustness", **ROBUSTNESS[0])["ok"]


def test_a_finding_that_is_not_about_missing_cells_needs_no_citation(before_robustness):
    ctx, ws = before_robustness
    put(ws, "findings", [_ceiling("JobSat")])
    assert call(ctx, ws, "set_robustness", **ROBUSTNESS[0])["ok"]


def test_a_citation_of_an_id_the_snapshot_lacks_is_refused(before_robustness):
    ctx, ws = before_robustness
    refused = call(ctx, ws, "set_robustness", **{**ROBUSTNESS[0], "anomaly_ids": ["nothing"]})
    assert "not in the snapshot" in refused["error"]


def test_a_pile_at_the_ceiling_of_the_outcome_is_a_limitation_of_the_plan(before_timing):
    _, ws = before_timing
    assert "floor_ceiling_limitations" not in _h1(ws)
    put(ws, "findings", [_ceiling("JobSat")])
    entry = _h1(ws)
    assert entry["floor_ceiling_limitations"] == [
        {"column": "JobSat", "end": "ceiling", "share": 0.2}
    ]
    assert "sit at the ceiling of its scale" in render_sap(assemble(ws))


def test_a_pile_on_a_column_that_is_no_outcome_is_not_a_limitation(before_timing):
    _, ws = before_timing
    put(ws, "findings", [_ceiling("Age")])
    assert all("floor_ceiling_limitations" not in h for h in assemble(ws).hypotheses)


def test_a_sensitivity_request_travels_with_the_hypothesis_whose_program_reads_it(before_timing):
    _, ws = before_timing
    assert "sensitivity_requests" not in _h1(ws)
    put(ws, "sensitivity_requests", [_request("JobSat"), _request("AISelect")])
    assert [r["id"] for r in _h1(ws)["sensitivity_requests"]] == ["mnar:JobSat"]
    assert "Sensitivity request mnar:JobSat" in render_sap(assemble(ws))


def test_a_count_is_read_as_a_number_when_the_families_are_chosen():
    count, scale = {"measure": "count"}, {"measure": "scale"}
    assert families.fitting(count, count) == families.fitting(scale, scale)
    assert "pearson" in families.fitting(count, count)
    assert families.fitting(count, None) == families.fitting(scale, None)
    # a measure the module does not know fits every family: a count is not one of those
    assert families.fitting(count, None) != families.fitting({"measure": "unknown"}, None)
