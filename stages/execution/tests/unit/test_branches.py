"""The if-then tree of the plan: code measures each signal before the unseal, runs the branch the
plan registered and records which branch fired; a signal with no branch is a deviation."""

from typing import Any

import numpy as np
import pytest
from logos_contract.handoff import AnalysisPlan, BranchSignal
from logos_engine.harness import Actor, Workspace

from logos_execution import branches, prelude
from logos_execution.blind import require_blind
from logos_execution.data.dryrun import dry_run
from tests.data.builders import program, survey, survey_card
from tests.support import world

ROWS = 1000


def tree(**changes: Any) -> list[dict[str, Any]]:
    """The tree the design stage writes, with the thresholds of its defaults."""
    entries = {
        "non_convergence": {"threshold": None, "branch": "fallback_family"},
        "sparse_level": {"threshold": 10, "branch": "merge_levels"},
        "non_linearity": {"threshold": None, "branch": "spline_robustness", "status": "deferred"},
        "row_count_drift": {
            "threshold": 0.2,
            "branch": "rerun_power_then_send_back",
            "power_floor": 0.8,
        },
        "missing_data": {"threshold": 0.2, "branch": "multiple_imputation", "status": "deferred"},
        "linear_with_covariates": {"threshold": None, "branch": "freedman_lane"},
        "separation": {"threshold": 10, "branch": "merge_covariate_levels_refit"},
    }
    found = []
    for signal, entry in entries.items():
        if changes.get(signal, True) is None:
            continue
        found.append({"signal": signal, "status": "registered", "rule": "r", **entry})
    return found


class _Host:
    def write(self, name: str, value: Any) -> None:
        return None


def workspace(entries: list[dict[str, Any]], power: float = 0.85, runs=None, drift=None):
    """A workspace that holds a plan with one hypothesis, ``entries`` as its tree and the dry
    runs and the drift items the branches read."""
    plan = AnalysisPlan(
        id="plan",
        version=1,
        hypotheses=[{"id": "H1", "decision_rule": {"alpha": 0.05}, "program": {}}],
        design_diagnosis={"hypotheses": {"H1": {"power": {"n": ROWS, "value": power}}}},
        if_then=entries,
    )
    ws = Workspace(_Host())  # type: ignore[arg-type]
    for name, value in {
        "plan": plan.model_dump(mode="json"),
        "dry_runs": runs or {},
        "drift": drift or [],
        "deviations": [],
    }.items():
        ws.put(name, value, Actor.code)
    return ws


def frame(rare: int | None = None, missing: float = 0.0):
    """The survey table; ``rare`` rows keep the site "e" and every other row has "n" or "s";
    ``missing`` is the share of rows with a missing age."""
    table = survey(n=ROWS)
    if rare is not None:
        table["site"] = np.where(np.arange(ROWS) % 2 == 0, "n", "s")
        table.loc[: rare - 1, "site"] = "e"
    table.loc[: int(ROWS * missing) - 1, "age"] = np.nan
    return table


def run_of(table, this=None, below: int | None = 10):
    this = this or program(covariates=["site"])
    return dry_run(this, survey_card(), table, np.ones(ROWS, dtype=bool), 1, 5, ROWS, 0.1, below)


def drift_item(drift: float, tolerance: float = 0.2):
    return {
        "experiment_id": "X",
        "drift": drift,
        "drift_tolerance": tolerance,
        "planned_n": ROWS,
    }


def fired(ws):
    return [(b["signal"], b["result"]) for b in ws.get(branches.LOG) or []]


def test_a_planted_sparse_level_fires_the_merge_branch_and_the_merge_builds():
    this = program(covariates=["site"])
    report = run_of(frame(rare=4), this)
    assert require_blind(report) is report
    ws = workspace(tree(), runs={"X": report})
    branches.follow(ws, {"X": "H1"}, {"X": this})
    assert fired(ws) == [("sparse_level", "applied")]
    assert (
        "e (<5)" in ws.get(branches.LOG)[0]["detail"]
        and "e + " in ws.get(branches.LOG)[0]["detail"]
    )
    merged = branches.merged(ws, "X", this)
    assert [t.kind for t in merged.transforms] == ["collapse"]
    assert merged.transforms[0].levels[0] == "e" and len(merged.transforms[0].levels) == 2
    after = run_of(frame(rare=4), merged)
    assert after["flags"]["not_computed"] is None and after["signals"]["sparse"] == []


def test_a_table_without_a_signal_fires_no_branch():
    this = program(covariates=["site", "age"])
    report = run_of(frame(), this)
    assert report["signals"]["sparse"] == []
    ws = workspace(tree(), runs={"X": report})
    branches.follow(ws, {"X": "H1"}, {"X": this})
    assert fired(ws) == [] and branches.merged(ws, "X", this) is this
    assert ws.get("deviations") == [] and ws.get(branches.PROBLEMS) == []


def test_a_merge_that_the_rule_forbids_is_recorded_as_a_deviation():
    one_level = program(exposure=["site"], reference_level="n", covariates=[])
    table = frame(rare=4)
    ws = workspace(tree(), runs={"X": run_of(table, one_level)})
    branches.follow(ws, {"X": "H1"}, {"X": one_level})
    assert fired(ws) == [("sparse_level", "not_applied")]
    assert "not applied" in ws.get("deviations")[0]["what"]
    assert branches.merged(ws, "X", one_level) is one_level
    reference = program(exposure=["site"], reference_level="e", covariates=[])
    ws = workspace(tree(), runs={"X": run_of(table, reference)})
    branches.follow(ws, {"X": "H1"}, {"X": reference})
    assert fired(ws) == [("sparse_level", "not_applied")]
    assert "reference level" in ws.get("deviations")[0]["why"]


def test_the_sparse_signal_is_measured_only_when_the_plan_registers_a_branch():
    this = program(covariates=["site"])
    assert branches.sparse_threshold(AnalysisPlan(id="plan", version=1)) is None
    assert branches.sparse_threshold(AnalysisPlan(id="plan", version=1, if_then=tree())) == 10
    assert run_of(frame(rare=4), this, below=None)["signals"]["sparse"] == []


def test_a_fall_in_the_rows_below_the_power_floor_sends_the_stage_back():
    ws = workspace(tree(), power=0.85, drift=[drift_item(-0.5)])
    branches.follow(ws, {"X": "H1"}, {})
    assert fired(ws) == [("row_count_drift", "send_back")]
    assert "analyses 500 rows against the planned 1000" in ws.get(branches.PROBLEMS)[0]
    assert ws.get("drift")[0]["branch"] == "rerun_power_then_send_back"
    assert ws.get("deviations") == []


def test_a_rise_in_the_rows_reruns_the_power_and_keeps_the_run():
    ws = workspace(tree(), power=0.85, drift=[drift_item(0.5)])
    branches.follow(ws, {"X": "H1"}, {})
    assert fired(ws) == [("row_count_drift", "kept")] and ws.get(branches.PROBLEMS) == []


def test_the_power_at_the_planned_rows_is_the_planned_power():
    assert branches.power_at_rows(0.8, 500, 500, 0.05) == pytest.approx(0.8)
    assert (
        branches.power_at_rows(0.8, 500, 125, 0.05)
        < 0.4
        < branches.power_at_rows(0.8, 500, 2000, 0.05)
    )


def test_a_drift_with_no_registered_branch_is_a_deviation():
    ws = workspace(tree(row_count_drift=None), drift=[drift_item(0.5)])
    branches.follow(ws, {"X": "H1"}, {})
    assert fired(ws) == [] and "branch" not in ws.get("drift")[0]
    assert ws.get("deviations")[0]["what"].startswith("X: the rows differ")


def test_a_share_of_missing_values_above_the_threshold_records_the_deferred_branch():
    this = program(covariates=["age"])
    ws = workspace(tree(), runs={"X": run_of(frame(missing=0.3), this)})
    branches.follow(ws, {"X": "H1"}, {"X": this})
    assert fired(ws) == [("missing_data", "deferred")]
    assert ws.get("deviations") == []
    below = workspace(tree(), runs={"X": run_of(frame(missing=0.1), this)})
    branches.follow(below, {"X": "H1"}, {"X": this})
    assert fired(below) == []


def test_a_fallback_that_ran_is_recorded_once_and_a_result_without_one_is_not():
    ws = workspace(tree())
    results = {
        "X": {"hypothesis_id": "H1", "fallback": "rank_difference"},
        "Y": {"hypothesis_id": "H1", "fallback": None},
    }
    branches.record_fallbacks(ws, results)
    branches.record_fallbacks(ws, results)
    assert fired(ws) == [("non_convergence", "fallback_ran")]


def test_a_merge_after_a_separated_fit_is_recorded_once_and_a_result_without_one_is_not():
    ws = workspace(tree())
    results = {
        "X": {"hypothesis_id": "H1", "separation_merged": ["site"]},
        "Y": {"hypothesis_id": "H1"},
    }
    branches.record_separation_merges(ws, results)
    branches.record_separation_merges(ws, results)
    assert fired(ws) == [("separation", "applied")]


def test_a_plan_without_the_separation_entry_has_no_threshold_and_records_nothing():
    assert branches.separation_rows(AnalysisPlan(id="plan", version=1, if_then=tree())) == 10
    assert branches.separation_rows(AnalysisPlan(id="plan", version=1)) is None
    ws = workspace(tree(separation=None))
    branches.record_separation_merges(
        ws, {"X": {"hypothesis_id": "H1", "separation_merged": ["site"]}}
    )
    assert fired(ws) == []


def test_the_signals_are_the_ones_the_contract_names():
    assert {e["signal"] for e in tree()} == {s.value for s in BranchSignal}


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("branches"), if_then=tree(), power=0.85)


def test_a_run_whose_rows_fall_below_the_floor_ends_before_the_unseal(planned, monkeypatch):
    real = prelude.dry_run

    def fewer(this, *args, **kwargs):
        report = real(this, *args, **kwargs)
        if this.experiment_id == "H1-main":
            report["drift"] = -0.6
        return report

    monkeypatch.setattr(prelude, "dry_run", fewer)
    ctx, ws = world.prepared(planned)
    assert ctx.platform.entries == {}
    assert ws.get("blind_end")[0].startswith("the if-then tree sends the stage back")
    assert ("row_count_drift", "send_back") in fired(ws)
    _, spent = world.prepared(planned, iteration=2)
    assert spent.get("blind_end") == [] and any(
        "allowed return" in g for g in prelude.blind_gaps(spent)
    )


def test_a_planned_run_on_a_table_without_signals_fires_nothing(planned):
    ctx, ws = world.prepared(planned)
    assert ctx.platform.entries and ws.get("blind_end") == []
    assert fired(ws) == [] and ws.get("deviations") == []
