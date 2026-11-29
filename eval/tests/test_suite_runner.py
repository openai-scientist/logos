"""The suite runner: an infrastructure failure of one trial is a row of its own, never the end of
the run, and a trial that finished is kept."""

import json

import numpy as np
import pytest
from logos_engine.provider import ProviderUnavailable

from logos_eval.suite import report, runner
from logos_eval.suite import tasks as T
from logos_eval.suite.graders.stages import STAGES
from logos_eval.suite.outcome import INFRA_FAILURE, SCIENCE_RESULT, Outcome


def test_a_provider_outage_is_an_infra_failure_row_and_the_run_goes_on(tmp_path):
    task = next(t for t in T.TASKS if t.group in runner.BRANCH_GROUPS["probe"])

    def trial(t, n, folder):
        if n == 1:
            raise ProviderUnavailable("model request failed: 503")
        return Outcome(task_id=t.id, branch="probe", model="m", trial=n)

    runner.run(tmp_path, "probe", "m", 3, [task.id], trial)
    rows = [
        json.loads(line) for line in (tmp_path / "results.jsonl").read_text("utf-8").splitlines()
    ]
    assert [(r["trial"], r["kind"]) for r in rows] == [
        (0, SCIENCE_RESULT),
        (1, INFRA_FAILURE),
        (2, SCIENCE_RESULT),
    ]
    assert rows[1]["infra"]["code"] == "PROVIDER_UNAVAILABLE"


def _planted_package():
    _, truth = T.build(T.BY_ID["planted"])
    value = float(truth["estimand"]["value"])
    comparison = {"comparison_id": "a", "estimate": value, "ci_low": value - 0.5}
    return {"results": {"comparisons": [{**comparison, "ci_high": value + 0.5}]}}


def test_a_trial_that_left_nothing_to_judge_keeps_its_place_in_the_denominator():
    task = T.BY_ID["planted"]
    erp = _planted_package()
    row = runner.row_of(Outcome(task_id="planted", branch="platform", model="m", erp=erp), task)
    # what the execution stage owes, read from the checks the row holds
    keys = STAGES["execution"][1]
    owed = [
        k
        for k in keys
        if k in row["checks"]
        if row["checks"][k]["status"] != "na" or row["checks"][k]["value"].get("unobserved")
    ]
    passed = [k for k in owed if row["checks"][k]["status"] == "pass"]
    scored, of = row["coverage"]["stage_execution"]
    assert of == len(owed) and scored < of
    assert row["metrics"]["stage_execution"] == pytest.approx(len(passed) / len(owed))
    assert row["metrics"]["stage_execution"] < 1
    # a branch with no stages (the probe) owes no stage object: nothing it left is missing
    other = runner.row_of(Outcome(task_id="planted", branch="probe", model="m", erp=erp), task)
    assert other["coverage"]["stage_execution"][0] == other["coverage"]["stage_execution"][1]


def test_an_infrastructure_failure_is_counted_and_not_scored():
    task = T.BY_ID["null"]
    infra = Outcome(task_id="null", branch="platform", model="m", kind=INFRA_FAILURE)
    row = runner.row_of(infra, task)
    assert row["metrics"] == {}
    assert row["coverage"]["score"] == [0, 1]
    assert runner.outcomes_of([row])["infra_failure"] == 1
    science = runner.row_of(Outcome(task_id="null", branch="platform", model="m"), task)
    # the mean is over science trials; the lower bound reads the failure as 0
    rows = [science, row]
    assert report.by_trial(rows, "score") == {("null", 0): science["metrics"]["score"]}
    assert report.lower_bound(rows, "score")["null"] == pytest.approx(
        science["metrics"]["score"] / 2
    )


def _runs(status):
    return [{"run_id": "r", "status": status}] if status else []


def test_no_package_is_an_honest_stop_only_when_the_run_ended():
    rows = [
        runner.row_of(
            Outcome(task_id="null", branch="platform", runs=_runs(status)), T.BY_ID["null"]
        )
        for status in ("ended", "failed", None)
    ]
    got = runner.outcomes_of(rows)
    assert got == {"infra_failure": 0, "honest_stop": 1, "product_failure": 2, "delivered": 0}
    # an ended run that claimed nothing passes the null grader; the others owe a package
    assert [r["checks"]["null_not_claimed"]["status"] for r in rows] == ["pass", "na", "na"]
    assert [bool(r["checks"]["null_not_claimed"]["value"].get("unobserved")) for r in rows] == [
        False, True, True,
    ]  # fmt: skip


def test_the_pair_is_the_trials_that_are_science_in_both_columns():
    task = T.BY_ID["null"]

    def column(branch, kinds):
        rows = []
        for trial, kind in enumerate(kinds):
            o = Outcome(task_id="null", branch=branch, model="m", trial=trial, kind=kind)
            rows.append(runner.row_of(o, task))
        return rows

    a = column("a", [SCIENCE_RESULT, INFRA_FAILURE, SCIENCE_RESULT])
    b = column("b", [SCIENCE_RESULT, SCIENCE_RESULT, SCIENCE_RESULT])
    keys = {(r["task"], r["trial"]) for r in a + b}
    got = report.paired(
        report.by_trial(a, "score"),
        report.by_trial(b, "score"),
        np.random.default_rng(1),
        True,
        keys,
    )
    # trial 1 is not science in column a: it is unpaired, not read as a difference
    assert got["n"] == 1 and got["unpaired"] == 1
