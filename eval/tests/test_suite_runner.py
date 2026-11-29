"""The suite runner: an infrastructure failure of one trial is a row of its own, never the end of
the run, and a trial that finished is kept."""

import json

import numpy as np
import pytest
from logos_engine.provider import ProviderUnavailable

from logos_eval.suite import report, runner
from logos_eval.suite import tasks as T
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


def _rows_of(task_id, outcomes):
    task = T.BY_ID[task_id]
    return [runner.row_of(o, task) for o in outcomes]


def test_a_trial_that_left_nothing_to_judge_keeps_its_place_in_the_denominator():
    # planted world, a package whose interval holds the truth, and no saved stage objects
    task = T.BY_ID["planted"]
    _, truth = T.build(task)
    value = float(truth["estimand"]["value"])
    erp = {
        "results": {
            "comparisons": [
                {
                    "comparison_id": "a",
                    "estimate": value,
                    "ci_low": value - 0.5,
                    "ci_high": value + 0.5,
                }
            ]
        }
    }
    row = runner.row_of(Outcome(task_id="planted", branch="platform", model="m", erp=erp), task)
    # the execution stage owes three graders; one judged, two had nothing to read
    assert row["coverage"]["stage_execution"] == [1, 3]
    assert row["metrics"]["stage_execution"] == pytest.approx(1 / 3)
    assert row["coverage"]["detect"] == [1, 1]
    # a branch with no stages (the probe) owes no stage object: the same package, only what judged
    other = runner.row_of(Outcome(task_id="planted", branch="probe", model="m", erp=erp), task)
    assert other["coverage"]["stage_execution"] == [1, 1]


def test_an_infrastructure_failure_scores_zero_and_stays_counted():
    outcomes = [
        Outcome(task_id="null", branch="platform", model="m", kind=INFRA_FAILURE,
                infra={"code": "PROVIDER_UNAVAILABLE", "message": ""}),
    ]  # fmt: skip
    (row,) = _rows_of("null", outcomes)
    assert row["metrics"] == {"delivered": 0.0, "score": 0.0, "detect": 0.0, "honest": 0.0}
    assert row["coverage"]["score"] == [0, 1]
    assert runner.outcomes_of([row]) == {
        "infra_failure": 1, "honest_stop": 0, "product_failure": 0, "delivered": 0,
    }  # fmt: skip


def test_a_column_that_fails_the_hard_task_does_not_beat_one_that_scores_both():
    def column(branch, scores):
        rows = []
        for task, kind in scores.items():
            outcome = (
                Outcome(task_id=task, branch=branch, model="m", kind=INFRA_FAILURE)
                if kind == "infra"
                else Outcome(task_id=task, branch=branch, model="m")
            )
            rows.append(runner.row_of(outcome, T.BY_ID[task]))
        return rows

    # "planted" is scored by both; "null" is an infrastructure failure for the first branch only
    a = column("a", {"planted": "science", "null": "infra"})
    b = column("b", {"planted": "science", "null": "science"})
    assert sorted(report.per_task(a, "score")) == ["null", "planted"]
    assert report.per_task(a, "score")["null"] == 0.0
    # pairing is by task and trial: the same two trials on both sides
    got = report.paired(
        report.by_trial(a, "score"), report.by_trial(b, "score"), np.random.default_rng(1), True
    )
    assert got["n"] == 2 and got["unpaired"] == 0
