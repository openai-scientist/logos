"""The suite runner: an infrastructure failure of one trial is a row of its own, never the end of
the run, and a trial that finished is kept."""

import json

import pytest
from logos_engine.provider import ProviderUnavailable

from logos_eval.suite import report, runner
from logos_eval.suite import tasks as T
from logos_eval.suite.graders.stages import STAGES
from logos_eval.suite.outcome import INFRA_FAILURE, SCIENCE_RESULT, Outcome, from_saved_run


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


@pytest.mark.parametrize("code", ["CODE_REQUIRED", "STAGE_TIME_LIMIT"])
def test_an_infrastructure_failure_is_counted_and_not_scored(tmp_path, code):
    task = T.BY_ID["null"]
    (tmp_path / "run.json").write_text(
        json.dumps({"run_id": "r1", "failure": {"code": code}}), encoding="utf-8"
    )
    infra = from_saved_run(tmp_path, [], task_id="null", model="m")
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


@pytest.mark.parametrize(
    ("other_draw", "retry_failed", "unpaired"),
    [("draw-2", False, 1), ("another-draw", False, 2), ("another-draw", True, 2)],
)
def test_the_pair_uses_science_trials_with_matching_datasets(other_draw, retry_failed, unpaired):
    task = T.BY_ID["null"]

    def column(branch, kinds, draws):
        rows = []
        for trial, (kind, draw) in enumerate(zip(kinds, draws, strict=True)):
            o = Outcome(
                task_id="null",
                branch=branch,
                model="m",
                trial=trial,
                kind=kind,
                datasets=[{"id": "primary", "path": "table.csv", "sha256": draw}],
            )
            rows.append(runner.row_of(o, task))
        return rows

    a = column("a", [SCIENCE_RESULT, INFRA_FAILURE, SCIENCE_RESULT], ("draw-0", "draw-1", "draw-2"))
    b = column(
        "b", [SCIENCE_RESULT, SCIENCE_RESULT, SCIENCE_RESULT], ("draw-0", "draw-1", other_draw)
    )
    if retry_failed:
        retry = Outcome(
            task_id="null",
            branch="a",
            model="m",
            trial=2,
            kind=INFRA_FAILURE,
            datasets=[{"id": "primary", "path": "table.csv", "sha256": other_draw}],
        )
        a.append(runner.row_of(retry, task))
    pima = T.BY_ID["pima"]
    a.append(runner.row_of(Outcome(task_id=pima.id, branch="a", model="m"), pima))
    b.append(runner.row_of(Outcome(task_id=pima.id, branch="b", model="m"), pima))
    rows = [line.strip("|").split("|") for line in report.render(a + b).splitlines()]
    (cells,) = [row for row in rows if len(row) == 7 and row[0].strip() == "score"]
    assert (int(cells[3]), int(cells[-1])) == (1, unpaired)
