"""The suite runner: an infrastructure failure of one trial is a row of its own, never the end of
the run, and a trial that finished is kept."""

import json

from logos_engine.provider import ProviderUnavailable

from logos_eval.suite import runner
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
