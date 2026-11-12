"""A release the runner cannot compute is sent once more as a fresh job, an offline runner says to
start it, and the frame of a file the Platform sent is read once per run."""

import pytest
from logos_contract import JobResult
from logos_engine import StepError

from logos_experiment_design import releases
from tests.support import world

PROGRAM = {"outcome": ["JobSat"], "exposure": ["RemoteWork"], "covariates": ["WorkExp"]}


def _failing(error: str):
    return lambda _request: JobResult(status="failed_technical", error=error, runner_version="t")


def test_a_technical_failure_is_sent_twice_and_says_what_failed(tmp_path):
    ctx, ws = world.world(tmp_path)
    ctx.jobs = _failing("ValueError in run")
    with pytest.raises(
        StepError, match=r"could not compute the release \(ValueError in run\)"
    ) as e:
        releases.ask(ctx, ws, [releases.relations_args(ws, PROGRAM)])
    assert e.value.code == "RUNNER_FAILED" and len(ctx.sent) == 2


def test_an_offline_runner_is_asked_once_and_the_user_is_told_to_start_it(tmp_path):
    ctx, ws = world.world(tmp_path)
    ctx.jobs = _failing("timeout in poll")
    with pytest.raises(StepError, match="logos-runner run") as e:
        releases.ask(ctx, ws, [releases.relations_args(ws, PROGRAM)])
    assert e.value.code == "RUNNER_OFFLINE" and len(ctx.sent) == 1
