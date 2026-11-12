"""One way to run a table job: a failed job is sent once more as a new one, an offline runner and a
changed file say what to do, and the frame cache keeps the last few."""

import pytest
from logos_contract import JobRequest, JobResult, TableAsk, TableCall

from logos_engine import StepError
from logos_engine.table_jobs import FrameCache, JobWords, run_job, table_answers

WORDS = JobWords(
    start_runner="Start the runner.", register_again="Register it again.", failed="No."
)
REQUEST = JobRequest(
    kind="table",
    dataset_version_id="dv",
    snapshot_sha256="s" * 64,
    table=TableAsk(filename="f.csv", calls=[TableCall(op="relations", args={})]),
)


def result(status: str, error: str | None = None, table=None) -> JobResult:
    return JobResult(status=status, error=error, runner_version="t", table=table)


class Runner:
    """A run context whose runner answers with the results in order."""

    def __init__(self, *results: JobResult):
        self._results = list(results)
        self.sent: list[bool] = []  # whether each job was sent as a fresh one

    def run_job_blocking(self, request, *, timeout_seconds, fresh=False):
        self.sent.append(fresh)
        return self._results.pop(0)


def test_a_finished_job_is_returned_after_one_send():
    runner = Runner(result("done", table=[{"n": 1}]))
    assert run_job(runner, REQUEST, 5, WORDS).table == [{"n": 1}]
    assert runner.sent == [False]


def test_a_technical_failure_is_sent_once_more_as_a_fresh_job():
    runner = Runner(result("failed_technical", "ValueError in prepare"), result("done"))
    assert run_job(runner, REQUEST, 5, WORDS).status == "done"
    assert runner.sent == [False, True]
    again = Runner(result("failed_technical", "x"), result("failed_technical", "ValueError in run"))
    with pytest.raises(StepError, match=r"No\. \(ValueError in run\)\. Start the runner\.") as e:
        run_job(again, REQUEST, 5, WORDS)
    assert e.value.code == "RUNNER_FAILED"


def test_a_job_that_timed_out_while_polling_is_not_sent_again():
    runner = Runner(result("failed_technical", "timeout in poll"))
    with pytest.raises(StepError, match="No runner answered in time") as e:
        run_job(runner, REQUEST, 5, WORDS)
    assert e.value.code == "RUNNER_OFFLINE" and runner.sent == [False]


def test_a_file_that_changed_says_to_register_it_again():
    with pytest.raises(StepError, match="Register it again") as e:
        run_job(Runner(result("snapshot_changed")), REQUEST, 5, WORDS)
    assert e.value.code == "DATASET_CHANGED"


def test_an_answer_missing_from_a_finished_job_is_a_failure():
    assert table_answers(result("done", table=[{}, {}]), 2, WORDS) == [{}, {}]
    for short in (None, [{}]):
        with pytest.raises(StepError, match="no complete answer"):
            table_answers(result("done", table=short), 2, WORDS)


def test_the_cache_keeps_the_last_few_and_loads_a_missing_one_once():
    cache: FrameCache[str] = FrameCache(2)
    loads: list[str] = []

    def load(name):
        loads.append(name)
        return name.upper()

    assert [cache.get(k, lambda k=k: load(k)) for k in "aba"] == ["A", "B", "A"]
    cache.get("c", lambda: load("c"))  # b was the least recently used: it goes
    assert "a" in cache and "c" in cache and "b" not in cache and len(cache) == 2
    assert loads == ["a", "b", "c"]
