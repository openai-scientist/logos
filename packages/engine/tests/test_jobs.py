"""The engine's runner-job client: submit, poll, reuse after a restart, give up after a timeout."""

import json

import httpx
import pytest
from logos_contract import JobResult, JobState, Phase
from logos_contract.paths import SERVICE_KEY_HEADER

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.jobs import run_job
from logos_engine.publish import PlatformClient, PlatformError
from logos_engine.testing import EngineHarness, FakeLLMFactory, FakePlatform
from logos_engine.testing.harness import SERVICE_KEY, keys

SHA = "a" * 64
REQUEST = dict(
    kind="table",
    dataset_version_id="d1",
    snapshot_sha256=SHA,
    table={"filename": "d.csv", "calls": [{"op": "hash"}]},
)
DONE = {"status": "done", "runner_version": "1"}
BASE = "http://platform.test/api/internal/engines/execution/runs/sr-1"


def _request():
    from logos_contract import JobRequest

    return JobRequest.model_validate(REQUEST)


class FakeJobs:
    """A Platform that queues jobs and finishes each after ``polls_to_finish`` polls."""

    def __init__(self, polls_to_finish: int = 0, key: str = "k"):
        self.key = key
        self.polls_to_finish = polls_to_finish
        self.submitted: list[dict] = []
        self.polls: dict[str, int] = {}
        self.urls: list[tuple[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers[SERVICE_KEY_HEADER] == self.key
        self.urls.append((request.method, request.url.path))
        if request.method == "POST":
            self.submitted.append(json.loads(request.content))
            return httpx.Response(201, json={"job_id": f"job-{len(self.submitted)}"})
        job_id = request.url.path.rsplit("/", 1)[1]
        self.polls[job_id] = self.polls.get(job_id, 0) + 1
        finished = self.polls[job_id] > self.polls_to_finish
        state = {"job_id": job_id, "state": "finished" if finished else "running"}
        if finished:
            state["result"] = DONE
        return httpx.Response(200, json=state)


def _client(handler) -> PlatformClient:
    return PlatformClient(BASE, "k", transport=httpx.MockTransport(handler), base_delay=0)


async def _run(client, tmp_path, **kwargs):
    return await run_job(
        client,
        tmp_path,
        _request(),
        poll_seconds=0.001,
        timeout_seconds=kwargs.pop("timeout_seconds", 5),
        checkpoint=lambda: None,
        fresh=kwargs.pop("fresh", False),
    )


async def test_submit_posts_the_request_under_the_stage_run_and_returns_the_id():
    fake = FakeJobs()
    job_id = await _client(fake).submit_job(_request())
    assert job_id == "job-1"
    assert fake.urls == [("POST", "/api/internal/engines/execution/runs/sr-1/jobs")]
    assert fake.submitted[0]["kind"] == "table" and fake.submitted[0]["snapshot_sha256"] == SHA


async def test_get_job_reads_the_state_under_the_stage_run():
    fake = FakeJobs()
    state = await _client(fake).get_job("job-9")
    assert isinstance(state, JobState) and state.state == "finished"
    assert fake.urls == [("GET", "/api/internal/engines/execution/runs/sr-1/jobs/job-9")]


async def test_a_refused_submit_is_a_platform_error():
    client = _client(lambda r: httpx.Response(409, json={"code": "DATASET_MISMATCH"}))
    with pytest.raises(PlatformError, match="DATASET_MISMATCH"):
        await client.submit_job(_request())


async def test_run_job_polls_until_the_job_finishes_and_saves_the_id_first(tmp_path):
    fake = FakeJobs(polls_to_finish=2)
    result = await _run(_client(fake), tmp_path)
    assert result == JobResult.model_validate(DONE)
    assert fake.polls == {"job-1": 3}
    assert json.loads((tmp_path / "job.json").read_text())["job_id"] == "job-1"


async def test_a_resumed_step_waits_for_the_saved_job_and_does_not_submit_again(tmp_path):
    first = FakeJobs()
    await _run(_client(first), tmp_path)
    second = FakeJobs()
    result = await _run(_client(second), tmp_path)
    assert result.status == "done"
    assert second.submitted == [] and second.polls == {"job-1": 1}


async def test_a_fresh_retry_submits_a_new_job_for_the_same_request(tmp_path):
    await _run(_client(FakeJobs()), tmp_path)
    retry = FakeJobs()
    await _run(_client(retry), tmp_path, fresh=True)
    assert len(retry.submitted) == 1


async def test_a_different_request_submits_a_new_job(tmp_path):
    (tmp_path / "job.json").write_text(json.dumps({"job_id": "old", "request_sha256": "x"}))
    fake = FakeJobs()
    await _run(_client(fake), tmp_path)
    assert len(fake.submitted) == 1 and list(fake.polls) == ["job-1"]


async def test_a_job_that_never_finishes_times_out_as_failed_technical(tmp_path):
    fake = FakeJobs(polls_to_finish=10**9)
    result = await _run(_client(fake), tmp_path, timeout_seconds=0.05)
    assert (result.status, result.error) == ("failed_technical", "timeout in poll")


async def test_node_review_wait_has_no_timeout_and_completes_when_released(tmp_path):
    class ReviewJobs(FakeJobs):
        def __init__(self):
            super().__init__()
            self.review_polls = 0

        def __call__(self, request):
            if request.method == "GET" and self.review_polls < 2:
                self.review_polls += 1
                job_id = request.url.path.rsplit("/", 1)[1]
                return httpx.Response(
                    200,
                    json={"job_id": job_id, "state": "running", "waiting": "node_review"},
                )
            return super().__call__(request)

    fake = ReviewJobs()
    result = await _run(_client(fake), tmp_path, timeout_seconds=0.001)
    assert result.status == "done"
    assert fake.review_polls == 2


async def test_a_finished_job_without_a_result_is_failed_technical(tmp_path):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(201, json={"job_id": "j"})
        return httpx.Response(200, json={"job_id": "j", "state": "finished"})

    result = await _run(_client(handler), tmp_path)
    assert (result.status, result.error) == ("failed_technical", "missing result in poll")


class JobPlatform(FakePlatform):
    def __init__(self):
        super().__init__(SERVICE_KEY)
        self.jobs = FakeJobs(polls_to_finish=1, key=SERVICE_KEY)
        self.transport = httpx.MockTransport(self._route)

    def _route(self, request):
        if "/jobs" in request.url.path:
            return self.jobs(request)
        return self._handle(request)


async def test_a_step_runs_a_job_through_its_context(tmp_path):
    seen = []

    async def step(ctx):
        result = await ctx.run_job(_request(), poll_seconds=0.001, timeout_seconds=5)
        seen.append(result.status)
        return StepResult(outputs={"out.md": "ok"})

    spec = EngineSpec(
        engine_key="jb",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, step)],
        primary_artifact="out.md",
        output_schemas={"out.md": "jb.out/v1"},
    )
    platform = JobPlatform()
    harness = EngineHarness(spec, tmp_path / "runs", client_factory=FakeLLMFactory({}))
    harness.platform = platform
    async with harness as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
    assert seen == ["done"] and len(platform.jobs.submitted) == 1


async def test_a_sync_step_runs_a_job_through_run_job_blocking(tmp_path):
    seen = []

    def step(ctx):
        result = ctx.run_job_blocking(_request(), poll_seconds=0.001, timeout_seconds=5)
        seen.append(result.status)
        return StepResult(outputs={"out.md": "ok"})

    spec = EngineSpec(
        engine_key="jb",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, step)],
        primary_artifact="out.md",
        output_schemas={"out.md": "jb.out/v1"},
    )
    platform = JobPlatform()
    harness = EngineHarness(spec, tmp_path / "runs", client_factory=FakeLLMFactory({}))
    harness.platform = platform
    async with harness as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
    assert seen == ["done"] and len(platform.jobs.submitted) == 1


class OfflineJobs(FakeJobs):
    """A job that reports its runner offline until ``online`` is set, then finishes."""

    def __init__(self, key: str = "k"):
        super().__init__(key=key)
        self.online = False

    def __call__(self, request):
        if request.method == "GET" and not self.online:
            self.urls.append((request.method, request.url.path))
            job_id = request.url.path.rsplit("/", 1)[1]
            state = {"job_id": job_id, "state": "queued", "waiting": "runner_offline"}
            return httpx.Response(200, json=state)
        return super().__call__(request)


async def test_a_job_of_an_offline_runner_pauses_the_run_and_a_resume_reuses_the_job(tmp_path):
    seen = []

    async def step(ctx):
        result = await ctx.run_job(_request(), poll_seconds=0.001, timeout_seconds=5)
        seen.append(result.status)
        return StepResult(outputs={"out.md": "ok"})

    spec = EngineSpec(
        engine_key="jb",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, step)],
        primary_artifact="out.md",
        output_schemas={"out.md": "jb.out/v1"},
    )
    platform = JobPlatform()
    platform.jobs = OfflineJobs(key=SERVICE_KEY)
    harness = EngineHarness(spec, tmp_path / "runs", client_factory=FakeLLMFactory({}))
    harness.platform = platform
    async with harness as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "paused")
        assert state["pause_reason"] == "runner_offline" and seen == []
        platform.jobs.online = True
        assert (await h.resume(run_id, keys())).status_code == 200
        await h.wait_phase(run_id, "published")
    assert seen == ["done"] and len(platform.jobs.submitted) == 1
