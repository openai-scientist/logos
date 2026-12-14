import io
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from logos_contract import JobRequest, JobResult, JobState
from pydantic import SecretStr

from management.datasets.models import Dataset, DatasetVersion
from management.infra.file_store import iter_file
from management.research.jobs.models import ResearchSeal, RunnerJob
from management.research.models import ResearchRun
from management.research.seal import run_split_digest
from management.runners.models import CloudWorkerSeen
from management.runners.service import CLOUD_WORKER, mark_cloud_worker_seen
from tests.helpers.research import open_pipeline

ENGINE_KEY = {"X-Service-Key": "test-service-key"}
RUNNER_KEY = {"X-Service-Key": "runner-service-key-for-tests"}
CONTENT = b"a,b\n1,2\n"
SHA = "a" * 64
# the id of the computation and what computed it are kept with the result and polled back whole
RESULT = {
    "status": "done",
    "runner_version": "1.0",
    "computation_id": "c" * 64,
    "environment": {"runner_build": "1.0", "python": "3.12.0"},
}
REQUEST = {
    "kind": "table",
    "dataset_version_id": "",
    "snapshot_sha256": SHA,
    "table": {"filename": "d.csv", "calls": [{"op": "hash"}]},
}


CLAIM = "/api/v1/internal/runner/jobs/claim"


@pytest.fixture
async def queue(tmp_path):
    """A stage run whose run uses a stored dataset version; the runner key is set."""
    async with open_pipeline(tmp_path) as (harness, db, run, stage, _):
        harness.app.state.settings.runner_service_key = SecretStr(RUNNER_KEY["X-Service-Key"])
        harness.app.state.settings.job_long_poll_seconds = 0
        key = f"projects/{run.project_id}/datasets/x/{uuid4()}/original.csv"
        stored = await harness.app.state.file_store.put(key, iter_file(io.BytesIO(CONTENT)))
        dataset = Dataset(
            project_id=run.project_id, name="d", created_by_user_id=run.created_by_user_id
        )
        db.add(dataset)
        await db.flush()
        version = DatasetVersion(
            dataset_id=dataset.id,
            version_number=1,
            storage_key=key,
            original_filename="d.csv",
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
            row_count=1,
            column_names=["a", "b"],
            source_type="upload",
            created_by_user_id=run.created_by_user_id,
        )
        db.add(version)
        await db.flush()
        run.dataset_version_id = version.id
        db.add(
            ResearchSeal(
                id=UUID(int=9),
                research_run_id=run.id,
                stage_key=stage.stage_key,
                plan_sha256=SHA,
                spec_sha256=SHA,
                case_version=1,
                dataset_version_id=version.id,
                snapshot_sha256=SHA,
                card_sha256=SHA,
                split_mask_sha256=None,
                confirmatory=True,
            )
        )
        await db.commit()
        yield harness, db, stage, version


def jobs_path(stage, engine=None):
    return f"/api/v1/internal/engines/{engine or stage.engine_key}/runs/{stage.id}/jobs"


def request_for(version, **more):
    return REQUEST | {"dataset_version_id": str(version.id)} | more


async def submit(client, stage, version, **more):
    return await client.post(
        jobs_path(stage), json=request_for(version, **more), headers=ENGINE_KEY
    )


def runner_path(job_id, tail):
    return f"/api/v1/internal/runner/jobs/{job_id}/{tail}"


async def test_submit_poll_claim_and_result_round_trip(queue):
    harness, _, stage, version = queue
    async with harness.client() as client:
        sent = await submit(client, stage, version)
        assert sent.status_code == 201, sent.text
        job_id = sent.json()["job_id"]
        polled = await client.get(f"{jobs_path(stage)}/{job_id}", headers=ENGINE_KEY)
        state = JobState.model_validate(polled.json())
        assert (state.state, state.result) == ("queued", None)

        claimed = await client.post(CLAIM, headers=RUNNER_KEY)
        assert claimed.status_code == 200
        assert claimed.json()["job_id"] == job_id
        JobRequest.model_validate(claimed.json()["request"])
        running = await client.get(f"{jobs_path(stage)}/{job_id}", headers=ENGINE_KEY)
        assert running.json()["state"] == "running"

        done = await client.post(runner_path(job_id, "result"), json=RESULT, headers=RUNNER_KEY)
        assert done.status_code == 200, done.text
        finished = JobState.model_validate(
            (await client.get(f"{jobs_path(stage)}/{job_id}", headers=ENGINE_KEY)).json()
        )
        assert finished.state == "finished"
        assert finished.result == JobResult.model_validate(RESULT)


async def test_submit_refuses_wrong_key_other_engine_and_unknown_stage(queue):
    harness, _, stage, version = queue
    async with harness.client() as client:
        wrong = await client.post(
            jobs_path(stage), json=request_for(version), headers={"X-Service-Key": "wrong"}
        )
        assert wrong.status_code == 401 and wrong.json()["code"] == "SERVICE_KEY_INVALID"
        other = await client.post(
            jobs_path(stage, "experiment_design"), json=request_for(version), headers=ENGINE_KEY
        )
        assert other.status_code == 404
        missing = await client.post(
            f"/api/v1/internal/engines/{stage.engine_key}/runs/{uuid4()}/jobs",
            json=request_for(version),
            headers=ENGINE_KEY,
        )
        assert missing.status_code == 404 and missing.json()["code"] == "NOT_FOUND"


async def test_runner_routes_need_the_runner_key(queue):
    harness, _, stage, version = queue
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]
        for key in ({}, {"X-Service-Key": "wrong"}, ENGINE_KEY):
            assert (await client.post(CLAIM, headers=key)).status_code == 401
            result = await client.post(runner_path(job_id, "result"), json=RESULT, headers=key)
            assert result.status_code == 401
            dataset = await client.get(runner_path(job_id, "dataset"), headers=key)
            assert dataset.status_code == 401
        harness.app.state.settings.runner_service_key = None
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 401


async def test_claim_answers_204_when_the_queue_is_empty(queue):
    harness, _, _, _ = queue
    async with harness.client() as client:
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 204


async def test_second_result_is_refused_and_the_first_stays(queue):
    harness, _, stage, version = queue
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]
        await client.post(CLAIM, headers=RUNNER_KEY)
        path = runner_path(job_id, "result")
        assert (await client.post(path, json=RESULT, headers=RUNNER_KEY)).status_code == 200
        second = await client.post(
            path, json=RESULT | {"status": "failed_technical", "error": "x"}, headers=RUNNER_KEY
        )
        assert second.status_code == 409 and second.json()["code"] == "JOB_FINISHED"
        stored = (await client.get(f"{jobs_path(stage)}/{job_id}", headers=ENGINE_KEY)).json()
        assert stored["result"]["status"] == "done"
        invalid = await client.post(path, json={"status": "bogus"}, headers=RUNNER_KEY)
        assert invalid.status_code == 422
        unknown = await client.post(runner_path(uuid4(), "result"), json=RESULT, headers=RUNNER_KEY)
        assert unknown.status_code == 404 and unknown.json()["code"] == "JOB_NOT_FOUND"


async def test_dataset_streams_only_for_a_running_job(queue):
    harness, _, stage, version = queue
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]
        path = runner_path(job_id, "dataset")
        queued = await client.get(path, headers=RUNNER_KEY)
        assert queued.status_code == 409 and queued.json()["code"] == "JOB_NOT_RUNNING"
        await client.post(CLAIM, headers=RUNNER_KEY)
        ok = await client.get(path, headers=RUNNER_KEY)
        assert ok.status_code == 200 and ok.content == CONTENT
        await client.post(runner_path(job_id, "result"), json=RESULT, headers=RUNNER_KEY)
        done = await client.get(path, headers=RUNNER_KEY)
        assert done.status_code == 409 and done.json()["code"] == "JOB_NOT_RUNNING"
        unknown = await client.get(runner_path(uuid4(), "dataset"), headers=RUNNER_KEY)
        assert unknown.status_code == 404


async def test_a_queued_job_waits_while_the_cloud_worker_is_offline(queue):
    harness, db, stage, version = queue
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]

        async def waiting():
            polled = await client.get(f"{jobs_path(stage)}/{job_id}", headers=ENGINE_KEY)
            return JobState.model_validate(polled.json()).waiting

        # never called is offline, a recent call is not, a call longer ago than the window is
        assert await waiting() == "runner_offline"
        await mark_cloud_worker_seen(db)
        await db.commit()
        assert await waiting() is None
        seen = await db.get(CloudWorkerSeen, CLOUD_WORKER)
        seen.last_seen_at = datetime.now(UTC) - timedelta(hours=1)
        await db.commit()
        assert await waiting() == "runner_offline"


async def test_a_bundle_job_takes_its_split_digest_from_the_run_never_from_the_stage(queue):
    harness, db, stage, version = queue
    run = await db.get(ResearchRun, stage.research_run_id)
    claimed = "f" * 64  # a digest the stage made for a wider split of its own
    bundle = {
        "filename": "d.csv",
        "code": "def analyze(frame): ...",
        "columns": ["a"],
        "split": {"fractions": {"exploration": 0.9}},
        "split_mask_sha256": claimed,
    }
    async with harness.client() as client:
        sent = await submit(client, stage, version, kind="bundle", table=None, bundle=bundle)
        assert sent.status_code == 201, sent.text
        job = await db.get(RunnerJob, UUID(sent.json()["job_id"]))
    stored = JobRequest.model_validate(job.request)
    assert stored.bundle.split_mask_sha256 != claimed
    assert stored.bundle.split_mask_sha256 == await run_split_digest(db, harness.app.state, run)


async def test_a_result_for_a_job_that_was_never_claimed_is_refused(queue):
    harness, db, stage, version = queue
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]
        refused = await client.post(runner_path(job_id, "result"), json=RESULT, headers=RUNNER_KEY)
    assert refused.status_code == 409 and refused.json()["code"] == "JOB_NOT_CLAIMED"
    job = await db.get(RunnerJob, UUID(job_id))
    await db.refresh(job)
    assert job.state == "queued"
