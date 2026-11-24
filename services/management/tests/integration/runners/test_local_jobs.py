from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID

import pytest
from logos_contract import JobState
from pydantic import SecretStr

from management.datasets.models import DatasetVersion
from management.runners.models import CloudWorkerSeen
from management.runners.service import CLOUD_WORKER, mark_cloud_worker_seen
from tests.helpers.research import open_pipeline
from tests.helpers.runners import (
    CLAIM,
    DATASETS,
    ENGINE_KEY,
    INTERNAL_RUNNER,
    RUNNER_KEY,
    add_runner,
    bearer,
    registration,
)

TOKEN = "runner-token-for-tests"


def jobs_path(stage):
    return f"/api/v1/internal/engines/{stage.engine_key}/runs/{stage.id}/jobs"


@pytest.fixture
async def local(tmp_path):
    """A run whose dataset is local, a platform-stored version of its project, and the runner."""
    async with open_pipeline(tmp_path) as (harness, db, run, stage, _):
        harness.app.state.settings.runner_service_key = SecretStr(RUNNER_KEY["X-Service-Key"])
        harness.app.state.settings.job_long_poll_seconds = 0
        runner = await add_runner(db, run.project_id, run.created_by_user_id, TOKEN)
        async with harness.client() as client:
            registered = (
                await client.post(
                    DATASETS, json=registration(disclosure="strict"), headers=bearer(TOKEN)
                )
            ).json()
        version_id = UUID(registered["dataset_version_id"])
        run.dataset_version_id = version_id
        await db.commit()
        yield SimpleNamespace(
            harness=harness, db=db, run=run, stage=stage, runner=runner, version_id=version_id
        )


async def submit(env, client, **more):
    body = {
        "kind": "table",
        "dataset_version_id": str(env.version_id),
        "snapshot_sha256": "b" * 64,
        "table": {"filename": "d.csv", "calls": [{"op": "hash"}]},
        "disclosure": "standard",
    } | more
    return await client.post(jobs_path(env.stage), json=body, headers=ENGINE_KEY)


async def test_a_job_sets_its_disclosure_from_the_version_and_only_its_runner_claims_it(local):
    async with local.harness.client() as client:
        sent = await submit(local, client)
        assert sent.status_code == 201, sent.text
        job_id = sent.json()["job_id"]

        # The cloud worker never gets a job of a local file; the owner runner does.
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 204
        claimed = await client.post(CLAIM, headers=bearer(TOKEN))
        assert claimed.status_code == 200
        assert claimed.json()["job_id"] == job_id
        assert claimed.json()["request"]["disclosure"] == "strict"

        # Result ownership: the cloud worker and another runner see no such job.
        other = await add_runner(
            local.db, local.run.project_id, local.run.created_by_user_id, "other-token", name="b"
        )
        assert other.id != local.runner.id
        url = f"{INTERNAL_RUNNER}/jobs/{job_id}/result"
        result = {"status": "done", "table": [{"hash": "c" * 64}], "runner_version": "1"}
        for headers in (RUNNER_KEY, bearer("other-token")):
            refused = await client.post(url, json=result, headers=headers)
            assert refused.status_code == 404 and refused.json()["code"] == "JOB_NOT_FOUND"
        done = await client.post(url, json=result, headers=bearer(TOKEN))
        assert done.status_code == 200, done.text

        # A local job has no file to hand out.
        file = await client.get(f"{INTERNAL_RUNNER}/jobs/{job_id}/dataset", headers=bearer(TOKEN))
        assert file.status_code == 409 and file.json()["code"] == "DATASET_IS_LOCAL"


async def test_a_platform_job_is_claimed_by_the_cloud_worker_and_not_by_a_local_runner(local):
    version = await local.db.get(DatasetVersion, local.version_id)
    version.storage, version.runner_id, version.storage_key = "platform", None, "k/original.csv"
    # A file the Platform holds is one nothing limits the disclosure of, so a version cannot be
    # platform-stored and still claim the strict level the local fixture registered it with.
    version.disclosure = "standard"
    await local.db.commit()
    async with local.harness.client() as client:
        assert (await submit(local, client)).status_code == 201
        assert (await client.post(CLAIM, headers=bearer(TOKEN))).status_code == 204
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 200


async def _state(env, client, job_id):
    polled = await client.get(f"{jobs_path(env.stage)}/{job_id}", headers=ENGINE_KEY)
    return JobState.model_validate(polled.json())


async def test_a_queued_local_job_waits_while_its_runner_is_offline_or_revoked(local):
    async with local.harness.client() as client:
        job_id = (await submit(local, client)).json()["job_id"]
        assert (await _state(local, client, job_id)).waiting is None

        local.runner.last_seen_at = datetime.now(UTC) - timedelta(hours=1)
        await local.db.commit()
        assert (await _state(local, client, job_id)).waiting == "runner_offline"

        local.runner.last_seen_at = datetime.now(UTC)
        await local.db.commit()
        assert (await _state(local, client, job_id)).waiting is None

        local.runner.revoked_at = datetime.now(UTC)
        await local.db.commit()
        assert (await _state(local, client, job_id)).waiting == "runner_offline"

        # a stored file waits on the cloud worker: never called is offline, a recent call is not
        # (control), and a call longer ago than the window is offline again
        version = await local.db.get(DatasetVersion, local.version_id)
        version.storage, version.runner_id, version.storage_key = "platform", None, "k/o.csv"
        version.disclosure = "standard"
        await local.db.commit()
        assert (await _state(local, client, job_id)).waiting == "runner_offline"

        await mark_cloud_worker_seen(local.db)
        await local.db.commit()
        assert (await _state(local, client, job_id)).waiting is None

        seen = await local.db.get(CloudWorkerSeen, CLOUD_WORKER)
        seen.last_seen_at = datetime.now(UTC) - timedelta(hours=1)
        await local.db.commit()
        assert (await _state(local, client, job_id)).waiting == "runner_offline"
