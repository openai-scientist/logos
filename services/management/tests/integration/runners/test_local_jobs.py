from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from logos_contract import JobState, PauseReason, Phase
from pydantic import SecretStr
from sqlalchemy import select, update

from management.datasets.models import DatasetVersion
from management.research.models import ResearchRun, StageRun
from management.research.orchestrator import (
    _current_runner_capabilities,
    detect_lost_engine_runs,
    first_stage_inputs,
)
from management.runners.models import Runner
from tests.helpers.research import open_pipeline, open_pipeline_api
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
    local.stage.step_key = "work"
    await local.db.commit()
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
        assert claimed.json()["request"]["context"] == {
            "run_id": str(local.run.id),
            "stage": local.stage.stage_key,
            "step_key": "work",
            "step_index": 1,
            "steps_total": 1,
            "step_label": "Work",
        }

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


async def test_a_job_of_another_dataset_version_is_refused(local):
    async with local.harness.client() as client:
        refused = await submit(local, client, dataset_version_id=str(uuid4()))
        assert refused.status_code == 409 and refused.json()["code"] == "JOB_DATASET_MISMATCH"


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


async def test_the_first_stage_of_a_local_run_gets_no_file_to_download(local):
    await local.db.refresh(local.run)
    inputs = await first_stage_inputs(local.db, local.harness.app.state, local.run)
    dataset = inputs.params["dataset"]
    assert (dataset["storage"], dataset["disclosure"], dataset["sha256"]) == (
        "local",
        "strict",
        "b" * 64,
    )
    assert inputs.artifacts == []
    assert dataset["runner_capabilities"] is None


async def test_a_local_stage_gets_the_manifest_of_the_runner_that_registered_its_version(local):
    manifest = {
        "contract_version": "1", "node_version": "0.1.0", "families": [],
        "floors": {"min_cell": 5, "k_min": 5}, "isolation": "none",
        "runtime_pin_sha256": None,
    }
    local.runner.capabilities = manifest
    await add_runner(local.db, local.runner.project_id, local.runner.created_by_user_id, "other")
    await local.db.commit()
    await local.db.refresh(local.run)
    inputs = await first_stage_inputs(local.db, local.harness.app.state, local.run)
    assert inputs.params["dataset"]["runner_capabilities"] == manifest


async def test_a_rerun_reads_the_manifest_the_runner_has_now(local):
    await local.db.refresh(local.run)
    stale = await first_stage_inputs(local.db, local.harness.app.state, local.run)
    manifest = {"contract_version": "1", "families": [{"family": "data_card"}]}
    local.runner.capabilities = manifest
    await local.db.commit()
    fresh = await _current_runner_capabilities(local.db, stale)
    assert fresh.params["dataset"]["runner_capabilities"] == manifest
    assert fresh.params["dataset"]["sha256"] == stale.params["dataset"]["sha256"]


async def test_a_local_stage_without_a_registered_runner_gets_a_null_manifest(local, monkeypatch):
    await local.db.refresh(local.run)
    version = await local.db.get(DatasetVersion, local.version_id)
    # An unresolved owner can be read defensively without persisting an invalid local version.
    monkeypatch.setattr(local.db, "autoflush", False)
    version.runner_id = None
    inputs = await first_stage_inputs(local.db, local.harness.app.state, local.run)
    assert inputs.params["dataset"]["runner_capabilities"] is None


async def test_the_sweep_resumes_a_stage_paused_for_an_offline_runner_once_it_is_back(tmp_path):
    async with open_pipeline_api(tmp_path) as (harness, client, session, project, run, fakes):
        async with harness.factory() as db:
            row = await db.get(ResearchRun, UUID(run["id"]))
            runner = await add_runner(db, row.project_id, row.created_by_user_id, TOKEN)
            registered = await client.post(DATASETS, json=registration(), headers=bearer(TOKEN))
            row.dataset_version_id = UUID(registered.json()["dataset_version_id"])
            runner_id = runner.id
            await db.commit()
        async with harness.factory() as db:
            await db.execute(update(Runner).where(Runner.id == runner_id).values(last_seen_at=None))
            await db.commit()
        fake = fakes["hypothesis"]
        stage_row = await _latest_stage(harness, row.id)
        fake._paused[stage_row.engine_run_id] = fake.states[stage_row.engine_run_id].phase
        await fake.to_phase(
            stage_row.engine_run_id, Phase.paused, reason=PauseReason.runner_offline
        )
        assert fake.states[stage_row.engine_run_id].pause_reason == PauseReason.runner_offline

        await detect_lost_engine_runs(harness.app.state)
        offline_resumes = len(fake.resumes)
        assert offline_resumes == 0  # the runner has not called the Platform since

        async with harness.factory() as db:
            seen = await db.get(Runner, runner_id)
            seen.last_seen_at = datetime.now(UTC)
            await db.commit()
        await detect_lost_engine_runs(harness.app.state)
        assert len(fake.resumes) == 1


async def _latest_stage(harness, run_id):
    async with harness.factory() as db:
        return (
            await db.scalars(
                select(StageRun)
                .where(StageRun.research_run_id == run_id)
                .order_by(StageRun.created_at.desc())
            )
        ).first()
