import asyncio
import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from logos_contract import CaseDataset, JobRequest, JobResult, JobState
from logos_contract.artifacts import DATASET_DATA_CARD, EXPERIMENT_DESIGN_EXPERIMENT_INDEX
from pydantic import SecretStr
from sqlalchemy import func, select

from management.datasets.models import Dataset, DatasetVersion
from management.infra.file_store import iter_file, put_json
from management.projects.removal import delete_project_rows
from management.research.case import load
from management.research.jobs.models import ResearchBundleSeal, ResearchSeal, RunnerJob
from management.research.models import ResearchRun, RunArtifact
from tests.helpers.research import open_pipeline

ENGINE_KEY = {"X-Service-Key": "test-service-key"}
RUNNER_KEY = {"X-Service-Key": "runner-service-key-for-tests"}
CONTENT = b"a,b\n1,2\n"
SHA = "a" * 64
SEALED_SNAPSHOT = "d" * 64
REQUEST_LIMIT = 1800
SEAL_ID = str(UUID(int=9))
RESULT = {"status": "done", "rows": [], "runner_version": "1.0"}
REQUEST = {
    "kind": "execute",
    "dataset_version_id": "",
    "snapshot_sha256": SHA,
    "seal_id": SEAL_ID,
    "spec_sha256": "",
    "spec": {
        "plan_sha256": SHA,
        "experiments": [
            {
                "experiment_id": "E1",
                "type": "analysis",
                "hypothesis_ids": ["H1"],
                "datasets": ["D1"],
                "baselines": [],
                "metrics": [],
                "controls": [],
                "plan_section": "## Experiment E1",
                "family": "mean_difference",
                "reference_level": "control",
                "event_level": "yes",
            }
        ],
    },
    "card": {
        "title": "Survey",
        "n_rows": 12,
        "n_columns": 1,
        "source": {"filename": "d.csv", "format": "csv", "sha256": SHA},
        "variables": [
            {
                "name": "x",
                "position": 0,
                "type": "numeric",
                "measure": "scale",
                "measure_source": "code",
                "summary": {"n_valid": 12, "n_missing": 0},
            }
        ],
    },
    "seed": 7,
}


def spec_digest():
    return hashlib.sha256(
        json.dumps(REQUEST["spec"], ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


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
        digests = {}
        for schema_id, body in (
            (EXPERIMENT_DESIGN_EXPERIMENT_INDEX, REQUEST["spec"]),
            (DATASET_DATA_CARD, REQUEST["card"]),
        ):
            artifact_key = f"runs/{run.id}/{uuid4()}.json"
            stored_json = await put_json(harness.app.state.file_store, artifact_key, body)
            digests[schema_id] = stored_json.sha256
            db.add(
                RunArtifact(
                    run_id=run.id,
                    stage_run_id=stage.id,
                    schema_id=schema_id,
                    version=1,
                    kind="other",
                    filename="a.json",
                    content_type="application/json",
                    storage_key=artifact_key,
                    size_bytes=stored_json.size_bytes,
                    sha256=stored_json.sha256,
                )
            )
        db.add(
            ResearchSeal(
                id=UUID(SEAL_ID),
                research_run_id=run.id,
                stage_key=stage.stage_key,
                plan_sha256=SHA,
                spec_sha256=digests[EXPERIMENT_DESIGN_EXPERIMENT_INDEX],
                case_version=1,
                dataset_version_id=version.id,
                snapshot_sha256=SEALED_SNAPSHOT,
                card_sha256=digests[DATASET_DATA_CARD],
                split_mask_sha256=None,
                confirmatory=True,
            )
        )
        await db.commit()
        yield harness, db, stage, version


def jobs_path(stage, engine=None):
    return f"/api/v1/internal/engines/{engine or stage.engine_key}/runs/{stage.id}/jobs"


def request_for(version, **more):
    return REQUEST | {"dataset_version_id": str(version.id), "spec_sha256": spec_digest()} | more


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


async def test_submit_refuses_closed_stage_other_dataset_and_bad_body(queue):
    harness, db, stage, version = queue
    async with harness.client() as client:
        other = await submit(client, stage, version, dataset_version_id=str(uuid4()))
        assert other.status_code == 409 and other.json()["code"] == "JOB_DATASET_MISMATCH"
        bad = await submit(client, stage, version, kind="other")
        assert bad.status_code == 422
        await db.refresh(stage)
        stage.status = "STOPPED"
        await db.commit()
        closed = await submit(client, stage, version)
        assert closed.status_code == 409 and closed.json()["code"] == "STAGE_CLOSED"


async def test_poll_is_limited_to_the_job_of_that_stage_and_engine(queue):
    harness, _, stage, version = queue
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]
        wrong_stage = f"/api/v1/internal/engines/{stage.engine_key}/runs/{uuid4()}/jobs/{job_id}"
        assert (await client.get(wrong_stage, headers=ENGINE_KEY)).status_code == 404
        other_engine = f"{jobs_path(stage, 'experiment_design')}/{job_id}"
        assert (await client.get(other_engine, headers=ENGINE_KEY)).status_code == 404
        unknown = await client.get(f"{jobs_path(stage)}/{uuid4()}", headers=ENGINE_KEY)
        assert unknown.status_code == 404 and unknown.json()["code"] == "JOB_NOT_FOUND"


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


async def test_claim_waits_for_a_job_that_arrives(queue):
    harness, _, stage, version = queue
    harness.app.state.settings.job_long_poll_seconds = 5
    async with harness.client() as client:
        waiting = asyncio.create_task(client.post(CLAIM, headers=RUNNER_KEY))
        await asyncio.sleep(0.2)
        job_id = (await submit(client, stage, version)).json()["job_id"]
        claimed = await asyncio.wait_for(waiting, timeout=5)
        assert claimed.status_code == 200 and claimed.json()["job_id"] == job_id


async def test_claim_hands_each_job_out_once_oldest_first(queue):
    harness, _, stage, version = queue
    async with harness.client() as client:
        first = (await submit(client, stage, version)).json()["job_id"]
        second = (await submit(client, stage, version, seed=8)).json()["job_id"]
        got = [(await client.post(CLAIM, headers=RUNNER_KEY)).json()["job_id"] for _ in range(2)]
        assert got == [first, second]
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 204


async def test_running_job_past_the_timeout_is_queued_again(queue):
    harness, db, stage, version = queue
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 200
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 204
        job = await db.scalar(select(RunnerJob).where(RunnerJob.id == UUID(job_id)))
        await db.refresh(job)
        job.claimed_at = datetime.now(UTC) - timedelta(
            seconds=REQUEST_LIMIT + harness.settings.job_claim_margin_seconds + 5
        )
        await db.commit()
        again = await client.post(CLAIM, headers=RUNNER_KEY)
        assert again.status_code == 200 and again.json()["job_id"] == job_id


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


async def test_a_job_is_stored_with_the_sealed_spec_card_and_snapshot(queue):
    harness, db, stage, version = queue
    forged_spec = REQUEST["spec"] | {"plan_sha256": "f" * 64}
    forged_card = REQUEST["card"] | {"title": "Forged"}
    async with harness.client() as client:
        sent = await submit(
            client,
            stage,
            version,
            spec=forged_spec,
            card=forged_card,
            snapshot_sha256="e" * 64,
        )
        assert sent.status_code == 201, sent.text
        job = await db.get(RunnerJob, UUID(sent.json()["job_id"]))
    stored = JobRequest.model_validate(job.request)
    assert stored.spec.plan_sha256 == SHA
    assert stored.card.title == "Survey"
    assert stored.snapshot_sha256 == SEALED_SNAPSHOT
    assert stored.dataset_version_id == str(version.id)


async def test_a_seal_whose_artifacts_are_gone_refuses_the_job(queue):
    harness, db, stage, version = queue
    await db.execute(RunArtifact.__table__.delete())
    await db.commit()
    async with harness.client() as client:
        refused = await submit(client, stage, version)
    assert refused.status_code == 409 and refused.json()["code"] == "SEAL_MISMATCH"


async def test_a_job_is_not_stale_inside_its_own_time_limit(queue):
    harness, db, stage, version = queue
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]
        await client.post(CLAIM, headers=RUNNER_KEY)
        job = await db.get(RunnerJob, UUID(job_id))
        await db.refresh(job)
        # Past the margin alone, inside the job's own limit plus the margin.
        job.claimed_at = datetime.now(UTC) - timedelta(seconds=REQUEST_LIMIT - 60)
        await db.commit()
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 204


async def test_a_job_claimed_too_often_is_finished_as_failed_not_handed_out(queue):
    harness, db, stage, version = queue
    harness.app.state.settings.job_max_claims = 2
    past = REQUEST_LIMIT + harness.settings.job_claim_margin_seconds + 5
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]
        for _ in range(2):
            assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 200
            job = await db.get(RunnerJob, UUID(job_id))
            await db.refresh(job)
            job.claimed_at = datetime.now(UTC) - timedelta(seconds=past)
            await db.commit()
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 204
        state = JobState.model_validate(
            (await client.get(f"{jobs_path(stage)}/{job_id}", headers=ENGINE_KEY)).json()
        )
    assert state.state == "finished"
    assert state.result == JobResult(
        status="failed_technical", error="StaleClaim in claim", runner_version="platform"
    )
    job = await db.get(RunnerJob, UUID(job_id))
    await db.refresh(job)
    assert job.attempts == 2


async def test_a_result_for_a_job_that_was_never_claimed_is_refused(queue):
    harness, db, stage, version = queue
    async with harness.client() as client:
        job_id = (await submit(client, stage, version)).json()["job_id"]
        refused = await client.post(runner_path(job_id, "result"), json=RESULT, headers=RUNNER_KEY)
    assert refused.status_code == 409 and refused.json()["code"] == "JOB_NOT_CLAIMED"
    job = await db.get(RunnerJob, UUID(job_id))
    await db.refresh(job)
    assert job.state == "queued"


async def test_removing_a_project_removes_its_jobs_and_seals(queue):
    harness, db, stage, version = queue
    async with harness.client() as client:
        assert (await submit(client, stage, version)).status_code == 201
    run = await db.get(ResearchRun, stage.research_run_id)
    await delete_project_rows(db, run.project_id)
    await db.commit()
    assert await db.scalar(select(func.count(RunnerJob.id))) == 0
    assert await db.scalar(select(func.count(ResearchSeal.id))) == 0


DRY_SNAPSHOT = "c" * 64
NO_DATASET_MESSAGE = "Accept the dataset stage before experiment design runs its dry run."


async def settle_dataset_block(db, version, *, present=True):
    """Give the run's case the dataset block the dataset gate writes (or take it away)."""
    seal = await db.scalar(select(ResearchSeal))
    run = await db.get(ResearchRun, seal.research_run_id)
    case = load(run)
    block = (
        CaseDataset(
            dataset_version_id=str(version.id),
            snapshot_sha256=DRY_SNAPSHOT,
            card_sha256=seal.card_sha256,
            storage="platform",
        )
        if present
        else None
    )
    run.research_case = case.model_copy(update={"dataset": block}).model_dump(mode="json")
    await db.commit()


def dry_run_body(version, **more):
    body = REQUEST | {"kind": "dry_run", "dataset_version_id": str(version.id)}
    del body["seal_id"], body["spec_sha256"]
    return body | more


async def test_jobs_dry_run_needs_no_seal_and_takes_card_and_snapshot_from_the_case(queue):
    harness, db, stage, version = queue
    await settle_dataset_block(db, version)
    engine_spec = REQUEST["spec"] | {"plan_sha256": "f" * 64}
    async with harness.client() as client:
        sent = await client.post(
            jobs_path(stage),
            json=dry_run_body(
                version,
                spec=engine_spec,
                card=REQUEST["card"] | {"title": "Forged"},
                snapshot_sha256="e" * 64,
            ),
            headers=ENGINE_KEY,
        )
        assert sent.status_code == 201, sent.text
        job = await db.get(RunnerJob, UUID(sent.json()["job_id"]))
    stored = JobRequest.model_validate(job.request)
    assert job.kind == "dry_run"
    assert stored.kind == "dry_run" and stored.seal_id is None
    assert stored.spec.plan_sha256 == "f" * 64
    assert stored.card.title == "Survey"
    assert stored.snapshot_sha256 == DRY_SNAPSHOT
    assert stored.dataset_version_id == str(version.id)


async def test_jobs_dry_run_without_a_dataset_block_answers_job_no_dataset(queue):
    harness, db, stage, version = queue
    await settle_dataset_block(db, version, present=False)
    async with harness.client() as client:
        refused = await client.post(
            jobs_path(stage), json=dry_run_body(version), headers=ENGINE_KEY
        )
    assert refused.status_code == 409
    assert refused.json()["code"] == "JOB_NO_DATASET"
    assert refused.json()["message"] == NO_DATASET_MESSAGE


async def test_jobs_dry_run_with_a_card_missing_from_the_run_answers_job_no_dataset(queue):
    harness, db, stage, version = queue
    await settle_dataset_block(db, version)
    await db.execute(RunArtifact.__table__.delete())
    await db.commit()
    async with harness.client() as client:
        refused = await client.post(
            jobs_path(stage), json=dry_run_body(version), headers=ENGINE_KEY
        )
    assert refused.status_code == 409 and refused.json()["code"] == "JOB_NO_DATASET"


async def test_jobs_execute_without_a_seal_still_answers_seal_mismatch(queue):
    harness, db, stage, version = queue
    await settle_dataset_block(db, version)
    async with harness.client() as client:
        refused = await submit(client, stage, version, seal_id=str(uuid4()))
    assert refused.status_code == 409 and refused.json()["code"] == "SEAL_MISMATCH"


async def test_jobs_dataset_is_never_served_to_a_running_dry_run(queue):
    harness, db, stage, version = queue
    await settle_dataset_block(db, version)
    async with harness.client() as client:
        sent = await client.post(jobs_path(stage), json=dry_run_body(version), headers=ENGINE_KEY)
        job_id = sent.json()["job_id"]
        claimed = await client.post(CLAIM, headers=RUNNER_KEY)
        assert claimed.json()["job_id"] == job_id
        refused = await client.get(runner_path(job_id, "dataset"), headers=RUNNER_KEY)
    assert refused.status_code == 409
    assert refused.json()["code"] == "JOB_HAS_NO_DATASET"
    assert CONTENT not in refused.content


CODE = "print('analysis')"
CODE_SHA = hashlib.sha256(CODE.encode()).hexdigest()
BUNDLE = {"experiment_id": "E1", "code": CODE, "sha256": CODE_SHA}
CALIBRATION = {
    "experiment_id": "E1",
    "passed": True,
    "checks": [
        {"name": "planted", "passed": True, "estimate": 0.5, "p_value": 0.01},
    ],
}


def bundle_seal_path(stage):
    return f"/api/v1/internal/engines/{stage.engine_key}/runs/{stage.id}/bundle-seal"


def bundle_seal_body(sha=CODE_SHA, calibration=CALIBRATION):
    return {
        "bundles": [{"experiment_id": "E1", "sha256": sha}],
        "calibrations": [calibration],
    }


async def test_bundle_seal_stores_one_row_per_bundle_and_is_idempotent(queue):
    harness, db, stage, _ = queue
    async with harness.client() as client:
        sealed = await client.post(
            bundle_seal_path(stage), json=bundle_seal_body(), headers=ENGINE_KEY
        )
        again = await client.post(
            bundle_seal_path(stage), json=bundle_seal_body(), headers=ENGINE_KEY
        )
    assert sealed.status_code == 201, sealed.text
    assert again.json() == sealed.json()
    (row,) = (await db.scalars(select(ResearchBundleSeal))).all()
    assert sealed.json() == {"bundle_seal_ids": [str(row.id)]}
    assert (row.seal_id, row.stage_run_id, row.experiment_id, row.sha256) == (
        UUID(SEAL_ID),
        stage.id,
        "E1",
        CODE_SHA,
    )
    assert row.calibration["passed"] is True


async def test_bundle_seal_refuses_a_run_without_a_plan_seal(queue):
    harness, db, stage, _ = queue
    await db.execute(ResearchSeal.__table__.delete())
    await db.commit()
    async with harness.client() as client:
        refused = await client.post(
            bundle_seal_path(stage), json=bundle_seal_body(), headers=ENGINE_KEY
        )
    assert refused.status_code == 409 and refused.json()["code"] == "BUNDLE_NO_SEAL"


async def test_bundle_seal_refuses_once_an_execute_job_exists(queue):
    harness, _, stage, version = queue
    async with harness.client() as client:
        assert (await submit(client, stage, version)).status_code == 201
        refused = await client.post(
            bundle_seal_path(stage), json=bundle_seal_body(), headers=ENGINE_KEY
        )
    assert refused.status_code == 409 and refused.json()["code"] == "BUNDLE_AFTER_EXECUTE"


async def test_bundle_seal_refuses_a_bundle_without_a_passing_calibration(queue):
    harness, db, stage, _ = queue
    failing = CALIBRATION | {"passed": False}
    async with harness.client() as client:
        for body in (
            bundle_seal_body(calibration=failing),
            bundle_seal_body(calibration=CALIBRATION | {"experiment_id": "E2"}),
        ):
            refused = await client.post(bundle_seal_path(stage), json=body, headers=ENGINE_KEY)
            assert refused.status_code == 422
            assert refused.json()["code"] == "BUNDLE_CALIBRATION_FAILED"
    assert await db.scalar(select(func.count(ResearchBundleSeal.id))) == 0


async def test_bundle_seal_cannot_change_a_sealed_bundle(queue):
    harness, _, stage, _ = queue
    async with harness.client() as client:
        await client.post(bundle_seal_path(stage), json=bundle_seal_body(), headers=ENGINE_KEY)
        refused = await client.post(
            bundle_seal_path(stage), json=bundle_seal_body(sha="9" * 64), headers=ENGINE_KEY
        )
    assert refused.status_code == 409 and refused.json()["code"] == "BUNDLE_ALREADY_SEALED"


async def test_jobs_execute_takes_only_sealed_bundles(queue):
    harness, db, stage, version = queue
    other = {"experiment_id": "E1", "code": "x = 1", "sha256": hashlib.sha256(b"x = 1").hexdigest()}
    async with harness.client() as client:
        unsealed = await submit(client, stage, version, bundles=[BUNDLE])
        await client.post(bundle_seal_path(stage), json=bundle_seal_body(), headers=ENGINE_KEY)
        changed = await submit(client, stage, version, bundles=[other])
        accepted = await submit(client, stage, version, bundles=[BUNDLE])
    for refused in (unsealed, changed):
        assert refused.status_code == 409 and refused.json()["code"] == "BUNDLE_NOT_SEALED"
    assert accepted.status_code == 201, accepted.text
    job = await db.get(RunnerJob, UUID(accepted.json()["job_id"]))
    assert JobRequest.model_validate(job.request).bundles[0].sha256 == CODE_SHA


async def test_jobs_agent_trial_needs_no_seal_and_never_gets_the_dataset(queue):
    harness, db, stage, version = queue
    await settle_dataset_block(db, version)
    body = dry_run_body(
        version, kind="agent_trial", bundles=[BUNDLE], plant={"direction": 1, "seed": 3}
    )
    async with harness.client() as client:
        sent = await client.post(jobs_path(stage), json=body, headers=ENGINE_KEY)
        assert sent.status_code == 201, sent.text
        job_id = sent.json()["job_id"]
        claimed = await client.post(CLAIM, headers=RUNNER_KEY)
        assert claimed.json()["job_id"] == job_id
        refused = await client.get(runner_path(job_id, "dataset"), headers=RUNNER_KEY)
    stored = JobRequest.model_validate((await db.get(RunnerJob, UUID(job_id))).request)
    assert stored.snapshot_sha256 == DRY_SNAPSHOT and stored.seal_id is None
    assert refused.status_code == 409 and refused.json()["code"] == "JOB_HAS_NO_DATASET"
    assert CONTENT not in refused.content


async def test_an_explore_job_needs_the_runs_dataset_and_no_seal_and_a_runner_claims_it(queue):
    harness, db, stage, version = queue
    body = {
        "kind": "explore",
        "dataset_version_id": str(version.id),
        "snapshot_sha256": SHA,
        "card": REQUEST["card"],
        "explore": {"max_pairs": 5},
    }
    async with harness.client() as client:
        other = await client.post(
            jobs_path(stage),
            json=body | {"dataset_version_id": str(uuid4())},
            headers=ENGINE_KEY,
        )
        sent = await client.post(jobs_path(stage), json=body, headers=ENGINE_KEY)
        claimed = await client.post(CLAIM, headers=RUNNER_KEY)
    assert other.status_code == 409 and other.json()["code"] == "JOB_DATASET_MISMATCH"
    assert sent.status_code == 201, sent.text
    assert claimed.status_code == 200 and claimed.json()["job_id"] == sent.json()["job_id"]
    stored = JobRequest.model_validate(claimed.json()["request"])
    assert stored.kind == "explore" and stored.seal_id is None
    assert stored.disclosure == version.disclosure


async def test_a_table_job_needs_the_runs_dataset_and_no_seal_and_a_runner_claims_it(queue):
    harness, db, stage, version = queue
    body = {
        "kind": "table",
        "dataset_version_id": str(version.id),
        "snapshot_sha256": SHA,
        "table": {"filename": "d.csv", "calls": [{"op": "hash"}]},
    }
    async with harness.client() as client:
        other = await client.post(
            jobs_path(stage),
            json=body | {"dataset_version_id": str(uuid4())},
            headers=ENGINE_KEY,
        )
        sent = await client.post(jobs_path(stage), json=body, headers=ENGINE_KEY)
        claimed = await client.post(CLAIM, headers=RUNNER_KEY)
    assert other.status_code == 409 and other.json()["code"] == "JOB_DATASET_MISMATCH"
    assert sent.status_code == 201, sent.text
    assert claimed.status_code == 200 and claimed.json()["job_id"] == sent.json()["job_id"]
    stored = JobRequest.model_validate(claimed.json()["request"])
    assert stored.kind == "table" and stored.seal_id is None
    assert stored.table.calls[0].op == "hash"
