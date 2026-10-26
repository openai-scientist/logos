"""Replay of the finished analysis jobs of a run."""

import pytest
from logos_contract import JobResult
from sqlalchemy import select

from management.datasets.models import Dataset, DatasetVersion
from management.research.jobs import service
from management.research.jobs.models import RunnerJob
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS
from tests.helpers.research import open_pipeline

REQUEST = {"kind": "execute", "seal_id": "s", "spec_sha256": "a" * 64}


def _row(experiment_id="E1", p_value=0.03):
    return {
        "experiment_id": experiment_id,
        "status": "computed",
        "family": "mean_difference",
        "estimate": {
            "metric": "mean_difference",
            "value": 0.5,
            "ci_low": 0.1,
            "ci_high": 0.9,
            "ci90_low": 0.2,
            "ci90_high": 0.8,
            "p_value": p_value,
            "n_used": 40,
        },
    }


def _result(*rows, status="done"):
    return {"status": status, "rows": list(rows), "runner_version": "1.0"}


@pytest.fixture
async def replay_env(tmp_path):
    async with open_pipeline(tmp_path) as (harness, db, run, stage, _):
        stage.engine_run_id = "engine-run-1"
        dataset = Dataset(
            project_id=run.project_id, name="d", created_by_user_id=run.created_by_user_id
        )
        db.add(dataset)
        await db.flush()
        version = DatasetVersion(
            dataset_id=dataset.id,
            version_number=1,
            storage_key="k",
            original_filename="d.csv",
            size_bytes=1,
            sha256="a" * 64,
            row_count=1,
            column_names=["a"],
            source_type="upload",
            created_by_user_id=run.created_by_user_id,
        )
        db.add(version)
        await db.commit()
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            yield harness, client, session, run, stage, version


async def _source(harness, stage, version, result, *, state="finished", kind="execute"):
    async with harness.factory() as db:
        job = RunnerJob(
            stage_run_id=stage.id,
            engine_key=stage.engine_key,
            dataset_version_id=version.id,
            kind=kind,
            request=REQUEST,
            state=state,
            result=result,
        )
        db.add(job)
        await db.commit()
        return job.id


def _url(run):
    return f"{PROJECTS}/{run.project_id}/runs/{run.id}/replay"


async def _replays(harness):
    async with harness.factory() as db:
        return list(
            await db.scalars(select(RunnerJob).where(RunnerJob.replay_of_job_id.is_not(None)))
        )


async def _answer(harness, job_id, result):
    async with harness.factory() as db:
        job = await service.get_job(db, job_id, lock=True)
        job.state = "running"
        service.finish(job, JobResult.model_validate(result))
        await db.commit()


async def test_a_replay_queues_the_stored_request_and_points_to_its_source(replay_env):
    harness, client, session, run, stage, version = replay_env
    source_id = await _source(harness, stage, version, _result(_row()))

    response = await client.post(_url(run), headers=mutation_headers(session["csrf_token"]))

    assert response.status_code == 202, response.text
    (job,) = await _replays(harness)
    assert (job.replay_of_job_id, job.state, job.request, job.kind) == (
        source_id,
        "queued",
        REQUEST,
        "execute",
    )
    assert (job.stage_run_id, job.engine_key, job.dataset_version_id) == (
        stage.id,
        stage.engine_key,
        version.id,
    )
    (item,) = response.json()["data"]
    assert item["source_job_id"] == str(source_id)
    assert item["records"] == [
        {"record_id": "engine-run-1/E1", "outcome": "pending", "differences": []}
    ]


async def test_a_second_replay_while_the_first_waits_queues_nothing(replay_env):
    harness, client, session, run, stage, version = replay_env
    await _source(harness, stage, version, _result(_row()))
    headers = mutation_headers(session["csrf_token"])

    await client.post(_url(run), headers=headers)
    again = await client.post(_url(run), headers=headers)

    assert again.status_code == 202
    assert len(await _replays(harness)) == 1


async def test_a_replay_with_the_same_numbers_is_reproduced(replay_env):
    harness, client, session, run, stage, version = replay_env
    await _source(harness, stage, version, _result(_row("E1"), _row("E2")))
    await client.post(_url(run), headers=mutation_headers(session["csrf_token"]))
    (job,) = await _replays(harness)

    await _answer(harness, job.id, _result(_row("E1"), _row("E2")))

    (item,) = (await client.get(_url(run))).json()["data"]
    assert item["state"] == "finished"
    assert [(r["record_id"], r["outcome"]) for r in item["records"]] == [
        ("engine-run-1/E1", "reproduced"),
        ("engine-run-1/E2", "reproduced"),
    ]
    again = await client.post(_url(run), headers=mutation_headers(session["csrf_token"]))
    assert again.status_code == 202
    assert len(await _replays(harness)) == 2


async def test_a_changed_estimate_is_not_reproduced(replay_env):
    harness, client, session, run, stage, version = replay_env
    await _source(harness, stage, version, _result(_row("E1"), _row("E2")))
    await client.post(_url(run), headers=mutation_headers(session["csrf_token"]))
    (job,) = await _replays(harness)

    await _answer(harness, job.id, _result(_row("E1"), _row("E2", p_value=0.04)))

    (item,) = (await client.get(_url(run))).json()["data"]
    assert {r["record_id"]: r["outcome"] for r in item["records"]} == {
        "engine-run-1/E1": "reproduced",
        "engine-run-1/E2": "not_reproduced",
    }
    assert item["records"][1]["differences"] == ["p_value: 0.03 -> 0.04"]


async def test_only_finished_execute_jobs_that_did_not_fail_are_replayed(replay_env):
    harness, client, session, run, stage, version = replay_env
    await _source(harness, stage, version, _result(_row()), kind="dry_run")
    await _source(harness, stage, version, None, state="running")
    await _source(harness, stage, version, _result(status="failed_technical"))

    response = await client.post(_url(run), headers=mutation_headers(session["csrf_token"]))

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "NOTHING_TO_REPLAY"
    assert await _replays(harness) == []


async def test_a_run_without_jobs_has_nothing_to_replay(replay_env):
    _, client, session, run, _, _ = replay_env

    response = await client.post(_url(run), headers=mutation_headers(session["csrf_token"]))

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "NOTHING_TO_REPLAY"
    assert (await client.get(_url(run))).json()["data"] == []


async def test_someone_outside_the_project_cannot_replay_or_read_a_replay(replay_env):
    harness, _, _, run, stage, version = replay_env
    await _source(harness, stage, version, _result(_row()))
    async with harness.client() as other:
        session = await login(harness, other, uid="other", email="other@example.com")
        posted = await other.post(_url(run), headers=mutation_headers(session["csrf_token"]))
        read = await other.get(_url(run))

    assert (posted.status_code, read.status_code) == (404, 404)
    assert await _replays(harness) == []
