"""Dataset versions warn research runs and expose the freshness of released evidence."""

from uuid import UUID

import pytest
from sqlalchemy import select

from management.research.jobs.models import RunnerJob
from management.research.models import RunEvent
from management.runners.models import RunnerRelease
from tests.helpers.datasets import CSV
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import open_pipeline
from tests.helpers.runners import DATASETS, add_runner, bearer, registration

TOKEN = "version-test-runner"


@pytest.fixture
async def versions(tmp_path):
    async with open_pipeline(tmp_path) as (harness, db, run, stage, fakes):
        runner = await add_runner(db, run.project_id, run.created_by_user_id, TOKEN)
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            first = await client.post(DATASETS, json=registration(), headers=bearer(TOKEN))
            assert first.status_code == 201, first.text
            first = first.json()
            run.dataset_version_id = UUID(first["dataset_version_id"])
            await db.commit()
            yield harness, db, run, stage, runner, client, session, first


async def replacement(client, first):
    response = await client.post(
        DATASETS, json=registration(dataset_id=first["dataset_id"]), headers=bearer(TOKEN)
    )
    assert response.status_code == 201, response.text
    return response.json()


async def warnings(db, run):
    return list(
        await db.scalars(
            select(RunEvent)
            .where(RunEvent.run_id == run.id, RunEvent.type == "dataset.superseded")
            .order_by(RunEvent.seq)
        )
    )


async def test_releases_and_paginated_dataset_versions_compute_freshness(versions):
    harness, db, run, stage, runner, client, session, first = versions
    job = RunnerJob(
        stage_run_id=stage.id,
        engine_key=stage.engine_key,
        dataset_version_id=run.dataset_version_id,
        kind="table",
        request={},
    )
    db.add(job)
    await db.flush()
    release = RunnerRelease(
        runner_id=runner.id,
        job_id=job.id,
        release_id="a" * 64,
        sequence=1,
        entry_hash="b" * 64,
        previous_hash="genesis",
        dataset_version_id=run.dataset_version_id,
        snapshot_sha256="b" * 64,
        result={"rounded_rows": 10},
        receipt={},
    )
    db.add(release)
    await db.commit()
    path = f"{PROJECTS}/{run.project_id}/runners/{runner.id}/releases"
    initial = (await client.get(path)).json()["data"][0]
    assert (initial["stale"], initial["superseded_by_version"]) == (False, None)
    second = await replacement(client, first)
    stale = (await client.get(path)).json()["data"][0]
    assert (stale["stale"], stale["superseded_by_version"]) == (True, 2)
    assert {k: v for k, v in stale.items() if k not in ("stale", "superseded_by_version")} == {
        k: v for k, v in initial.items() if k not in ("stale", "superseded_by_version")
    }
    base = f"{PROJECTS}/{run.project_id}/datasets/{first['dataset_id']}"
    listed = (await client.get(f"{base}/versions")).json()["data"]
    assert [(v["version_number"], v["superseded_by_version"]) for v in listed] == [
        (2, None),
        (1, 2),
    ]
    old_page = (await client.get(f"{base}/versions?offset=1&limit=1")).json()["data"]
    assert old_page[0]["superseded_by_version"] == 2
    detail = (await client.get(base)).json()["data"]
    assert detail["latest_version"]["id"] == second["dataset_version_id"]
    assert detail["latest_version"]["superseded_by_version"] is None
    other = await create_project(client, session, name="Other project")
    foreign = f"{PROJECTS}/{other['id']}/datasets/{first['dataset_id']}"
    assert (await client.get(foreign)).status_code == 404
    assert (await client.get(f"{foreign}/versions")).status_code == 404
    refused = await client.post(
        DATASETS, json=registration(dataset_id=other["id"]), headers=bearer(TOKEN)
    )
    assert refused.status_code == 404
    await db.refresh(run)
    assert run.status == "running"


async def test_registration_warns_each_active_run_once_per_new_version(versions):
    harness, db, run, stage, runner, client, session, first = versions
    await replacement(client, first)
    events = await warnings(db, run)
    assert [e.payload for e in events] == [{"dataset_superseded": True, "superseded_by_version": 2}]
    assert events[0].stage_run_id == stage.id
    await replacement(client, first)
    assert [e.payload["superseded_by_version"] for e in await warnings(db, run)] == [2, 3]


async def test_uploaded_versions_also_warn_an_unfinished_stage(versions):
    harness, db, run, stage, runner, client, session, first = versions
    response = await client.post(
        f"{PROJECTS}/{run.project_id}/datasets/{first['dataset_id']}/versions",
        files={"file": ("replacement.csv", CSV, "text/csv")},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert response.status_code == 201, response.text
    assert response.json()["data"]["superseded_by_version"] is None
    events = await warnings(db, run)
    assert [e.payload for e in events] == [{"dataset_superseded": True, "superseded_by_version": 2}]


@pytest.mark.parametrize("status", ["PENDING", "RUNNING", "FAILED", "STOPPED", "ACCEPTED"])
async def test_only_unfinished_stages_receive_a_replacement_warning(versions, status):
    harness, db, run, stage, runner, client, session, first = versions
    stage.status = status
    await db.commit()
    await replacement(client, first)
    assert len(await warnings(db, run)) == (1 if status in {"PENDING", "RUNNING"} else 0)
