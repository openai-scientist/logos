"""The checks a new Run queues: a turn beside them leaves their record alone, and checks a
restart cut off are queued again."""

from __future__ import annotations

import asyncio
from threading import Event
from uuid import UUID

import pytest
from agents.testing import assistant_message
from logos_agent import Role
from logos_data.objects import DatasetVersion as CoreVersion

from management.skills.service import seed_on_start
from management.workspace import continuity, turns
from management.workspace.data import routes as data_routes
from management.workspace.data import service, store
from management.workspace.data.jobs import DataJobs, jobs_of
from management.workspace.record import study_reads
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    intake_of,
    records,
    settle,
    study,
    workspace,
)
from tests.integration.workspace.test_workspace_data import table
from tests.integration.workspace.test_workspace_multi_outcome import two_outcomes


@pytest.fixture(autouse=True)
def _no_sandbox(harness: Harness):
    """No code of the agent runs here: a turn opens no container."""
    harness.app.state.workspace_sandbox = lambda: None


async def _fresh(harness: Harness, client):
    """A researcher, a data Workspace not yet opened, and the intake of an uploaded table."""
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None  # the platform's own tools
    harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model

    async def build():
        # as the server does at its start: the tests' one connection cannot seed beside a job
        await seed_on_start(harness.factory, harness.app.state)
        ws = await workspace(client, s)
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        assert uploaded.status_code == 201, uploaded.text
        dataset = uploaded.json()["data"]
        return ws, dataset, await intake_of(client, s, dataset)

    fresh = await harness.remembered(client, ("fresh_bank",), build)
    harness.app.state.skills_seeded = True  # the rows came back; what the server knows does not
    return s, *fresh


def _runs(s, ws) -> str:
    return f"{s.base}/{ws['id']}/runs"


async def _done(harness: Harness) -> None:
    await settle(harness)
    await jobs_of(harness.app.state).settle()
    await settle(harness)


async def test_a_turn_that_starts_while_the_checks_run_does_not_touch_their_record(
    harness: Harness, monkeypatch
):
    """A reader of the kept record cleared it under the job: a new Run lost its checks."""
    async with harness.client() as client:
        s, ws, _, version_id = await _fresh(harness, client)
        s.model.extend([[assistant_message("The survey is done.")]])
        begun, read, seen = Event(), Event(), []
        checks, may_see = service.run_checks, turns.may_see

        def held(record, *args, **kwargs):
            found = checks(record, *args, **kwargs)
            begun.set()
            assert read.wait(30)
            seen.append((record.opened_from, len(record.new_lines()) > 0))
            return found

        async def beside(app_state, workspace, user_id):
            assert await asyncio.to_thread(begun.wait, 30)
            sees = await may_see(app_state, workspace, user_id)
            async with study_reads(app_state, workspace.id) as db:
                record = await store.load(db, app_state, workspace)
            seen.append(len(record.new_lines()) + record.count(CoreVersion))
            read.set()
            return sees

        monkeypatch.setattr(service, "run_checks", held)
        monkeypatch.setattr(turns, "may_see", beside)
        made = await client.post(
            _runs(s, ws), headers=s.headers,
            json={"title": "Prepare", "purpose": "predict y", "aim": "explore", "outcome": "y",
                  "inputs": [{"dataset_version_id": version_id, "role": "primary"}],
                  "until": "survey"},
        )  # fmt: skip
        assert made.status_code == 201, made.text
        await _done(harness)
        rows = await records(harness, ws["id"])
    # the reader sees nothing the job has not written, and the job keeps its own
    assert seen == [0, (version_id, True)]
    assert any(r.kind == "job.finished" and r.payload.get("job") == "checks" for r in rows)


async def test_checks_a_restart_cut_off_are_queued_again_and_count_only_when_finished(
    harness: Harness, monkeypatch
):
    """The process died under the checks: they read as queued for ever, and no later Run ran
    them."""
    async with harness.client() as client:
        s, ws, _, version_id = await _fresh(harness, client)
        real = DataJobs._job

        async def died(*_args, **_kwargs):
            return None

        monkeypatch.setattr(DataJobs, "_job", died)
        made = await client.post(
            _runs(s, ws),
            json={"title": "Prepare", "outcome": "y", "aim": "explore",
                  "inputs": [{"dataset_version_id": version_id, "role": "primary"}]},
            headers=s.headers,
        )  # fmt: skip
        assert made.status_code == 201, made.text
        lost = made.json()["data"]["work"]["checks_job_id"]
        await _done(harness)
        state = harness.app.state
        async with study_reads(state) as db:
            assert not await data_routes.checked(state, db, UUID(ws["id"]))
        monkeypatch.setattr(DataJobs, "_job", real)
        await continuity.recover(state)
        await _done(harness)
        job = (await client.get(f"{s.base}/{ws['id']}/data/jobs/{lost}")).json()["data"]
        assert job["status"] == "failed" and "server restarted" in job["error"]
        async with study_reads(state) as db:
            assert await data_routes.checked(state, db, UUID(ws["id"]))


async def test_manual_split_previews_then_seals_during_initial_checks(harness: Harness):
    async with harness.client() as client:
        s, ws, _, version_id = await _fresh(harness, client)
        split = {"method": "by_group", "column": "age", "fraction": 0.25}
        body = {
            "title": "Grouped holdout",
            "inputs": [{"dataset_version_id": version_id}],
            "aim": "predict_or_test",
            "outcome": "y",
            "split": split,
        }
        url = _runs(s, ws)
        for change in (
            {"aim": "explore"},
            {"outcome": None},
            {"defer_checks": True},
            {"split": {"method": "by_time"}},
            {"split": {**split, "column": "y"}},
            {"split": {**split, "column": "absent"}},
            {"split": {**split, "method": "random"}},
            {"split": {**split, "fraction": 0.75}},
        ):
            for endpoint in (url + "/preview", url):
                refused = await client.post(endpoint, json={**body, **change}, headers=s.headers)
                assert refused.status_code == 422, refused.text
        preview = await client.post(url + "/preview", json=body, headers=s.headers)
        assert preview.status_code == 200, preview.text
        assert preview.json()["data"]["split"] == split
        assert (await client.get(url)).json()["data"] == []
        started = await client.post(url, json=body, headers=s.headers)
        assert started.status_code == 201, started.text
        run = started.json()["data"]
        assert run["plan"]["split"] == split
        await _done(harness)
        data = f"{s.base}/{ws['id']}/data"
        params = {"run_id": run["id"]}
        job = await client.get(f"{data}/jobs/{run['work']['checks_job_id']}", params=params)
        assert job.json()["data"]["status"] == "finished", job.text
        seal = job.json()["data"]["result"]["seal"]
        assert seal["method"] == "by_group" and seal["columns"] == ["age"]
        assert seal["fraction"] == 0.25 and 0 < seal["confirmation_rows"] < 400
        rows = await client.get(f"{s.base}/{ws['id']}/phases", params=params)
        phases = rows.json()["data"]["phases"]
        assert next(p for p in phases if p["key"] == "intake")["sealed"]


async def test_fresh_data_runs_isolate_recipes_and_repeated_core_ids(harness: Harness):
    async with harness.client() as client:
        s, ws, _, version_id = await _fresh(harness, client)
        other = await upload_dataset(
            client,
            s.session,
            s.project["id"],
            name="Other",
            content=two_outcomes(),
            filename="other.csv",
        )
        assert other.status_code == 201, other.text
        other_id = await intake_of(client, s, other.json()["data"])
        made_runs = []
        for chosen in (version_id, version_id, other_id):
            body = {
                "title": "Prepare",
                "inputs": [{"dataset_version_id": chosen}],
                "aim": "explore",
            }
            preview = await client.post(f"{_runs(s, ws)}/preview", json=body, headers=s.headers)
            assert preview.status_code == 200, preview.text
            assert preview.json()["data"]["datasets"][0]["version_id"] == chosen
            response = await client.post(_runs(s, ws), json=body, headers=s.headers)
            assert response.status_code == 201, response.text
            made = response.json()["data"]
            assert made["workspace_id"] == ws["id"]
            assert made["plan"]["fresh_data"] is True
            assert made["datasets"][0]["version_id"] == chosen
            await _done(harness)
            ended = await client.post(
                f"{_runs(s, ws)}/{made['id']}/finish",
                json={"status": "stopped", "reason": "Selection complete"},
                headers=s.headers,
            )
            assert ended.status_code == 200, ended.text
            made_runs.append((made, ended.json()["data"]))
        rows = await records(harness, ws["id"])
        recipe_ids = []
        core_ids = []
        for made, ended in made_runs:
            own = [r for r in rows if made["seq"]["from"] < r.seq < ended["seq"]["to"]]
            recipe_ids.append(next(r.object_id for r in own if r.object_kind == "recipe"))
            core_ids.append(
                next(r.object_id for r in own if r.object_kind == "data.datasetversion")
            )
            detail = (await client.get(f"{_runs(s, ws)}/{made['id']}")).json()["data"]
            assert detail["datasets"][0]["version_id"] == made["datasets"][0]["version_id"]
        assert len(set(recipe_ids)) == 3
        assert core_ids[0] != core_ids[1]
