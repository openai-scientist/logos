"""Starting a Run by its contract: the researcher chooses the data, the aim and how far the core
goes; the Platform opens the Run naming that data, opens the Workspace on it, queues the check
suite and starts the agent on the phases up to the one chosen. Nothing is typed to the agent."""

from __future__ import annotations

import asyncio
from threading import Event
from uuid import UUID

from agents.testing import assistant_message
from logos_agent import Role
from logos_data.objects import DatasetVersion as CoreVersion

from management.core.errors import APIError
from management.skills.service import seed_on_start
from management.workspace import continuity, turns
from management.workspace.data import routes as data_routes
from management.workspace.data import run_files, service, store
from management.workspace.data.jobs import DataJobs, jobs_of
from management.workspace.record import study_reads
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    PROJECTS,
    intake_of,
    records,
    settle,
    study,
    workspace,
)
from tests.integration.workspace.test_workspace_data import table
from tests.integration.workspace.test_workspace_multi_outcome import two_outcomes


async def _fresh(harness: Harness, client):
    """A researcher, a data Workspace not yet opened, and the intake of an uploaded table."""
    # as the server does at its start: the tests' one connection cannot seed beside a job
    await seed_on_start(harness.factory, harness.app.state)
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None  # the platform's own tools
    harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model
    ws = await workspace(client, s)
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=table(), filename="bank.csv"
    )
    assert uploaded.status_code == 201, uploaded.text
    dataset = uploaded.json()["data"]
    return s, ws, dataset, await intake_of(client, s, dataset)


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

        async def beside(app_state, db, workspace):
            assert await asyncio.to_thread(begun.wait, 30)
            sees = await may_see(app_state, db, workspace)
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


async def test_the_researcher_chooses_the_data_and_the_core_works_up_to_the_phase(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, _, version_id = await _fresh(harness, client)
        s.model.extend([[assistant_message("The survey is done.")]])
        made = await client.post(
            _runs(s, ws),
            json={"title": "Prepare the data of Bank", "purpose": "predict y",
                  "inputs": [{"dataset_version_id": version_id, "role": "primary"}],
                  "aim": "explore", "outcome": "y", "until": "survey"},
            headers=s.headers,
        )  # fmt: skip
        assert made.status_code == 201, made.text
        run = made.json()["data"]
        work = run["work"]
        assert work["opened"] and work["checks_job_id"] and work["turn_id"] and work["session_id"]
        assert run["plan"] == {"until": "survey", "aim": "explore", "outcome": "y"}
        (primary,) = run["datasets"]
        assert (primary["version_id"], primary["role"], primary["kind"]) == (
            version_id, "primary", "intake")  # fmt: skip
        await _done(harness)
        rows = await records(harness, ws["id"])
        # the Run opened first, the Workspace opened inside it, then the checks ran
        kinds = [r.kind for r in rows]
        started = kinds.index("run.started")
        assert started < next(i for i, r in enumerate(rows) if r.object_kind == "recipe")
        assert any(r.kind == "job.finished" and r.payload.get("job") == "checks" for r in rows)
        # the agent was asked by code, and its first call already saw what the checks found
        first = s.model.calls[0]
        assert 'up to the phase "survey"' in first.system_instructions
        assert "Work left in this phase" in first.system_instructions
        assert 'Run #001 "Prepare the data of Bank" starts' in str(first.input)
        (listed,) = (await client.get(_runs(s, ws))).json()["data"]
        assert listed["status"] == "running" and listed["plan"]["until"] == "survey"
        finished = await client.post(
            f"{_runs(s, ws)}/{run['id']}/finish", json={"status": "completed"}, headers=s.headers
        )
        assert finished.status_code == 200, finished.text
        # a later Run of the same research line: no data to choose, no checks again, the same
        # session goes on
        s.model.extend([[assistant_message("Diagnosed.")]])
        later = await client.post(
            _runs(s, ws), json={"title": "Diagnose", "until": "diagnose"}, headers=s.headers
        )
        assert later.status_code == 201, later.text
        again = later.json()["data"]
        assert again["work"]["checks_job_id"] is None and not again["work"]["opened"]
        assert again["work"]["session_id"] == work["session_id"]
        assert again["datasets"][0]["version_id"] == version_id
        assert again["datasets"][0]["revision"]["number"] >= 1
        await _done(harness)
        assert 'up to the phase "diagnose"' in s.model.calls[-1].system_instructions


async def test_the_contract_is_checked_before_any_run_opens(harness: Harness):
    async with harness.client() as client:
        s, ws, dataset, version_id = await _fresh(harness, client)
        primary = {"dataset_version_id": version_id, "role": "primary"}

        async def refused(body: dict, status: int, code: str, where=ws) -> None:
            answer = await client.post(_runs(s, where), json={"title": "x", **body},
                                       headers=s.headers)  # fmt: skip
            assert answer.status_code == status and code in answer.text, answer.text

        await refused({"inputs": [primary]}, 422, "AIM_REQUIRED")
        await refused({"until": "survey"}, 422, "INPUT_REQUIRED")
        await refused({"inputs": [primary], "aim": "explore", "until": "lunch"}, 422,
                      "UNKNOWN_PHASE")  # fmt: skip
        await refused({"inputs": [primary, primary], "aim": "explore"}, 422, "ONE_PRIMARY")
        raws = await client.get(
            f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/versions",
            params={"kind": "raw"},
        )
        (raw,) = raws.json()["data"]
        await refused({"inputs": [{"dataset_version_id": raw["id"]}], "aim": "explore"}, 409,
                      "VERSION_NOT_OPENABLE")  # fmt: skip
        question = await workspace(client, s, kind="question", name="Hypotheses")
        await refused({"inputs": [primary], "aim": "explore"}, 422, "NOT_A_DATA_WORKSPACE",
                      where=question)  # fmt: skip
        assert (await client.get(_runs(s, ws))).json()["data"] == []
        # opened on one version, the research line takes no other
        opened = await client.post(
            _runs(s, ws),
            json={"title": "Open", "inputs": [primary], "aim": "explore"},
            headers=s.headers,
        )
        assert opened.status_code == 201, opened.text
        await _done(harness)
        await client.post(f"{_runs(s, ws)}/{opened.json()['data']['id']}/finish",
                          json={"status": "completed"}, headers=s.headers)  # fmt: skip
        other = await upload_dataset(
            client,
            s.session,
            s.project["id"],
            name="Other",
            content=two_outcomes(),
            filename="other.csv",
        )
        other_id = await intake_of(client, s, other.json()["data"])
        await refused({"inputs": [{"dataset_version_id": other_id}]}, 409,
                      "INPUT_NOT_IN_WORKSPACE")  # fmt: skip
        assert len((await client.get(_runs(s, ws))).json()["data"]) == 1


async def test_a_run_whose_work_cannot_start_ends_failed_with_the_reason(
    harness: Harness, monkeypatch
):
    async with harness.client() as client:
        s, ws, _, version_id = await _fresh(harness, client)

        async def unreadable(*_, **__):
            raise APIError(409, "PARENT_UNREADABLE", "The parent table cannot be read")

        monkeypatch.setattr(run_files, "submit_checks", unreadable)
        made = await client.post(
            _runs(s, ws),
            json={"title": "Begin", "inputs": [{"dataset_version_id": version_id}],
                  "aim": "explore", "until": "survey"},
            headers=s.headers,
        )  # fmt: skip
        assert made.status_code == 409 and "PARENT_UNREADABLE" in made.text
        (failed,) = (await client.get(_runs(s, ws))).json()["data"]
        assert failed["status"] == "failed" and failed["reason"].startswith("PARENT_UNREADABLE")
        assert not s.model.calls  # no agent turn began
        # nothing is left open: the next Run starts
        monkeypatch.undo()
        s.model.extend([[assistant_message("ok")]])
        retried = await client.post(
            _runs(s, ws), json={"title": "Try again", "until": "intake"}, headers=s.headers
        )
        assert retried.status_code == 201, retried.text
        assert retried.json()["data"]["work"]["checks_job_id"]
        await _done(harness)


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
