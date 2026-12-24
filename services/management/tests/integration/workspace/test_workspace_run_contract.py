"""Starting a Run by its contract: the researcher chooses the data, the aim and how far the core
goes; the Platform opens the Run naming that data, opens the Workspace on it, queues the check
suite and starts the agent on the phases up to the one chosen. Nothing is typed to the agent."""

from __future__ import annotations

from agents.testing import assistant_message
from logos_agent import Role

from management.core.errors import APIError
from management.workspace import runs_routes
from management.workspace.data.jobs import jobs_of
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
        assert run["plan"] == {"until": "survey", "aim": "explore", "outcome": "y",
                               "fresh_data": True, "combination": {"layout": "file",
                               "package_sha256": None, "rows": 400}}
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
        # A later run explicitly selects its version and starts fresh work.
        s.model.extend([[assistant_message("Diagnosed.")]])
        later = await client.post(
            _runs(s, ws), json={"title": "Diagnose", "until": "diagnose",
                                "inputs": [{"dataset_version_id": version_id}], "aim": "explore"},
            headers=s.headers,
        )
        assert later.status_code == 201, later.text
        again = later.json()["data"]
        assert again["work"]["checks_job_id"] and again["work"]["opened"]
        assert again["datasets"][0]["version_id"] == version_id
        await _done(harness)
        assert 'up to the phase "diagnose"' in s.model.calls[-1].system_instructions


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
        progress = await client.get(f"{data}/progress", params=params)
        phases = progress.json()["data"]["phases"]
        assert next(p for p in phases if p["key"] == "intake")["sealed"]


async def test_the_contract_is_checked_before_any_run_opens(harness: Harness):
    async with harness.client() as client:
        s, ws, dataset, version_id = await _fresh(harness, client)
        primary = {"dataset_version_id": version_id, "role": "primary"}

        async def refused(body: dict, status: int, code: str, where=ws) -> None:
            answer = await client.post(_runs(s, where), json={"title": "x", **body},
                                       headers=s.headers)  # fmt: skip
            assert answer.status_code == status and code in answer.text, answer.text

        await refused({"inputs": [primary]}, 422, "AIM_REQUIRED")
        await refused({"until": "survey"}, 422, "ONE_PRIMARY")
        await refused({"inputs": [primary], "aim": "explore", "until": "lunch"}, 422,
                      "UNKNOWN_PHASE")  # fmt: skip
        await refused({"inputs": [primary, primary], "aim": "explore"}, 422, "VALIDATION_ERROR")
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
        # Every explicit selection requires an aim, including a later run.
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
        await refused({"inputs": [{"dataset_version_id": other_id}]}, 422,
                      "AIM_REQUIRED")  # fmt: skip
        assert len((await client.get(_runs(s, ws))).json()["data"]) == 1


async def test_fresh_data_runs_isolate_recipes_and_repeated_core_ids(harness: Harness):
    async with harness.client() as client:
        s, ws, _, version_id = await _fresh(harness, client)
        other = await upload_dataset(
            client, s.session, s.project["id"], name="Other", content=two_outcomes(),
            filename="other.csv",
        )
        assert other.status_code == 201, other.text
        other_id = await intake_of(client, s, other.json()["data"])
        made_runs = []
        for chosen in (version_id, version_id, other_id):
            body = {"title": "Prepare", "inputs": [{"dataset_version_id": chosen}],
                    "aim": "explore"}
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
                json={"status": "stopped", "reason": "Selection complete"}, headers=s.headers,
            )
            assert ended.status_code == 200, ended.text
            made_runs.append((made, ended.json()["data"]))
        rows = await records(harness, ws["id"])
        recipe_ids = []
        core_ids = []
        for made, ended in made_runs:
            own = [r for r in rows if made["seq"]["from"] < r.seq < ended["seq"]["to"]]
            recipe_ids.append(next(r.object_id for r in own if r.object_kind == "recipe"))
            core_ids.append(next(r.object_id for r in own
                                 if r.object_kind == "data.datasetversion"))
            detail = (await client.get(f"{_runs(s, ws)}/{made['id']}")).json()["data"]
            assert detail["datasets"][0]["version_id"] == made["datasets"][0]["version_id"]
        assert len(set(recipe_ids)) == 3
        assert core_ids[0] != core_ids[1]


async def test_a_run_whose_work_cannot_start_ends_failed_with_the_reason(
    harness: Harness, monkeypatch
):
    async with harness.client() as client:
        s, ws, _, version_id = await _fresh(harness, client)

        async def unreadable(*_, **__):
            raise APIError(409, "PARENT_UNREADABLE", "The parent table cannot be read")

        monkeypatch.setattr(runs_routes, "submit_checks", unreadable)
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
            _runs(s, ws), json={"title": "Try again", "until": "intake",
                                "inputs": [{"dataset_version_id": version_id}], "aim": "explore"},
            headers=s.headers
        )
        assert retried.status_code == 201, retried.text
        assert retried.json()["data"]["work"]["checks_job_id"]
        await _done(harness)
