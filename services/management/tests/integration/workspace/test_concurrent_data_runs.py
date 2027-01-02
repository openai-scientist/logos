"""Two active Data runs in one workspace retain independent inputs and work."""

from uuid import UUID

from management.workspace.record import hub_of
from tests.helpers.datasets import upload_dataset
from tests.integration.workspace.helpers import intake_of, open_stream, records
from tests.integration.workspace.test_workspace_multi_outcome import two_outcomes
from tests.integration.workspace.test_workspace_run_contract import _done, _fresh, _runs


async def test_concurrent_data_runs_keep_inputs_and_threads_isolated(harness):
    async with harness.client() as client:
        study, workspace, _, first_version = await _fresh(harness, client)
        lines = two_outcomes().splitlines()
        uploaded = await upload_dataset(
            client,
            study.session,
            study.project["id"],
            name="Other",
            content=b"\n".join([lines[0], *lines[1:301]]) + b"\n",
            filename="other.csv",
        )
        assert uploaded.status_code == 201, uploaded.text
        second_version = await intake_of(client, study, uploaded.json()["data"])
        base = f"{study.base}/{workspace['id']}/data"
        runs = []
        for version in (first_version, second_version):
            response = await client.post(
                _runs(study, workspace),
                json={
                    "title": "Data",
                    "inputs": [{"dataset_version_id": version}],
                    "aim": "explore",
                },
                headers=study.headers,
            )
            assert response.status_code == 201, response.text
            runs.append(response.json()["data"])
            await _done(harness)

        async def read(run, path):
            return await client.get(f"{base}/{path}", params={"run_id": run["id"]})

        threads = []
        for run in runs:
            response = await client.post(
                f"{base}/threads",
                params={"run_id": run["id"]},
                json={"title": run["id"]},
                headers=study.headers,
            )
            assert response.status_code == 201, response.text
            threads.append(response.json()["data"]["id"])
        for index, run in enumerate(runs):
            preview = await read(run, "preview")
            assert preview.status_code == 200, preview.text
            sample = preview.json()["data"]
            assert sample["version_id"] == (first_version, second_version)[index]
            assert len(sample["rows"]) == 40
            assert all(len(row) == len(sample["columns"]) for row in sample["rows"])
            response = await read(run, "threads")
            assert response.status_code == 200, response.text
            assert [item["id"] for item in response.json()["data"]] == [threads[index]]
            job = await read(run, f"jobs/{run['work']['checks_job_id']}")
            assert job.status_code == 200, job.text
            assert job.json()["data"]["status"] == "finished", job.text
            assert job.json()["data"]["result"]["rows"] == (400, 300)[index]
            other_job = await read(run, f"jobs/{runs[1 - index]['work']['checks_job_id']}")
            assert other_job.status_code == 404, other_job.text
            assert run["datasets"][0]["version_id"] == (first_version, second_version)[index]

        ambiguous = await client.get(f"{base}/threads")
        assert ambiguous.status_code == 409 and "RUN_ID_REQUIRED" in ambiguous.text
        foreign = await client.get(f"{base}/threads", params={"run_id": "foreign-run"})
        assert foreign.status_code == 409 and "RUN_MISMATCH" in foreign.text
        eda = await client.post(
            f"{base}/eda",
            params={"run_id": runs[0]["id"]},
            headers=study.headers,
        )
        assert eda.status_code == 202, eda.text
        await _done(harness)
        ended = await client.post(
            f"{_runs(study, workspace)}/{runs[0]['id']}/finish",
            json={"status": "stopped", "reason": "done"},
            headers=study.headers,
        )
        assert ended.status_code == 200, ended.text
        detail = f"{_runs(study, workspace)}/{runs[0]['id']}"
        before = (await client.get(detail)).json()["data"]
        # Opening the second run must not replay the first run's phase changes.
        events = f"{study.base}/{workspace['id']}/events?run_id={runs[1]['id']}"
        expected = [
            row.seq
            for row in await records(harness, workspace["id"])
            if row.run_id == runs[1]["id"]
        ]
        assert expected
        async with open_stream(harness, client, events) as (started, stream):
            assert started["status"] == 200
            for seq in expected:
                assert (await stream.record())[0] == seq
            assert (await stream.frame()).startswith("event: caught-up")
            hub = hub_of(harness.app.state)
            for run in runs:
                hub.publish(UUID(workspace["id"]), ("delta", {"text": run["id"]}, run["id"]))
            delta = await stream.frame()
            assert "event: delta" in delta and runs[1]["id"] in delta
        async with open_stream(harness, client, f"{events}&after={expected[-1]}") as (_, stream):
            assert (await stream.frame()).startswith("retry:")
            assert (await stream.frame()).startswith("event: caught-up")
        archived = await read(runs[0], "threads")
        assert archived.status_code == 200, archived.text
        assert [item["id"] for item in archived.json()["data"]] == [threads[0]]
        paths = (
            "progress",
            "preview",
            "dictionary",
            "findings",
            "handoff",
            "steps",
            "patterns",
            "features",
        )
        for path in paths:
            response = await read(runs[0], path)
            assert response.status_code == 200, (path, response.text)
        phases = await client.get(
            f"{study.base}/{workspace['id']}/phases", params={"run_id": runs[0]["id"]}
        )
        assert phases.status_code == 200, phases.text
        job = await read(runs[0], f"jobs/{runs[0]['work']['checks_job_id']}")
        assert job.json()["data"]["result"]["rows"] == 400
        saved = await read(runs[0], "eda")
        assert saved.status_code == 200 and saved.json()["data"], saved.text
        assert saved.json()["data"]["id"] == eda.json()["data"]["id"]
        assert (await read(runs[1], "eda")).json()["data"] is None
        assert (await client.get(detail)).json()["data"] == before
        stale = await client.post(
            f"{base}/threads",
            params={"run_id": runs[0]["id"]},
            json={"title": "must not be created"},
            headers=study.headers,
        )
        assert stale.status_code == 409 and "RUN_MISMATCH" in stale.text
        remaining = await read(runs[1], "threads")
        assert remaining.status_code == 200, remaining.text
        assert [item["id"] for item in remaining.json()["data"]] == [threads[1]]
        implicit = await client.get(f"{base}/threads")
        assert implicit.status_code == 200 and implicit.json()["data"] == remaining.json()["data"]
        continued = await client.post(
            f"{base}/threads",
            params={"run_id": runs[1]["id"]},
            json={"title": "continue"},
            headers=study.headers,
        )
        assert continued.status_code == 201, continued.text


async def test_completed_data_studio_replays_published_run(harness):
    from tests.integration.workspace.test_workspace_runs import _published_run

    async with harness.client() as client:
        study, workspace, _, run = await _published_run(harness, client)
        base = f"{study.base}/{workspace['id']}"
        params = {"run_id": run["id"]}
        detail = f"{base}/runs/{run['id']}"
        before = (await client.get(detail)).json()["data"]
        assert before["status"] == "completed"
        for path in ("data/progress", "data/dictionary", "data/findings", "data/handoff", "phases"):
            response = await client.get(f"{base}/{path}", params=params)
            assert response.status_code == 200, (path, response.text)
        refused = await client.post(f"{base}/data/eda", params=params, headers=study.headers)
        assert refused.status_code == 409 and "RUN_MISMATCH" in refused.text
        assert (await client.get(detail)).json()["data"] == before


async def test_preview_respects_seal_and_protected_columns(harness):
    from management.datasets.preview import REDACTED
    from tests.integration.workspace.test_workspace_runs import _published_run

    async with harness.client() as client:
        study, workspace, _, run = await _published_run(harness, client, sealed=True)
        path = f"{study.base}/{workspace['id']}/data/preview"
        response = await client.get(path, params={"run_id": run["id"]})
        assert response.status_code == 200, response.text
        sample = response.json()["data"]
        assert len(sample["rows"]) == 40
        for name in ("y", "y2"):
            index = sample["columns"].index(name)
            assert all(row[index] == REDACTED for row in sample["rows"])
        assert "no-store" in response.headers["cache-control"]
