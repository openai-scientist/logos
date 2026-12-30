"""Data runs bind one saved collection and check its combined table."""

import io
from types import SimpleNamespace
from uuid import UUID

import pandas as pd

from management.datasets.models import DatasetVersion
from management.workspace.data.tables import workspace_table
from management.workspace.run_scope import requested_run
from tests.helpers.projects import create_project
from tests.integration.workspace.helpers import workspace
from tests.integration.workspace.test_workspace_run_contract import _done, _fresh, _runs


async def test_collection_run_uses_saved_combination(harness):
    async with harness.client() as client:
        s, ws, dataset, other_version = await _fresh(harness, client)
        versions = f"/api/v1/projects/{s.project['id']}/datasets/{dataset['id']}/versions"
        upload = await client.post(
            versions + "/package",
            headers=s.headers,
            files=[
                ("files", ("main.csv", b"id,x\n1,10\n2,20\n")),
                ("files", ("stack.csv", b"id,x\n3,30\n")),
                ("files", ("lookup.csv", b"id,label\n1,a\n2,b\n3,c\n")),
            ],
        )
        assert upload.status_code == 201, upload.text
        version = upload.json()["data"]["id"]
        url = f"{versions}/{version}"
        body = {
            "title": "Collection",
            "inputs": [{"dataset_version_id": version}],
            "aim": "explore",
        }
        before = await client.post(_runs(s, ws) + "/preview", json=body, headers=s.headers)
        assert before.status_code in (409, 422), before.text
        foreign_project = await create_project(client, s.session)
        foreign = SimpleNamespace(
            base=f"/api/v1/projects/{foreign_project['id']}/workspaces", headers=s.headers
        )
        foreign_ws = await workspace(client, foreign)
        refused = await client.post(
            _runs(foreign, foreign_ws) + "/preview", json=body, headers=s.headers
        )
        assert refused.status_code == 404, refused.text
        config = await client.patch(
            url + "/package",
            headers=s.headers,
            json={
                "resources": [
                    {"name": "main", "role": "primary", "position": 0},
                    {"name": "stack", "role": "stack", "position": 1},
                    {"name": "lookup", "role": "lookup", "key": "id", "position": 2},
                ]
            },
        )
        assert config.status_code == 200, config.text
        descriptor = config.json()["data"]["descriptor"]
        resources = {item["name"]: item for item in descriptor["resources"]}
        for name in ("main", "stack"):
            keys = resources[name]["schema"]["foreignKeys"]
            assert any(
                key["fields"] == "id" and key["reference"]["resource"] == "lookup" for key in keys
            )
        preview = await client.post(_runs(s, ws) + "/preview", json=body, headers=s.headers)
        assert preview.status_code == 200, preview.text
        assert preview.json()["data"]["combination"]["rows"] == 3
        for inputs in (
            [],
            [body["inputs"][0], {"dataset_version_id": other_version}],
            [{"dataset_version_id": version, "key": "id"}],
            [{"dataset_version_id": version, "role": "lookup"}],
        ):
            denied = await client.post(
                _runs(s, ws), json={**body, "inputs": inputs}, headers=s.headers
            )
            assert denied.status_code == 422, denied.text
        started = await client.post(_runs(s, ws), json=body, headers=s.headers)
        assert started.status_code == 201, started.text
        run = started.json()["data"]
        replacement = {
            "resources": [
                {"name": "main", "role": "primary", "position": 0},
                {"name": "stack", "role": "aside", "position": 1},
                {"name": "lookup", "role": "aside", "position": 2},
            ]
        }
        locked = await client.patch(url + "/package", headers=s.headers, json=replacement)
        assert locked.status_code == 409 and "PACKAGE_IN_USE" in locked.text, locked.text
        await _done(harness)
        data_url = f"{s.base}/{ws['id']}/data"
        params = {"run_id": run["id"]}
        job = await client.get(f"{data_url}/jobs/{run['work']['checks_job_id']}", params=params)
        assert job.json()["data"]["status"] == "finished", job.text
        assert job.json()["data"]["result"]["rows"] == 3
        preview = await client.get(data_url + "/preview", params=params)
        assert preview.status_code == 200, preview.text
        sample = preview.json()["data"]
        assert sample["version_id"] == version
        assert [row[sample["columns"].index("label")] for row in sample["rows"]] == ["a", "b", "c"]
        for payload in (
            {"dataset_version_id": other_version},
            {"dataset_version_id": version, "resource_name": "main"},
        ):
            denied = await client.post(
                data_url + "/checks", params=params, json=payload, headers=s.headers
            )
            assert denied.status_code in (409, 422), denied.text
        schema = await client.get(data_url + "/schema", params={"dataset_version_id": version})
        assert schema.status_code == 200 and schema.json()["data"]["rows"] == 3, schema.text
        legacy_schema = await client.get(
            data_url + "/schema",
            params={
                "dataset_version_id": version,
                "resource_name": "main",
            },
        )
        assert legacy_schema.status_code == 200 and legacy_schema.json()["data"]["rows"] == 2
        token = requested_run.set((UUID(ws["id"]), run["id"]))
        try:
            async with harness.factory() as db:
                selected = await db.get(DatasetVersion, UUID(version))
                table = await workspace_table(harness.app.state, db, UUID(ws["id"]), selected)
                frame = pd.read_parquet(io.BytesIO(table))
                assert frame["x"].tolist() == [10, 20, 30]
                assert frame["label"].tolist() == ["a", "b", "c"]
        finally:
            requested_run.reset(token)
        finished = await client.post(
            f"{_runs(s, ws)}/{run['id']}/finish",
            json={"status": "stopped", "reason": "done"},
            headers=s.headers,
        )
        assert finished.status_code == 200, finished.text
        locked = await client.patch(url + "/package", headers=s.headers, json=replacement)
        assert locked.status_code == 409 and "PACKAGE_IN_USE" in locked.text, locked.text
        schema = await client.get(data_url + "/schema", params={"dataset_version_id": version})
        assert schema.status_code == 200 and schema.json()["data"]["rows"] == 3, schema.text
        deferred = await client.post(
            _runs(s, ws), json={**body, "defer_checks": True}, headers=s.headers
        )
        assert deferred.status_code == 201, deferred.text
        assert deferred.json()["data"]["work"]["checks_job_id"] is None
