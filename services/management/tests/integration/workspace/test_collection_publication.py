"""A configured Collection remains one input through publication and historical reads."""

from uuid import UUID

from logos_dataset.layers import frame_sha256
from logos_dataset.rebuild import table_from_bytes

from management.datasets.models import DatasetVersion
from management.workspace.data.store import projections_of
from management.workspace.data.tables import cache_of, parent_table
from tests.helpers.projects import PROJECTS
from tests.integration.workspace.helpers import verify
from tests.integration.workspace.test_workspace_multi_outcome import two_outcomes
from tests.integration.workspace.test_workspace_run_contract import _done, _fresh, _runs


async def test_collection_start_checks_publish_and_historical_read(harness):
    async with harness.client() as client:
        study, workspace, dataset, _ = await _fresh(harness, client)
        versions = f"{PROJECTS}/{study.project['id']}/datasets/{dataset['id']}/versions"
        uploaded = await client.post(
            f"{versions}/package",
            headers=study.headers,
            files=[
                ("files", ("main.csv", two_outcomes(), "text/csv")),
                (
                    "files",
                    (
                        "regions.csv",
                        b"city,region\nhanoi,north\nhue,central\ndanang,central\n",
                        "text/csv",
                    ),
                ),
                ("files", ("notes.csv", b"unused\nx\n", "text/csv")),
            ],
        )
        assert uploaded.status_code == 201, uploaded.text
        collection = uploaded.json()["data"]["id"]
        configured = await client.patch(
            f"{versions}/{collection}/package",
            headers=study.headers,
            json={
                "resources": [
                    {"name": "main", "role": "primary", "position": 0},
                    {"name": "regions", "role": "lookup", "key": "city", "position": 1},
                    {"name": "notes", "role": "aside", "position": 2},
                ]
            },
        )
        assert configured.status_code == 200, configured.text
        started = await client.post(
            _runs(study, workspace),
            headers=study.headers,
            json={
                "title": "Collection",
                "inputs": [{"dataset_version_id": collection}],
                "aim": "explore",
                "outcome": "y",
            },
        )
        assert started.status_code == 201, started.text
        run = started.json()["data"]
        assert len(run["datasets"]) == 1
        assert run["datasets"][0]["version_id"] == collection
        assert run["datasets"][0]["role"] == "primary"
        refused_edit = await client.patch(
            f"{versions}/{collection}/package", headers=study.headers, json={"resources": []}
        )
        assert refused_edit.status_code == 409 and "PACKAGE_IN_USE" in refused_edit.text
        base = f"{study.base}/{workspace['id']}/data"
        params = {"run_id": run["id"]}
        await _done(harness)
        checks = await client.get(f"{base}/jobs/{run['work']['checks_job_id']}", params=params)
        assert checks.status_code == 200, checks.text
        assert checks.json()["data"]["status"] == "finished", checks.text
        assert checks.json()["data"]["result"]["rows"] == 400
        result = await verify(harness, client, study, base)
        assert result is not None
        published = await client.post(
            f"{base}/revisions/1/publish", params=params, headers=study.headers
        )
        assert published.status_code == 201, published.text
        output = published.json()["data"]
        async with harness.factory() as db:
            parent = await db.get(DatasetVersion, UUID(collection))
            child = await db.get(DatasetVersion, UUID(output["id"]))
            assert child.parent_version_id == parent.id
            frame = table_from_bytes(await parent_table(db, harness.app.state.file_store, child))
            assert len(frame) == 400
            assert frame_sha256(frame) == child.output_sha256
            assert set(frame["region"]) == {"north", "central"}
            assert "unused" not in frame.columns
            assert child.source_details["workspace_id"] == workspace["id"]
        finished = await client.post(
            f"{_runs(study, workspace)}/{run['id']}/finish",
            json={"status": "completed"},
            headers=study.headers,
        )
        assert finished.status_code == 200, finished.text
        projections_of(harness.app.state).drop(UUID(workspace["id"]))
        cache_of(harness.app.state).facts.clear()
        progress = await client.get(f"{base}/progress", params=params)
        assert progress.status_code == 200, progress.text
        historical = await client.get(f"{base}/jobs/{run['work']['checks_job_id']}", params=params)
        assert historical.status_code == 200, historical.text
        assert historical.json()["data"]["result"]["rows"] == 400
        detail = await client.get(f"{_runs(study, workspace)}/{run['id']}")
        assert detail.status_code == 200, detail.text
        assert detail.json()["data"]["status"] == "completed"
        assert detail.json()["data"]["datasets"][0]["version_id"] == collection
