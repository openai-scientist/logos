"""Checks on a raw version whose file is gone from storage are refused with a reason, not a 500."""

from uuid import UUID

from management.datasets.models import DatasetVersion
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study, workspace
from tests.integration.workspace.test_workspace_eda import table
from tests.integration.workspace.test_workspace_load_flow import _loaded


async def test_checks_on_a_missing_file_are_refused(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version_id = uploaded.json()["data"]["latest_version"]["id"]
        async with harness.factory() as db:
            version = await db.get(DatasetVersion, UUID(version_id))
            key = version.storage_key
        await harness.app.state.file_store.delete(key)
        answer = await client.post(
            f"{s.base}/{ws['id']}/data/checks",
            json={"dataset_version_id": version_id, "outcome": "y"},
            headers=s.headers,
        )
    assert answer.status_code == 409, answer.text
    assert answer.json()["error"]["code"] == "DATASET_FILE_MISSING"


async def test_progress_after_source_file_is_deleted(harness: Harness):
    async with harness.client() as client:
        _s, _ws, base, version_id = await _loaded(harness, client)
        async with harness.factory() as db:
            key = (await db.get(DatasetVersion, UUID(version_id))).storage_key
        await harness.app.state.file_store.delete(key)
        # the kept record of a Workspace (``store.Projections``) answers without the file; a
        # record that has to be built again, as after a restart, needs it
        harness.app.state.workspace_projections.held.clear()
        for path in ("progress", "params"):
            answer = await client.get(f"{base}/{path}")
            assert answer.status_code == 409, answer.text
            assert answer.json()["error"]["code"] == "DATASET_FILE_MISSING"
