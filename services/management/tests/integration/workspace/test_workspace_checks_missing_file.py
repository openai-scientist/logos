"""A raw version whose file is gone from storage: what needs the file is refused with a reason,
not a 500."""

from uuid import UUID

from management.datasets.models import DatasetVersion
from tests.helpers.harness import Harness
from tests.integration.workspace.test_workspace_load_flow import _loaded


async def test_what_needs_the_deleted_file_of_a_version_is_refused_with_why(harness: Harness):
    async with harness.client() as client:
        s, _ws, base, version_id = await _loaded(harness, client)
        async with harness.factory() as db:
            key = (await db.get(DatasetVersion, UUID(version_id))).storage_key
        await harness.app.state.file_store.delete(key)
        checks = await client.post(
            f"{base}/checks",
            json={"dataset_version_id": version_id, "outcome": "y"},
            headers=s.headers,
        )
        schema = await client.get(f"{base}/schema?dataset_version_id={version_id}")
        # the kept record of a Workspace (``store.Projections``) answers without the file; a
        # record that has to be built again, as after a restart, needs it
        harness.app.state.workspace_projections.held.clear()
        progress = await client.get(f"{base}/progress")
        params = await client.get(f"{base}/params")
    for answer in (checks, schema, progress, params):
        assert answer.status_code == 409, answer.text
        assert answer.json()["error"]["code"] == "DATASET_FILE_MISSING"
