from uuid import UUID, uuid4

from management.workspace.record import append_record, study_writes
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.integration.workspace.helpers import study, workspace


async def test_run_selection_follows_authentication_and_workspace_access(harness: Harness):
    async with harness.client() as owner, harness.client() as stranger, harness.client() as guest:
        researcher = await study(harness, owner)
        target = await workspace(owner, researcher)
        workspace_id = UUID(target["id"])
        run_ids = [str(uuid4()), str(uuid4())]
        async with study_writes(harness.app.state, workspace_id) as db:
            for number, run_id in enumerate(run_ids, 1):
                await append_record(
                    db, workspace_id, kind="run.started", object_id=run_id,
                    object_kind="workspace.run", version=1, status="running",
                    payload={"data": {"number": number}}, actor_kind="user", actor_user_id=None,
                )

        await login(harness, stranger, uid="outsider", email="outsider@example.com")
        base = f"{researcher.base}/{workspace_id}"
        for suffix in ("", "?run_id=foreign", "?run_id="):
            response = await guest.get(f"{base}/sessions{suffix}")
            assert response.status_code == 401, response.text
            response = await stranger.get(f"{base}/sessions{suffix}")
            assert response.status_code == 404, response.text

        response = await owner.get(f"{base}/sessions")
        assert response.status_code == 409 and "RUN_ID_REQUIRED" in response.text
        response = await owner.get(f"{base}/sessions?run_id=foreign")
        assert response.status_code == 409 and "RUN_MISMATCH" in response.text
        assert (await owner.get(f"{base}/sessions?run_id={run_ids[0]}")).status_code == 200
        assert (await owner.get(f"{base}/sessions")).status_code == 409
        response = await owner.post(f"{base}/sessions", json={"role": "assistant"})
        assert response.status_code == 403 and "ORIGIN_NOT_ALLOWED" in response.text
        assert (await owner.get(f"{base}/runs")).status_code == 200
        response = await owner.get(f"{base}/data/schema?dataset_version_id={uuid4()}")
        assert response.status_code == 404, response.text
