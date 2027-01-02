from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select

from management.workspace.models import StudyRecord
from management.workspace.record import append_record, study_writes
from management.workspace.request_scope import bind_workspace_run
from management.workspace.run_scope import requested_run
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
                    db,
                    workspace_id,
                    kind="run.started",
                    object_id=run_id,
                    object_kind="workspace.run",
                    version=1,
                    status="running",
                    payload={"data": {"number": number}},
                    actor_kind="user",
                    actor_user_id=None,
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


async def test_records_outside_a_run_are_read_with_none_while_runs_are_open(harness: Harness):
    async with harness.client() as owner, harness.client() as stranger, harness.client() as guest:
        researcher = await study(harness, owner)
        target = await workspace(owner, researcher, kind="design", name="Design")
        workspace_id = UUID(target["id"])
        design_id, run_id = str(uuid4()), str(uuid4())
        async with study_writes(harness.app.state, workspace_id) as db:
            await append_record(
                db,
                workspace_id,
                kind="design.assigned",
                payload={"question_key": "q:1", "assignee_user_id": str(uuid4()), "due": None},
                actor_kind="user",
                actor_user_id=None,
            )
            await append_record(
                db,
                workspace_id,
                kind="probe.outside",
                object_id=design_id,
                object_kind="probe",
                payload={},
                actor_kind="user",
                actor_user_id=None,
            )
        async with study_writes(harness.app.state, workspace_id) as db:
            await append_record(
                db,
                workspace_id,
                kind="run.started",
                object_id=run_id,
                object_kind="workspace.run",
                version=1,
                status="running",
                payload={"data": {"number": 1}},
                actor_kind="user",
                actor_user_id=None,
            )
        token = requested_run.set((workspace_id, run_id))
        try:
            async with study_writes(harness.app.state, workspace_id) as db:
                await append_record(
                    db,
                    workspace_id,
                    kind="probe.inside",
                    object_kind="probe",
                    payload={},
                    actor_kind="user",
                    actor_user_id=None,
                )
        finally:
            requested_run.reset(token)

        probe = APIRouter(dependencies=[Depends(bind_workspace_run)])

        @probe.get("/probe/{project_id}/workspaces/{workspace_id}/design/records")
        async def records(request: Request, workspace_id: UUID):
            async with request.app.state.session_factory() as db:
                rows = await db.scalars(
                    select(StudyRecord.kind).where(StudyRecord.workspace_id == workspace_id)
                )
                return sorted(rows)

        harness.app.include_router(probe)
        url = f"/probe/{researcher.project['id']}/workspaces/{workspace_id}/design/records"
        assert "probe.outside" in (await owner.get(f"{url}?run_id=none")).json()
        assert "probe.inside" not in (await owner.get(f"{url}?run_id=none")).json()
        inside = (await owner.get(url)).json()
        assert "probe.inside" in inside and "probe.outside" not in inside

        await login(harness, stranger, uid="outsider", email="outsider@example.com")
        assert (await guest.get(f"{url}?run_id=none")).status_code == 401
        assert (await stranger.get(f"{url}?run_id=none")).status_code == 404

        base = f"{researcher.base}/{workspace_id}"
        response = await owner.get(f"{base}/design/designs?run_id=none")
        assert response.status_code == 200, response.text
        response = await owner.post(
            f"{base}/design/designs/{design_id}/submit?run_id=none",
            headers=researcher.headers,
        )
        assert response.status_code == 409 and "RUN_MISMATCH" in response.text

        # an assignment is read whatever Runs are open
        response = await owner.get(f"{base}/design/assignments")
        assert [a["question_key"] for a in response.json()["data"]] == ["q:1"], response.text
        assert (await stranger.get(f"{base}/design/assignments")).status_code == 404
