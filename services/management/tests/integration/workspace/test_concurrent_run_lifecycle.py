"""Independent lifecycle and history for overlapping workspace runs."""

import asyncio
from uuid import UUID

import pytest

from management.workspace.models import AgentSession
from management.workspace.record import append_record
from management.workspace.run_scope import requested_run
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study, workspace


@pytest.mark.parametrize("kind", ["data", "question", "design", "execution"])
async def test_overlapping_runs_finish_independently(harness: Harness, kind: str):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind=kind)
        url = f"{s.base}/{ws['id']}/runs"
        selection = {}
        if kind == "data":
            from tests.helpers.datasets import upload_dataset
            from tests.integration.workspace.helpers import intake_of
            from tests.integration.workspace.test_workspace_data import table

            uploaded = await upload_dataset(client, s.session, s.project["id"],
                                            content=table(), filename="bank.csv")
            version = await intake_of(client, s, uploaded.json()["data"])
            selection = {"inputs": [{"dataset_version_id": version}], "aim": "explore",
                         "defer_checks": True}
        a, b = await asyncio.gather(
            client.post(url, json={"title": "A", **selection}, headers=s.headers),
            client.post(url, json={"title": "B", **selection}, headers=s.headers),
        )
        assert a.status_code == 201, a.text
        assert b.status_code == 201, b.text
        first, second = a.json()["data"], b.json()["data"]
        assert {first["number"], second["number"]} == {1, 2}
        assert first["id"] != second["id"]
        for run in (first, second):
            token = requested_run.set((UUID(ws["id"]), run["id"]))
            try:
                async with harness.factory() as db:
                    await append_record(
                        db, UUID(ws["id"]), kind="test.marker", payload={"summary": run["title"]},
                        actor_kind="user", actor_user_id=None,
                    )
                    if run is second:
                        db.add(AgentSession(workspace_id=UUID(ws["id"]), run_id=run["id"],
                                            role="assistant", status="running"))
                    await db.commit()
            finally:
                requested_run.reset(token)
        stopped = await client.post(
            f"{url}/{first['id']}/finish", json={"status": "stopped", "reason": "done"},
            headers=s.headers,
        )
        assert stopped.status_code == 200, stopped.text
        remaining = await client.get(f"{url}/{second['id']}")
        assert remaining.status_code == 200, remaining.text
        assert remaining.json()["data"]["status"] == "running"
        assert [row["payload"]["summary"] for row in remaining.json()["data"]["records"]
                if row["kind"] == "test.marker"] == ["B"]
        stopped = await client.post(
            f"{url}/{second['id']}/finish", json={"status": "stopped", "reason": "done"},
            headers=s.headers,
        )
        assert stopped.status_code == 409 and "RUN_BUSY" in stopped.text
        async with harness.factory() as db:
            from sqlalchemy import select

            session = await db.scalar(
                select(AgentSession).where(AgentSession.run_id == second["id"])
            )
            session.status = "idle"
            await db.commit()
        stopped = await client.post(
            f"{url}/{second['id']}/finish", json={"status": "stopped", "reason": "done"},
            headers=s.headers,
        )
        assert stopped.status_code == 200, stopped.text
        detail = await client.get(f"{url}/{first['id']}")
        assert [row["payload"]["summary"] for row in detail.json()["data"]["records"]
                if row["kind"] == "test.marker"] == ["A"]
        listed = await client.get(url)
        assert [item["status"] for item in listed.json()["data"]] == ["stopped", "stopped"]


@pytest.mark.parametrize("kind", ["data", "question", "design", "execution"])
async def test_implicit_run_is_rejected_without_writes(harness: Harness, kind: str):
    from management.core.errors import APIError
    from management.workspace import runs
    from management.workspace.models import Workspace

    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind=kind)
        async with harness.factory() as db:
            held = await db.get(Workspace, UUID(ws["id"]))
            before = held.last_seq
            with pytest.raises(APIError) as error:
                await runs.ensure_open(
                    db, harness.app.state, held, actor_user_id=None, title="turn"
                )
            assert error.value.code == "RUN_ID_REQUIRED"
            assert held.last_seq == before
            assert await runs.runs_of(db, held.id) == []
