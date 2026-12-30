"""A turn the service was stopped under is ended when the service starts again: its session was
left ``running``, which refused every message, could not be cancelled and kept the Run open."""

from uuid import UUID

import pytest
from sqlalchemy import select

from management.workspace import continuity
from management.workspace.models import AgentSession, StudyRecord
from management.workspace.record import append_record
from management.workspace.run_scope import requested_run
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study, workspace


@pytest.mark.parametrize(("state", "status"), [(None, "idle"), ("{}", "waiting_approval")])
async def test_a_turn_cut_by_a_restart_is_ended(harness: Harness, state, status):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        url = f"{s.base}/{ws['id']}/runs"
        started = await client.post(url, json={"title": "A"}, headers=s.headers)
        run = started.json()["data"]["id"]
        here = UUID(ws["id"])
        token = requested_run.set((here, run))
        try:
            async with harness.factory() as db:
                session = AgentSession(
                    workspace_id=here,
                    run_id=run,
                    role="assistant",
                    status="running",
                    turn_id="dead",
                    run_state=state,
                )
                db.add(session)
                await append_record(
                    db,
                    here,
                    kind="turn.started",
                    payload={"turn_id": "dead", "role": "assistant", "model": "m", "text": "go"},
                    actor_kind="agent",
                    actor_user_id=None,
                )
                await db.commit()
                session_id = session.id
        finally:
            requested_run.reset(token)

        assert await continuity.recover(harness.app.state) == 1
        assert await continuity.recover(harness.app.state) == 0  # a second start finds nothing

        async with harness.factory() as db:
            assert (await db.get(AgentSession, session_id)).status == status
            ends = (
                await db.scalars(select(StudyRecord).where(StudyRecord.kind == "turn.finished"))
            ).all()
        # a turn that waited for the researcher still waits: it did not end
        assert [(r.run_id, r.payload["turn_id"], r.payload["status"]) for r in ends] == (
            [(run, "dead", "interrupted")] if state is None else []
        )
        # the Run can be closed again, where it was RUN_BUSY, with a question nobody answered
        closed = await client.post(
            f"{url}/{run}/finish",
            json={"status": "stopped", "reason": "done"},
            headers=s.headers,
        )
        assert closed.status_code == 200, closed.text
        async with harness.factory() as db:
            ended = await db.get(AgentSession, session_id)
            assert (ended.status, ended.run_state) == ("idle", None)
            last = (
                await db.scalars(
                    select(StudyRecord)
                    .where(StudyRecord.kind == "turn.finished")
                    .order_by(StudyRecord.seq.desc())
                )
            ).first()
        assert (last.run_id, last.payload["turn_id"], last.payload["status"]) == (
            run,
            "dead",
            "interrupted" if state is None else "cancelled",
        )
