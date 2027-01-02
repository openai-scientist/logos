"""Delayed Data work cannot append to a Run after that Run has ended."""

import asyncio
import threading
from uuid import UUID, uuid4

from management.workspace.data import formulator, jobs
from management.workspace.record import Actor, append_record, study_writes
from tests.integration.workspace.helpers import records, study, workspace
from tests.integration.workspace.test_workspace_eda_gate import _checked_and_sealed
from tests.integration.workspace.test_workspace_formulator import (  # noqa: F401
    ANSWER,
    _explorer,
    _model,
)


async def _thread(client, s, base):
    made = await client.post(f"{base}/threads", json={}, headers=s.headers)
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def _event(harness, workspace_id, run_id, kind):
    async with study_writes(harness.app.state, UUID(workspace_id)) as db:
        await append_record(
            db,
            UUID(workspace_id),
            kind=kind,
            object_id=run_id,
            object_kind="workspace.run",
            version=1 if kind == "run.started" else 2,
            status="running" if kind == "run.started" else "completed",
            payload={"data": {"number": 1}},
            actor_kind="user",
            actor_user_id=None,
        )


async def test_job_finishing_after_run_does_not_append_completion(harness, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def delayed(_runner, _work, _record):
        entered.set()
        release.wait(timeout=10)
        return {"ok": True}

    monkeypatch.setattr(jobs, "_within", delayed)
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        run_id = str(uuid4())
        await _event(harness, ws["id"], run_id, "run.started")
        worker = jobs.jobs_of(harness.app.state)
        job_id = await worker.submit(
            harness.app.state, UUID(ws["id"]), "test", lambda _: None, Actor("user", None)
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            await _event(harness, ws["id"], run_id, "run.finished")
        finally:
            release.set()
            await worker.settle()
        events = [
            r.kind
            for r in await records(harness, ws["id"])
            if (r.payload or {}).get("job_id") == job_id
        ]
        assert events == ["job.queued"]


async def test_thread_answer_after_run_ends_is_not_saved(harness, monkeypatch):
    _explorer(harness, [], {**ANSWER, "dialog": [{"role": "user", "content": "turn 1"}]})
    async with harness.client() as client:
        s, ws, base = await _checked_and_sealed(harness, client)
        run_id = str(uuid4())
        await _event(harness, ws["id"], run_id, "run.started")
        thread = await _thread(client, s, base)
        real_ask = formulator.ask

        async def finish_during_ask(*args, **kwargs):
            answer = await real_ask(*args, **kwargs)
            await _event(harness, ws["id"], run_id, "run.finished")
            return answer

        monkeypatch.setattr(formulator, "ask", finish_during_ask)
        response = await client.post(
            f"{base}/threads/{thread['id']}/ask", json={"question": "q?"}, headers=s.headers
        )
        assert response.status_code == 409
        read = await client.get(f"{base}/threads/{thread['id']}", headers=s.headers)
        assert read.json()["data"]["steps"] == []
