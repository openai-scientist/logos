from uuid import uuid4

import pytest
from sqlalchemy import select

from management.workspace import session_scope
from management.workspace.execution import initiative
from management.workspace.models import AgentSession
from management.workspace.question import critic
from management.workspace.run_scope import requested_run


@pytest.mark.asyncio
async def test_sessions_filter_by_selected_run(monkeypatch):
    async def selected(_db, _workspace):
        return "run-a"

    monkeypatch.setattr(session_scope, "selected_run_id", selected)
    query = await session_scope.current_sessions(None, uuid4(), select(AgentSession))
    compiled = query.compile()
    assert "agent_sessions.run_id" in str(compiled)
    assert "run-a" in compiled.params.values()


@pytest.mark.asyncio
async def test_execution_background_steps_are_independent(monkeypatch):
    import asyncio

    workspace, user = uuid4(), uuid4()
    entered = []
    release = asyncio.Event()

    async def step(_app, _workspace, _user, *, asked):
        entered.append(requested_run.get()[1])
        await release.wait()

    monkeypatch.setattr(initiative, "_step", step)
    try:
        for run in ("a", "b"):
            token = requested_run.set((workspace, run))
            try:
                initiative.go_on(None, workspace, user)
            finally:
                requested_run.reset(token)
        await asyncio.sleep(0)
        assert set(entered) == {"a", "b"}
    finally:
        release.set()
        await asyncio.gather(*list(initiative.tasks))


def test_question_review_keys_are_per_run():
    workspace = uuid4()
    keys = []
    for run in ("a", "b"):
        token = requested_run.set((workspace, run))
        try:
            keys.append(critic._ahead_key(workspace))
        finally:
            requested_run.reset(token)
    assert keys == [(workspace, "a"), (workspace, "b")]
