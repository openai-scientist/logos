"""One current table: when Data publishes a corrected version, the plans not locked yet read it by
themselves. The researcher approved the correction in Data and nobody is asked again; the version
read before stays on the record. A locked plan keeps the version it was locked on."""

import logging
from uuid import UUID

from sqlalchemy import select

from management.core.errors import APIError
from management.workspace.design import aggregates, facts, service
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import Actor, study_reads, study_writes
from management.workspace.run_scope import requested_run

logger = logging.getLogger(__name__)


async def _busy(db, workspace_id: UUID) -> set[str]:
    """The designs a session bound to one of them works on: they move once its turn ends."""
    return set(await db.scalars(
        select(AgentSession.design_id).where(
            AgentSession.workspace_id == workspace_id, AgentSession.design_id.is_not(None),
            AgentSession.status != "idle",
        )
    ))  # fmt: skip


async def _behind(db, workspace: Workspace) -> list:
    busy = await _busy(db, workspace.id)
    return [
        d for d in await service.designs_of(db, workspace.id)
        if d.status in service.EDITABLE and d.status != service.LOCKED
        and d.object_id not in busy
        and d.data.publication_id is not None and await facts.data_stale(db, d)
    ]  # fmt: skip


async def follow(app_state, workspace_id: UUID, user_id: UUID) -> list[str]:
    """Move each open plan of the Workspace to the version Data published in place of the one it
    reads; a plan that cannot move (other sealed rows) goes on with its own. The ids moved."""
    moved = []
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        behind = await _behind(db, workspace)
    for found in behind:
        try:
            async with study_reads(app_state, workspace_id) as db:
                data = await facts.newer_publication(app_state, db, workspace.project_id, found)
                changed = await facts.outcome_change(app_state, db, found.data, data)
        except (APIError, facts.ParentUnreadable) as error:
            logger.info("a plan stays on its data: %s", type(error).__name__)
            continue
        async with study_writes(app_state, workspace_id) as db:
            await db.get(Workspace, workspace_id, with_for_update=True)
            now = [d for d in await _behind(db, workspace) if d.object_id == found.object_id]
            if not now or now[0].data.publication_id != found.data.publication_id:
                continue
            await service.refreshed(db, workspace, now[0], data, user_id, "platform", changed)
        async with study_writes(app_state, workspace_id) as db:
            (design,) = [
                d for d in await service.designs_of(db, workspace_id)
                if d.object_id == found.object_id
            ]  # fmt: skip
            await aggregates.ensure(app_state, db, workspace, design, Actor("user", user_id, None))
        moved.append(found.object_id)
    return moved


async def data_published(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """What Design does once Data published: its open plans follow, and the assistant goes on."""
    from management.workspace.design import initiative
    from management.workspace.runs import runs_of

    async with study_reads(app_state, workspace_id) as db:
        going = [r.id for r in await runs_of(db, workspace_id) if r.finished is None]
    for run_id in going:  # a plan is its Run's: what moves it is written there
        token = requested_run.set((workspace_id, run_id))
        try:
            if await follow(app_state, workspace_id, user_id):
                initiative.turn_ended(app_state, workspace_id, user_id)
        finally:
            requested_run.reset(token)
