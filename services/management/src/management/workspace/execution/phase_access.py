"""How the platform's phase service reaches the Execution Workspace: its moves are core lines
(``PhaseEntered``, ``PhaseSummary``) kept as ``execution.phase`` events; the state of each exit
condition is read from the Workspace's record (``service.progress``)."""

from __future__ import annotations

import json
from uuid import UUID

from logos_data.record import MemoryRecord
from logos_execution_core.phases import rows
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace.execution import service
from management.workspace.models import StudyRecord, Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.record import CORE, Actor, append_record, study_reads, study_writes

PHASE = "execution.phase"


async def data_readable(db: AsyncSession, state: service.State) -> bool | None:
    """Whether the data version the family was locked on can still be read as it was: the
    publication is published, not withdrawn and has the same hash; a run that read it says so."""
    f = state.family
    if f is None:
        return None
    if any("result" in d for d in state.done.values()):
        return True
    publication = f.data.get("publication_id")
    if publication is None:
        return await db.get(Workspace, UUID(f.data["workspace_id"])) is not None
    from management.datasets.models import DatasetVersion as PlatformVersion

    version = await db.get(PlatformVersion, UUID(publication))
    return (
        version is not None
        and version.kind == "published"
        and version.status != "withdrawn"
        and version.sha256 == f.data["clean_sha256"]
    )


async def _record(db: AsyncSession, workspace_id: UUID) -> MemoryRecord:
    record = MemoryRecord()
    found = await db.scalars(
        select(StudyRecord.payload)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind == PHASE)
        .order_by(StudyRecord.seq)
    )
    record.extend([p[CORE] for p in found])
    record.loaded = len(record.lines)  # type: ignore[attr-defined]
    return record


def phase_access(app_state, workspace: Workspace, actor: Actor) -> PhaseAccess:
    async def run(work, *, write: bool):
        async with (study_writes if write else study_reads)(app_state, workspace.id) as db:
            if write:
                await db.get(Workspace, workspace.id, with_for_update=True)
            state = await service.state_of(db, workspace)
            record = await _record(db, workspace.id)
            progress = service.progress(state, data_readable=await data_readable(db, state))
            result = work(record, rows(progress))
            if write:
                for line in record.lines[record.loaded :]:  # type: ignore[attr-defined]
                    entry = json.loads(line)
                    await append_record(
                        db, workspace.id, kind=PHASE, actor_kind=actor.kind,
                        actor_user_id=actor.user_id, actor_label=actor.label,
                        payload={CORE: line, "summary": f"Phase: {entry['type']}"},
                    )  # fmt: skip
            return result

    return PhaseAccess(run)
