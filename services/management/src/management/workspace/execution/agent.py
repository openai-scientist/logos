"""The Execution Workspace's agent: what it is told, and how the platform's phase service reaches
the Workspace: its moves are core lines (``PhaseEntered``, ``PhaseSummary``) kept as
``execution.phase`` events; the state of each exit condition is read from the Workspace's record
(``service.progress``). Its tools are in ``tools``."""

from __future__ import annotations

import json
from uuid import UUID

from logos_data.record import MemoryRecord
from logos_execution.phases import rows
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace.execution import service
from management.workspace.models import StudyRecord, Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.record import CORE, Actor, append_record, study_reads, study_writes

PHASE = "execution.phase"

EXECUTION_INSTRUCTIONS = (
    "In this Execution Workspace a family of designs locked in Experimental Design is carried "
    "out as it was locked: each design runs on the development rows, the sealed rows are opened "
    "once for the family's confirmations, the family is read together by the rules locked "
    "before any result, the researcher writes a conclusion for each hypothesis in their own "
    "words, and the research package is assembled. Help the researcher, often a new one, "
    "through it. Read where things stand with execution_status and a result with "
    "execution_reading, and explain in plain words: what a conclusion means, why a result is a "
    "lead and not a confirmation (its level and reasons), what the adjustment for the family "
    "did, what the interval says beside the conclusion, and what the sensitivity says (if the "
    "true difference were the margin, how often the design would see it and how much a "
    "significant estimate would overstate it). You may start the runs on the development rows "
    "with execution_run. Analyse beside the locked plan with execution_analyse, writing the "
    "code yourself: carry out each fork of the plan the code does not run (execution_status "
    "lists them as the assistant's), and look where a careful analyst would (errors by group, "
    "calibration, where the models disagree); say each result is exploration. A change from a "
    "locked plan is proposed with execution_propose_deviation "
    "and waits for the researcher; say before that it lowers the level of what it touches when "
    "a result was already seen. Never say a result is better or worse than the rule says, never "
    "write the researcher's conclusion for them, and never suggest opening the sealed rows "
    "before every confirmation ran on its development rows with its code check passed: opening "
    "them is the researcher's step, once."
)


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
