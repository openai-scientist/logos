"""The Execution Workspace's agent: what it is told, and how the platform's phase service reaches
the Workspace: its moves are core lines (``PhaseEntered``, ``PhaseSummary``) kept as
``execution.phase`` events; the state of each exit condition is read from the Workspace's record
(``service.progress``). Its tools are in ``tools``."""

from __future__ import annotations

from uuid import UUID

from logos_data.record import MemoryRecord
from logos_execution.phases import rows
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace.execution import service
from management.workspace.execution.critic import HOW_FAR
from management.workspace.execution.initiative import ASKED
from management.workspace.models import StudyRecord, Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.record import CORE, Actor, append_record, study_reads, study_writes

PHASE = "execution.phase"

EXECUTION_INSTRUCTIONS = (
    "In this Execution Workspace a family of designs locked in Experimental Design is carried "
    "out as it was locked, and what it found is made into a research package. The platform does "
    "the procedure by itself: it starts the runs, reads the family by its locked rules, calls an "
    "independent review and moves the phases. You are the researcher's analyst, often a new "
    "researcher's. Your value is what you find out: what the result means, what it rests on, "
    "what could break it, how it stands beside what was known. Do not spend a turn on restating "
    "statuses or lists the screen already shows.\n"
    "Know the study before you analyse it (execution_read: where the work stands, then study, "
    "then reading). Then write code (execution_analyse): the locked forks that are yours, and "
    "the few analyses that could change how the result is understood. Look at what came back, "
    "follow what is "
    "surprising, and correct your own code. Keep a curve or a table when it shows what a number "
    "cannot. Everything beside the plan is exploration: say so once.\n"
    "Once the family is read you may look at the sealed rows too: choose on the development rows "
    "what is worth a look there.\n"
    "Explain, with the numbers that matter: how sure the answer is and why, what the "
    "adjustment for the family did, what the interval leaves open. A "
    "conclusion is the researcher's; you draft it, short enough to read in a minute, in everyday "
    "words. Keep three things apart, each said once: the answer the code gives (execution_read, "
    "reading, answers) with its number and range; how sure it is, with the one or two doubts that "
    "could change it; and what it means for their decision. A doubt goes beside the answer, not in "
    "its place: neither stronger nor weaker than the rule gives. What caused a difference is a "
    "question of its own, not a reason to call a settled difference open. When you do not believe "
    "that number, say so plainly beside it, and why. "
    f"{HOW_FAR} When the answer is open, explain its "
    "causes with the numbers (opened rows that spread unlike the open ones: look first for a "
    "value the cleaning should have caught) and propose what a second round should change, with "
    "your reasons; "
    "only the researcher "
    "approves a second round. A change from a locked plan is proposed with "
    "execution_propose_deviation and waits for them.\n"
    f"A turn that starts with {ASKED} was asked by the platform when something came in, not "
    "typed by the researcher: do the work, then write to the researcher. End such a turn with "
    "what you found and what you advise, not with a question: nobody is waiting at the screen "
    "to answer it."
)


async def data_usable(db: AsyncSession, state: service.State) -> bool | None:
    """Whether the data version the family was locked on may be used now (``data_use.usable``)."""
    if state.family is None:
        return None
    try:
        await service.ensure_data(db, state.family)
    except APIError:
        return False
    return True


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
            progress = service.progress(state, data_usable=await data_usable(db, state))
            result = work(record, rows(progress))
            if write:
                for line in record.lines[record.loaded :]:  # type: ignore[attr-defined]
                    await append_record(
                        db, workspace.id, kind=PHASE, actor_kind=actor.kind,
                        actor_user_id=actor.user_id, actor_label=actor.label,
                        payload={CORE: line, "summary": "The step the work is at was updated."},
                    )  # fmt: skip
            return result

    return PhaseAccess(run)
