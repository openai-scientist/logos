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
    "conclusion is the researcher's; you draft it. Start it with the answer the code gives "
    "(execution_read, reading, answers), in the terms of their decision: what the numbers say to "
    "do, how sure that is, and what would change it. When you do not believe that number, say so "
    "plainly beside it, and why. Never claim a higher level or a stronger answer than the rule "
    "gives. An assumption nobody "
    "could "
    "check (where the values came from, whether a draw the source tells of was kept) stands "
    "beside the answer, with how far it could move it when an analysis can tell. Where every "
    "analysis of it answers alike, or nothing speaks against it, it does not take the answer back, "
    "nor turn what the numbers say to do into waiting. Where one answers otherwise, give each "
    "answer with the assumption it rests on, and what to look up before they act. Blank outcomes "
    "leave an answer open only as far as they could be what would change it: the reading says "
    "what they would have to average beside what the known ones do (if_blanks_differ, where it "
    "can be computed), so give "
    "that, never a value you chose for them alone, and say what the known ones make of it. "
    "A cost they "
    "already counted in the smallest difference is no new reason to wait. Groups that somebody "
    "chose leave the answer resting on what nobody recorded: give the answer as far as this file "
    "can say, and the likeliest such reason. Where the reading gives that doubt a size (cause: how "
    "far such a thing would have to move the difference, beside how far the columns held equal "
    "moved it), let the size, not that somebody chose, say how far to rely on it: where they moved "
    "it by more than that, a like reason could undo the answer, so say so; where they say little "
    "of the outcome they are a poor measure of it. When the answer is open, explain its "
    "causes with the numbers (opened rows that spread unlike the open ones: look first for a "
    "value the cleaning should have caught) and propose what a second round should change, with "
    "your reasons; "
    "only the researcher "
    "approves a second round. A change from a locked plan is proposed with "
    "execution_propose_deviation and waits for them.\n"
    f"A turn that starts with {ASKED} was asked by the platform when something came in, not "
    "typed by the researcher: do the work, then write to the researcher."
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
