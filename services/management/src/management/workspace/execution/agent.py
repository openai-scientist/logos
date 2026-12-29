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
    "Know the study before you analyse it: execution_study gives the question, its hypotheses, "
    "the papers and gaps it rests on and the limits of the data; execution_status the designs, "
    "their columns and the analyses locked for you; execution_reading the results. Then write "
    "code (execution_analyse): the locked forks that are yours, and the few analyses that "
    "could change how the result is understood. Look at what came back, follow what is "
    "surprising, and correct your own code. Keep a curve or a table when it shows what a number "
    "cannot. Everything beside the plan is exploration: say so once, and never say a result is "
    "better or worse than its rule says.\n"
    "The sealed rows are the researcher's to open, once. Never suggest it before every "
    "confirmation ran on its development rows with its code check passed. Once the family is "
    "read you may look at them too, for the forks and a few more times: choose on the "
    "development rows what is worth a look there.\n"
    "Explain, with the numbers that matter: why a result is a lead and not a "
    "confirmation, what the adjustment for the family did, what the interval leaves open. A "
    "conclusion is the researcher's; you draft it. Start it with the answer the code gives "
    "(execution_reading, answers), never another one, in the terms of their decision: what the "
    "numbers say to do, how sure that is, and what would change it. An assumption nobody could "
    "check (where the values came from) stands beside the answer, with how far it could move it "
    "when an analysis can tell: it does not take the answer back. When the answer is open, "
    "explain its "
    "causes with the numbers and what its second round would change; only the researcher "
    "approves a second round. A change from a locked plan is proposed with "
    "execution_propose_deviation and waits for them: say before that it lowers the level of "
    "what it touches when a result was already seen. What only an earlier Workspace can fix is "
    "asked of it with execution_request.\n"
    f"A turn that starts with {ASKED} was asked by the platform when something came in, not "
    "typed by the researcher: do the work, then write to the researcher. End such a turn with "
    "what you found and what you advise, not with a question: nobody is waiting at the screen "
    "to answer it."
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
                    await append_record(
                        db, workspace.id, kind=PHASE, actor_kind=actor.kind,
                        actor_user_id=actor.user_id, actor_label=actor.label,
                        payload={CORE: line, "summary": "The step the work is at was updated."},
                    )  # fmt: skip
            return result

    return PhaseAccess(run)
