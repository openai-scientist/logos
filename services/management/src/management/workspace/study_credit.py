"""One credit is one whole study, from its question to its paper.

It is taken when a Question Run starts. Design, Execution, Writing and every rerun of theirs are
paid with it. Only a completed Run hands on, so a question that failed or was stopped leaves its
credit to the next one."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.billing.models import StudyCredit
from management.billing.settings import load_billing
from management.billing.wallet import ensure_credit, take
from management.workspace.models import StudyRecord, Workspace

#: Work that comes before the question: free, for a project that can still ask one.
BEFORE_THE_QUESTION = ("data", "explore")


async def pay_for_study(
    db: AsyncSession,
    workspace: Workspace,
    run_id: str,
    *,
    first: bool,
    user_id: UUID | None,
    title: str | None,
) -> None:
    """What opening Run ``run_id`` costs, in its transaction: 409 ``PROJECT_CREDITS_SPENT`` when
    the project has nothing left. ``first``: the Workspace had no Run before; going on with one
    that did is never refused."""
    before = workspace.kind in BEFORE_THE_QUESTION and first
    if not (before or workspace.kind == "question") or not (await load_billing(db)).enabled:
        return
    unused = await _unused(db, workspace.project_id)
    if before:
        if unused is None:
            await ensure_credit(db, workspace.project_id)
    elif unused is not None:
        unused.run_id = run_id
    else:
        await take(db, workspace.project_id, run_id, user_id, name=title or workspace.name)


async def _unused(db: AsyncSession, project_id: UUID) -> StudyCredit | None:
    """A credit whose Question Run ended without a question to hand on."""
    held = await db.scalars(
        select(StudyCredit)
        .where(StudyCredit.project_id == project_id)
        .order_by(StudyCredit.created_at, StudyCredit.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    by_run = {credit.run_id: credit for credit in held}
    if not by_run:
        return None
    ended = await db.execute(
        select(StudyRecord.object_id, StudyRecord.status)
        .where(StudyRecord.kind == "run.finished", StudyRecord.object_id.in_(by_run))
        .execution_options(include_all_runs=True)
    )
    status = {str(run): end for run, end in ended}
    return next(
        (c for run, c in by_run.items() if status.get(run, "completed") != "completed"), None
    )
