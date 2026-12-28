"""What code counts of the work a researcher may say they expect of a question Run, and the
agent's own word on why a Run ends with less."""

from __future__ import annotations

from logos_agent import Refused, Result, ToolSpec, tool
from logos_question import review
from logos_question.objects import ProposedSources, Question, SearchRun
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration.catalogue import CATALOGUE
from management.workspace import configuration
from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.runs import open_run


async def counted(db: AsyncSession, workspace: Workspace) -> dict[str, int]:
    """By setting: the questions opened (one reworded counts once), the kept studies read in full,
    and the searches made for contrary evidence."""
    record = await store.load(db, workspace)
    proposals = list(record.items(ProposedSources))
    # a search whose papers wait for the researcher's approval was made too; once approved it is
    # logged again, on its proposal
    proposed = {p.id for p in proposals}
    searches = [
        *proposals,
        *(s for s in record.items(SearchRun) if not proposed & set(s.based_on)),
    ]
    questions = {q.id: q for q in record.items(Question)}  # type: ignore[attr-defined]
    kept = {i for i, status in review.statuses(record).items() if status == "included"}
    return {
        "question.directions": sum(
            not questions.keys() & set(q.based_on) for q in questions.values()
        ),
        "question.full_texts": len(kept & set(review.full_texts(record))),
        "question.counterevidence": sum(
            s.trace.get("purpose") == "counterevidence"  # type: ignore[attr-defined]
            for s in searches
        ),
    }


def toolkit(context) -> list[ToolSpec]:
    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Say why a Run did less than expected",
    )
    async def explain_expectation(setting: str, reason: str) -> Result:
        """Say why this Run ends below an amount of work the researcher expected: ``setting`` as
        the Run's instructions name it, and the ``reason`` from the study itself (what the
        literature or the data did not hold, what a further step would not have changed). Code
        counts what was done; the latest reason stands."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            run = await open_run(db, context.workspace_id)
            values = ((run.data.get("configuration") or {}) if run else {}).get("values") or {}
            wanted = configuration.asked(values)
            if setting not in wanted:
                raise Refused(f"the researcher named no such amount; they named {sorted(wanted)}")
            if not reason.strip():
                raise Refused("give the reason")
            done = (await counted(db, workspace))[setting]
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db, context.workspace_id, kind=configuration.EXPLAINED,
                payload={
                    "summary": f"{CATALOGUE[setting].title}: {done} of {wanted[setting]} "
                    f"expected. {reason.strip()}",
                    "setting": setting, "reason": reason.strip(),
                },
                actor_kind="agent", actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )  # fmt: skip
        return Result({"setting": setting, "expected": wanted[setting], "done": done})

    return [explain_expectation]
