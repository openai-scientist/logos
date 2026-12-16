"""What code would start by itself, held for the researcher in guided mode (``agent.mode``).

In guided mode no work starts unless the researcher says so: running a locked plan, reading its
results, asking the assistant, an independent review, the assistant's repair of a dry run. Each
such step is recorded once as ``workspace.ready`` (its ``key`` and what it would do), and the
researcher's go-on (``take``) starts it; in the other modes it starts at once, as before. A
step's key is ``<starter>`` or ``<starter>:<argument>``; the starter says what it starts."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from functools import cache
from uuid import UUID

from sqlalchemy import select

from management.core.errors import APIError
from management.workspace.configuration import mode_of
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes

READY = "workspace.ready"
TAKEN = "workspace.continued"

#: ``start(app_state, workspace_id, user_id, argument)``
Starter = Callable[..., Awaitable[None]]


@cache
def starters() -> dict[str, Starter]:
    """Every step a Workspace may hold, by the name its keys begin with."""
    from management.workspace.data.phase_hooks import start_critique
    from management.workspace.design.run import start_dry_run_fix
    from management.workspace.execution.initiative import take_step
    from management.workspace.question.phase_hooks import start_review

    return {
        "execution": take_step,
        "question.review": start_review,
        "data.critique": start_critique,
        "design.fix_dry_run": start_dry_run_fix,
    }


async def guided(app_state, workspace_id: UUID) -> bool:
    async with study_reads(app_state, workspace_id) as db:
        return await mode_of(db, await db.get(Workspace, workspace_id)) == "guided"


async def _pending(db, workspace_id: UUID) -> dict[str, str]:
    """The steps held and not yet taken: key to what each would do."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind.in_((READY, TAKEN)))
        .order_by(StudyRecord.seq.asc())
    )
    held: dict[str, str] = {}
    for row in rows:
        key = str(row.payload.get("key"))
        if row.kind == READY:
            held[key] = str(row.payload.get("summary"))
        else:
            held.pop(key, None)
    return held


async def pending(app_state, workspace_id: UUID) -> dict[str, str]:
    async with study_reads(app_state, workspace_id) as db:
        return await _pending(db, workspace_id)


async def hold(app_state, workspace_id: UUID, key: str, text: str) -> None:
    """Say once what code would start now, and start nothing: the researcher says when."""
    if key.split(":", 1)[0] not in starters():
        raise ValueError(f"no starter for {key}")
    async with study_writes(app_state, workspace_id) as db:
        if key in await _pending(db, workspace_id):
            return
        await append_record(
            db, workspace_id, kind=READY, actor_kind="platform", actor_user_id=None,
            payload={"key": key, "summary": f"Ready, waiting for you to go on: {text}"},
        )  # fmt: skip


async def take(app_state, workspace_id: UUID, user_id: UUID, key: str) -> None:
    """The researcher's go-on: start the step held under ``key``."""
    async with study_writes(app_state, workspace_id) as db:
        held = await _pending(db, workspace_id)
        if key not in held:
            raise APIError(
                409, "NOTHING_READY", f"No step waits under {key}: waiting are {sorted(held)}"
            )
        await append_record(
            db, workspace_id, kind=TAKEN, actor_kind="user", actor_user_id=user_id,
            payload={"key": key, "summary": f"You went on: {held[key].split(': ', 1)[-1]}"},
        )  # fmt: skip
    name, _, argument = key.partition(":")
    await starters()[name](app_state, workspace_id, user_id, argument)
