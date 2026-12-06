"""Engine commands as an operator sees them, and the two ways out of a create nobody confirmed.

A stage whose create was sent but never confirmed shows here with how long it has waited. Past
the retry limit it needs intervention: the operator sends it again with the same command id, or
concludes, with evidence and a reason, that the engine never received it (the stage then fails
and its hold ends). Ids, kinds, states and times only: no project content.
"""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_platform_admin
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, ensure_recent_auth, require_active_csrf
from management.db.session import get_db
from management.research.models import EngineCommand, StageRun
from management.research.orchestrator import conclude_unconfirmed_create

router = APIRouter(prefix="/admin/engine-commands", tags=["monitoring"])


class CommandItem(BaseModel):
    id: str
    kind: str
    engine_key: str
    state: str
    attempts: int
    outcome_code: str | None
    stage_run_id: str | None
    run_id: str | None
    stage_key: str | None
    #: Set while the stage's create waits for the engine to confirm it.
    create_unconfirmed_since: datetime | None
    #: Set once that wait passed the retry limit: an operator retries or concludes it.
    intervention_since: datetime | None
    first_sent_at: datetime
    last_sent_at: datetime


def _item(command: EngineCommand, stage: StageRun | None) -> CommandItem:
    return CommandItem(
        id=command.id,
        kind=command.kind,
        engine_key=command.engine_key,
        state=command.state,
        attempts=command.attempts,
        outcome_code=command.outcome_code,
        stage_run_id=str(command.stage_run_id) if command.stage_run_id else None,
        run_id=str(stage.research_run_id) if stage else None,
        stage_key=stage.stage_key if stage else None,
        create_unconfirmed_since=stage.create_unconfirmed_since if stage else None,
        intervention_since=stage.intervention_since if stage else None,
        first_sent_at=command.first_sent_at,
        last_sent_at=command.last_sent_at,
    )


@router.get("", response_model=ApiResponse[list[CommandItem]])
async def open_commands(
    limit: int = Query(100, ge=1, le=500),
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[CommandItem]]:
    """Commands not settled yet (sent, or outcome unknown), oldest first."""
    rows = await db.execute(
        select(EngineCommand, StageRun)
        .outerjoin(StageRun, StageRun.id == EngineCommand.stage_run_id)
        .where(EngineCommand.settled_at.is_(None))
        .order_by(EngineCommand.first_sent_at)
        .limit(limit)
    )
    return ok([_item(command, stage) for command, stage in rows.all()])


class Conclusion(BaseModel):
    #: What shows the engine never received the command (its run list, its log line, a ticket).
    evidence: str = Field(default="", max_length=4000)
    reason: str = Field(default="", max_length=1000)


async def _waiting_create(db, command_id: str) -> tuple[EngineCommand, StageRun]:
    command = await db.get(EngineCommand, command_id, with_for_update=True)
    if command is None:
        raise APIError(404, "NOT_FOUND", "Engine command was not found")
    stage = await db.get(StageRun, command.stage_run_id) if command.stage_run_id else None
    if (
        command.kind != "create"
        or command.settled_at is not None
        or stage is None
        or stage.engine_run_id is not None
        or stage.intervention_since is None
    ):
        raise APIError(
            409,
            "INVALID_STATE",
            "Only a create that needs intervention can be retried or concluded",
            reason="M06.NOT_NEEDS_INTERVENTION",
        )
    return command, stage


@router.post(
    "/{command_id}/retry",
    response_model=ApiResponse[CommandItem],
    dependencies=[Depends(require_active_csrf)],
)
async def retry_command(
    command_id: str,
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[CommandItem]:
    """Send the create again with the same command id: the retry window opens again."""
    command, stage = await _waiting_create(db, command_id)
    stage = await db.get(StageRun, stage.id, with_for_update=True)
    stage.intervention_since, stage.create_unconfirmed_since = None, datetime.now(UTC)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="engine_command.retried",
        resource_type="engine_command",
        resource_id=command.id,
        details={"stage_run_id": str(stage.id), "attempts": command.attempts},
    )
    await db.flush()
    return ok(_item(command, stage))


@router.post(
    "/{command_id}/conclude",
    response_model=ApiResponse[CommandItem],
    dependencies=[Depends(require_active_csrf)],
)
async def conclude_command(
    command_id: str,
    body: Conclusion,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[CommandItem]:
    """Conclude that the engine never received the create: the stage fails with the evidence
    named and its hold ends. Needs a sign-in or a fresh code from the last few minutes."""
    ensure_recent_auth(request, principal)
    command, stage = await _waiting_create(db, command_id)
    if len(body.evidence.strip()) < 10 or len(body.reason.strip()) < 3:
        # A hold is released only with evidence that the run never started.
        raise APIError(
            409,
            "INVALID_STATE",
            "Name the evidence that the engine never received it, and a reason",
            reason="M06.EVIDENCE_REQUIRED",
        )
    await conclude_unconfirmed_create(
        db, request.app.state, stage.id, evidence=body.evidence, reason=body.reason
    )
    command.state, command.outcome_code = "rejected", "concluded_not_received"
    command.settled_at = datetime.now(UTC)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="engine_command.concluded",
        resource_type="engine_command",
        resource_id=command.id,
        details={"stage_run_id": str(stage.id), "evidence": body.evidence, "reason": body.reason},
    )
    await db.flush()
    return ok(_item(command, await db.get(StageRun, stage.id)))
