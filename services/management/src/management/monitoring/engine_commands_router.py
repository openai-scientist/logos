"""Engine commands as an operator sees them: what was sent to an engine and is not settled yet.

A stage whose create was sent but never confirmed shows here with how long it has waited, so an
operator sees an engine that stopped answering before the stage is marked lost. Ids, kinds, states
and times only: no project content.
"""

from datetime import datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_platform_admin
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal
from management.db.session import get_db
from management.research.models import EngineCommand, StageRun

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
    first_sent_at: datetime
    last_sent_at: datetime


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
    return ok(
        [
            CommandItem(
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
                first_sent_at=command.first_sent_at,
                last_sent_at=command.last_sent_at,
            )
            for command, stage in rows.all()
        ]
    )
