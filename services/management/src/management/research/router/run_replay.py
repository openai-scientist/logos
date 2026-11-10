from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.research.export import run_has_ended
from management.research.replay import queue_replays, replay_items, replay_sources
from management.research.schemas.replay import ReplayItem
from management.research.schemas.runs import RUN_ERRORS
from management.research.service import get_run

router = APIRouter(prefix="/projects/{project_id}/runs/{run_id}/replay", tags=["runs"])


@router.post(
    "",
    status_code=202,
    response_model=ApiResponse[list[ReplayItem]],
    summary="Run the analysis jobs of a run again and compare every number",
    description=(
        "Queues the stored request of the latest finished analysis job of each stage run again. "
        "A job that already has a replay waiting or running is not queued twice. Answers 409 "
        "NOTHING_TO_REPLAY when the run has no finished analysis job with computed results, and "
        "409 RUN_NOT_ENDED while the run is active."
    ),
    responses={
        **RUN_ERRORS,
        409: {
            "model": ErrorResponse,
            "description": "NOTHING_TO_REPLAY: no analysis job to replay. RUN_NOT_ENDED: the run "
            "is active. The project may also be archived.",
        },
    },
)
async def start_replay(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[ReplayItem]]:
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    run = await get_run(db, project_id, run_id, lock=True)
    if not run_has_ended(run):
        raise APIError(409, "RUN_NOT_ENDED", "Replay is available once the run has ended.")
    sources = await replay_sources(db, run.id)
    if not sources:
        raise APIError(409, "NOTHING_TO_REPLAY", "This run has no finished analysis job to replay.")
    await queue_replays(db, sources)
    await db.flush()
    return ok(await replay_items(db, run.id), "Replay queued")


@router.get(
    "",
    response_model=ApiResponse[list[ReplayItem]],
    summary="The replays of a run and whether every number came back the same",
    responses=RUN_ERRORS,
)
async def get_replays(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[ReplayItem]]:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    return ok(await replay_items(db, run.id))
