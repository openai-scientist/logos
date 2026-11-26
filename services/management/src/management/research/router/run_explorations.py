from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.governance import ensure_versions_allowed
from management.db.session import get_db
from management.research.explorations import ask
from management.research.models import ExplorationNote
from management.research.pi.service import run_active
from management.research.schemas.runs import RUN_ERRORS
from management.research.service import get_run

router = APIRouter(
    prefix="/projects/{project_id}/runs/{run_id}/explorations", tags=["run explorations"]
)


class ExplorationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000, description="What to find in the data.")


class ExplorationOut(BaseModel):
    id: str
    run_id: str
    question: str
    status: str = Field(description='"ok", or "error" with a short `message`.')
    message: str | None
    code: str | None = Field(description="The code the explorer ran.")
    rows: list[dict[str, Any]] | None = Field(description="At most 200 result rows.")
    row_count: int | None = Field(description="The size of the whole result.")
    columns: list[str] | None
    chart: dict[str, Any] | None = Field(description="A chart suggestion.")
    refined_goal: dict[str, Any] | None
    split_digest: str = Field(description="The split whose exploration rows were read.")
    df_version: str | None
    created_by: str
    created_at: datetime
    label: str = Field(default="exploratory", description="Every number in a note is exploratory.")


def _out(note: ExplorationNote) -> ExplorationOut:
    return ExplorationOut(
        id=str(note.id),
        run_id=str(note.research_run_id),
        question=note.question,
        status=note.status,
        message=note.message,
        code=note.code,
        rows=note.rows,
        row_count=note.row_count,
        columns=note.columns,
        chart=note.chart,
        refined_goal=note.refined_goal,
        split_digest=note.split_digest,
        df_version=note.df_version,
        created_by=str(note.created_by),
        created_at=note.created_at,
    )


@router.post(
    "",
    response_model=ApiResponse[ExplorationOut],
    summary="Ask a question about the exploration rows of a run's table",
    description=(
        "Only the exploration rows of the run's split reach the explorer; confirmation and "
        "reserve rows never do. The answer is kept as a note, labelled exploratory. An explorer "
        "that fails or times out gives a note with `status` \"error\" and a short `message`, "
        "not a 500. Answers 503 EXPLORER_OFF when no explorer is configured, 409 "
        "SPLIT_NOT_DECIDED before the dataset stage is accepted, 409 DATASET_IS_LOCAL for a "
        "file that stays on the researcher's machine, and 409 RUN_FINISHED for an ended run."
    ),
    responses=RUN_ERRORS,
)
async def ask_exploration(
    project_id: UUID,
    run_id: UUID,
    body: ExplorationIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    run = await get_run(db, project_id, run_id)
    if not run_active(run):
        raise APIError(409, "RUN_FINISHED", "This run has already finished")
    await ensure_versions_allowed(
        db, project_id, (run.dataset_version_id, run.validation_dataset_version_id)
    )
    note = await ask(db, request.app.state, run, principal.user.id, body.question)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="run.exploration_asked",
        resource_type="run",
        resource_id=run_id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"note_id": str(note.id), "status": note.status, "split_digest": note.split_digest},
    )
    return ok(_out(note), "Exploration noted")


@router.get(
    "",
    response_model=ApiResponse[list[ExplorationOut]],
    summary="List the exploration notes of a run, newest first",
    responses=RUN_ERRORS,
)
async def list_explorations(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    notes = await db.scalars(
        select(ExplorationNote)
        .where(ExplorationNote.research_run_id == run.id)
        .order_by(ExplorationNote.created_at.desc())
    )
    return ok([_out(n) for n in notes.all()], "Explorations")
