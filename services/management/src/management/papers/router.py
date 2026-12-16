"""Routes for project paper indexing and status."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.infra.file_store import FileStore, get_file_store
from management.papers import profiles, service
from management.papers.client import papers_enabled
from management.papers.models import PaperIndex, PaperProfile
from management.papers.service import PaperItem, PapersListResponse
from management.projects.models import DocumentClassification

router = APIRouter(prefix="/projects/{project_id}/papers", tags=["project papers"])

PAPER_ERRORS = {
    403: {"model": ErrorResponse, "description": "Project Manager or Researcher role is required"},
    404: {"model": ErrorResponse, "description": "The project, file, or paper was not found"},
    409: {
        "model": ErrorResponse,
        "description": "Unsupported file kind, already indexed, legal hold, or archived project",
    },
    503: {"model": ErrorResponse, "description": "Paper indexing is not enabled (PAPERS_OFF)"},
}


class IndexPaperIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_file_id: UUID
    title: str | None = Field(default=None, max_length=500)
    doi: str | None = Field(default=None, max_length=255)


@router.get(
    "",
    response_model=ApiResponse[PapersListResponse],
    summary="List indexed papers for the project",
    description=(
        "Any project member can read. When the paper service is not configured, answers 200 "
        "with enabled=false and an empty items list."
    ),
    responses={404: PAPER_ERRORS[404]},
)
async def list_project_papers(
    project_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[PapersListResponse]:
    await require_project_access(db, principal, project_id)
    if not papers_enabled(request.app.state.settings):
        return ok(PapersListResponse(enabled=False, items=[]))
    items = await service.list_papers(db, project_id)
    return ok(PapersListResponse(enabled=True, items=items))


@router.post(
    "",
    status_code=202,
    response_model=ApiResponse[PaperItem],
    summary="Index a project file as a searchable paper",
    description="Project Manager or Researcher only. CSV, TSV and XLSX are limited to 5 MiB.",
    responses=PAPER_ERRORS,
)
async def index_project_paper(
    project_id: UUID,
    body: IndexPaperIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[PaperItem]:
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    item = await service.index_paper(
        request.app.state,
        db,
        store,
        project_id,
        body.project_file_id,
        principal.user.id,
        title=body.title,
        doi=body.doi,
        request_id=getattr(request.state, "request_id", None),
    )
    return ok(item, "Paper indexing started")


@router.post(
    "/{paper_id}/reindex",
    status_code=202,
    response_model=ApiResponse[PaperItem],
    summary="Re-upload and re-parse an indexed paper",
    description="Project Manager or Researcher only.",
    responses=PAPER_ERRORS,
)
async def reindex_project_paper(
    project_id: UUID,
    paper_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[PaperItem]:
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    item = await service.reindex_paper(
        request.app.state,
        db,
        store,
        project_id,
        paper_id,
        principal.user.id,
        request_id=getattr(request.state, "request_id", None),
    )
    return ok(item, "Paper reindexing started")


@router.delete(
    "/{paper_id}",
    response_model=ApiResponse[None],
    summary="Remove a paper from the index (keeps the project file)",
    description="Project Manager or Researcher only.",
    responses=PAPER_ERRORS,
)
async def delete_project_paper(
    project_id: UUID,
    paper_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[None]:
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    await service.remove_paper(
        request.app.state,
        db,
        project_id,
        paper_id,
        principal.user.id,
        request_id=getattr(request.state, "request_id", None),
    )
    return ok(None, "Paper removed from index")


@router.get("/{paper_id}/profile", response_model=ApiResponse[dict])
async def get_profile(
    project_id: UUID,
    paper_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await require_project_access(db, principal, project_id)
    _, file = await service.find_paper(db, project_id, paper_id)
    decision = await db.get(DocumentClassification, file.id)
    if decision is None or decision.confirmed_type != "paper":
        raise APIError(404, "NOT_FOUND", "Paper profile was not found")
    profile = await db.get(PaperProfile, file.id)
    if profile is None:
        raise APIError(404, "NOT_FOUND", "Paper profile was not found")
    return ok(profiles.item(profile))


@router.patch("/{paper_id}/profile", response_model=ApiResponse[dict])
async def update_profile(
    project_id: UUID,
    paper_id: UUID,
    body: profiles.ProfilePatch,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    _, file = await service.find_paper(db, project_id, paper_id)
    decision = await db.get(DocumentClassification, file.id)
    if decision is None or decision.confirmed_type != "paper":
        raise APIError(404, "NOT_FOUND", "Paper profile was not found")
    index = await db.scalar(
        select(PaperIndex).where(PaperIndex.project_file_id == file.id).with_for_update()
    )
    profile = await db.get(PaperProfile, file.id)
    if profile is None:
        raise APIError(404, "NOT_FOUND", "Paper profile was not found")
    try:
        profile.profile = profiles.apply_patch(profile.profile, body).model_dump()
    except ValidationError as exc:
        raise APIError(422, "VALIDATION_ERROR", "Invalid paper profile") from exc
    profile.edited_by = principal.user.id
    if index is not None:
        index.profile_error = None
    if db.bind.dialect.name == "postgresql":
        await db.execute(
            text("DELETE FROM papers.profile_vectors WHERE file_id=:file_id"), {"file_id": file.id}
        )
    await db.flush()
    await db.commit()
    try:
        await profiles.embed(
            request.app.state, project_id, file.id, file.sha256, profile.profile.get("summary", "")
        )
    except Exception:  # noqa: BLE001 - the edited profile remains saved without its vector
        if index is not None:
            index.profile_error = "Profile summary embedding is unavailable"
            await db.commit()
    return ok(profiles.item(profile))
