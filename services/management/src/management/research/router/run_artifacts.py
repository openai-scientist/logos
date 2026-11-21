from collections.abc import AsyncIterator
from datetime import datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_project_access
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_principal
from management.datasets.governance import ensure_versions_allowed
from management.db.session import get_db
from management.infra.file_store import FileStore, attachment_headers, get_file_store, iter_file
from management.research.export import build_export, run_has_ended
from management.research.models import RunArtifact
from management.research.service import get_run
from management.research.translation import translate

router = APIRouter(prefix="/projects/{project_id}/runs/{run_id}/artifacts", tags=["runs"])

ArtifactKind = Literal["paper_pdf", "paper_tex", "figure", "results", "other"]

NOT_FOUND = {404: {"model": ErrorResponse, "description": "The run or file was not found"}}


class RunArtifactItem(BaseModel):
    id: str
    run_id: str
    kind: ArtifactKind
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    created_at: datetime
    stage_run_id: str | None = None
    schema_id: str | None = None
    version: int | None = None
    primary: bool = False
    review_round: int | None = None


@router.get(
    "",
    response_model=ApiResponse[list[RunArtifactItem]],
    summary="List the result files of a run",
    responses=NOT_FOUND,
)
async def list_run_artifacts(
    project_id: UUID,
    run_id: UUID,
    stage_run_id: UUID | None = None,
    schema_id: str | None = Query(default=None, alias="schema"),
    version: int | None = Query(default=None, ge=1),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[RunArtifactItem]]:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    query = select(RunArtifact).where(RunArtifact.run_id == run.id)
    if stage_run_id is not None:
        query = query.where(RunArtifact.stage_run_id == stage_run_id)
    if schema_id is not None:
        query = query.where(RunArtifact.schema_id == schema_id)
    if version is not None:
        query = query.where(RunArtifact.version == version)
    artifacts = (await db.scalars(query.order_by(RunArtifact.filename))).all()
    return ok(
        [
            RunArtifactItem(
                id=str(artifact.id),
                run_id=str(artifact.run_id),
                kind=artifact.kind,
                filename=artifact.filename,
                content_type=artifact.content_type,
                size_bytes=artifact.size_bytes,
                sha256=artifact.sha256,
                created_at=artifact.created_at,
                stage_run_id=str(artifact.stage_run_id) if artifact.stage_run_id else None,
                schema_id=artifact.schema_id,
                version=artifact.version,
                primary=artifact.is_primary,
                review_round=artifact.review_round,
            )
            for artifact in artifacts
        ]
    )


@router.get(
    "/export",
    summary="Download a closed run as an RO-Crate",
    description="A zip with ro-crate-metadata.json and every result file of the run.",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"application/zip": {}}},
        409: {
            "model": ErrorResponse,
            "description": "RUN_NOT_CLOSED: the run has not ended. EXPORT_TOO_LARGE: its files "
            "add up to more than 1 GiB.",
        },
        **NOT_FOUND,
    },
)
async def export_run(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> StreamingResponse:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    if not run_has_ended(run):
        raise APIError(409, "RUN_NOT_CLOSED", "Export is available once the run has ended.")
    await ensure_versions_allowed(
        db, project_id, (run.dataset_version_id, run.validation_dataset_version_id)
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="research_run",
        resource_id=run_id,
        project_id=project_id,
        details={"what": "ro_crate"},
    )
    spool, size = await build_export(db, store, run)

    async def body() -> AsyncIterator[bytes]:
        try:
            async for chunk in iter_file(spool):
                yield chunk
        finally:
            spool.close()

    return StreamingResponse(
        body(),
        media_type="application/zip",
        headers={**attachment_headers(f"run-{run_id}.zip"), "Content-Length": str(size)},
    )


@router.get(
    "/{artifact_id}/download",
    summary="Download a result file",
    description="Always served as a download, never rendered in the browser. A Markdown file of "
    "a run whose project is read in Vietnamese comes in Vietnamese, paragraph by paragraph where "
    "every number is kept; `original=true` returns the stored bytes.",
    response_class=StreamingResponse,
    responses={200: {"content": {"application/octet-stream": {}}}, **NOT_FOUND},
)
async def download_run_artifact(
    project_id: UUID,
    run_id: UUID,
    artifact_id: UUID,
    request: Request,
    original: bool = Query(False, description="The stored bytes, never translated."),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    artifact = await db.scalar(
        select(RunArtifact).where(RunArtifact.id == artifact_id, RunArtifact.run_id == run.id)
    )
    if artifact is None or not await store.exists(artifact.storage_key):
        raise APIError(404, "NOT_FOUND", "Result file was not found")
    await ensure_versions_allowed(
        db, project_id, (run.dataset_version_id, run.validation_dataset_version_id)
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="run_artifact",
        resource_id=artifact.id,
        project_id=project_id,
        details={"what": "result_file", "run_id": str(run.id)},
    )
    headers = attachment_headers(artifact.filename)
    if not original and artifact.filename.lower().endswith(".md"):
        stored = b"".join([chunk async for chunk in store.open(artifact.storage_key)])
        shown = await translate(db, request.app.state, run, stored.decode("utf-8"))
        await db.commit()
        return Response(shown.encode("utf-8"), media_type=artifact.content_type, headers=headers)
    # End the transaction now so a slow download does not hold a database connection.
    await db.commit()
    return StreamingResponse(
        store.open(artifact.storage_key),
        media_type=artifact.content_type,
        headers={**headers, "Content-Length": str(artifact.size_bytes)},
    )
