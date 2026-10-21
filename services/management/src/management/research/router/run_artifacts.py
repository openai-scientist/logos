import json
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_principal
from management.db.session import get_db
from management.infra.file_store import FileStore, attachment_headers, get_file_store
from management.research.artifact_diff import json_changes, unified_text
from management.research.models import RunArtifact
from management.research.service import get_run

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
    db: AsyncSession = Depends(get_db),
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


class ArtifactChange(BaseModel):
    path: str
    before: Any = None
    after: Any = None


class TextDiff(BaseModel):
    kind: Literal["text"] = "text"
    unified: str
    truncated: bool = False


class JsonDiff(BaseModel):
    kind: Literal["json"] = "json"
    changes: list[ArtifactChange]
    truncated: bool = False


async def _read_artifact(store: FileStore, artifact: RunArtifact) -> bytes:
    try:
        return b"".join([chunk async for chunk in store.open(artifact.storage_key)])
    except OSError:
        raise APIError(404, "NOT_FOUND", "Result file was not found") from None


def _is_json(artifact: RunArtifact) -> bool:
    return "json" in artifact.content_type or artifact.filename.lower().endswith(".json")


@router.get(
    "/{artifact_id}/diff",
    response_model=ApiResponse[TextDiff | JsonDiff],
    summary="Compare two result files of one schema",
    description=(
        "Shows what changed from `against` (the earlier file) to the file in the path. Text and "
        "markdown give a unified diff; JSON gives the changed JSON pointers. The output is cut at "
        "200 changes or 200 KB and `truncated` says so."
    ),
    responses={
        **NOT_FOUND,
        422: {"model": ErrorResponse, "description": "The files differ in schema or kind"},
    },
)
async def diff_run_artifacts(
    project_id: UUID,
    run_id: UUID,
    artifact_id: UUID,
    against: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[TextDiff | JsonDiff]:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    found = {
        artifact.id: artifact
        for artifact in await db.scalars(
            select(RunArtifact).where(
                RunArtifact.id.in_({artifact_id, against}), RunArtifact.run_id == run.id
            )
        )
    }
    if artifact_id not in found or against not in found:
        raise APIError(404, "NOT_FOUND", "Result file was not found")
    after, before = found[artifact_id], found[against]
    if after.schema_id != before.schema_id:
        raise APIError(
            422, "ARTIFACT_SCHEMA_MISMATCH", "The two result files do not have the same schema"
        )
    after_raw, before_raw = await _read_artifact(store, after), await _read_artifact(store, before)
    if _is_json(after) and _is_json(before):
        try:
            changes, truncated = json_changes(json.loads(before_raw), json.loads(after_raw))
        except ValueError:
            raise APIError(422, "VALIDATION_ERROR", "A result file is not valid JSON") from None
        return ok(JsonDiff(changes=[ArtifactChange(**c) for c in changes], truncated=truncated))
    try:
        unified, truncated = unified_text(
            before_raw.decode(), after_raw.decode(), str(before.id), str(after.id)
        )
    except UnicodeDecodeError:
        raise APIError(422, "VALIDATION_ERROR", "The result files are not text") from None
    return ok(TextDiff(unified=unified, truncated=truncated))


@router.get(
    "/{artifact_id}/download",
    summary="Download a result file",
    description="Always served as a download, never rendered in the browser.",
    response_class=StreamingResponse,
    responses={200: {"content": {"application/octet-stream": {}}}, **NOT_FOUND},
)
async def download_run_artifact(
    project_id: UUID,
    run_id: UUID,
    artifact_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
    store: FileStore = Depends(get_file_store),
) -> StreamingResponse:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    artifact = await db.scalar(
        select(RunArtifact).where(RunArtifact.id == artifact_id, RunArtifact.run_id == run.id)
    )
    if artifact is None or not await store.exists(artifact.storage_key):
        raise APIError(404, "NOT_FOUND", "Result file was not found")
    # End the transaction now so a slow download does not hold a database connection.
    await db.commit()
    return StreamingResponse(
        store.open(artifact.storage_key),
        media_type=artifact.content_type,
        headers={
            **attachment_headers(artifact.filename),
            "Content-Length": str(artifact.size_bytes),
        },
    )
