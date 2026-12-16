import codecs
import logging
import zipfile
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ResponseMeta, ok, paginated
from management.core.search import SearchTerm, matches
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.infra.file_store import (
    FileStore,
    attachment_headers,
    get_file_store,
    iter_file,
    safe_filename,
)
from management.papers.models import PaperEvidence, PaperIndex, PaperProfile
from management.projects import classification
from management.projects.indexable import index_supported
from management.projects.legal_holds import ensure_no_legal_hold
from management.projects.models import DocumentClassification, ProjectFile
from management.research.models import ResearchRun

logger = logging.getLogger("management.project_files")

router = APIRouter(prefix="/projects/{project_id}/files", tags=["project files"])

FileKind = Literal["pdf", "docx", "csv", "excel", "text"]

# Extension -> (kind, content type sent on download). The client's own content type is ignored.
FILE_TYPES: dict[str, tuple[FileKind, str]] = {
    ".pdf": ("pdf", "application/pdf"),
    ".docx": (
        "docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    ".txt": ("text", "text/plain; charset=utf-8"),
    ".md": ("text", "text/markdown; charset=utf-8"),
    ".rst": ("text", "text/x-rst; charset=utf-8"),
    ".tex": ("text", "application/x-tex; charset=utf-8"),
    ".json": ("text", "application/json; charset=utf-8"),
    ".yaml": ("text", "application/yaml; charset=utf-8"),
    ".yml": ("text", "application/yaml; charset=utf-8"),
    ".csv": ("csv", "text/csv; charset=utf-8"),
    ".tsv": ("csv", "text/tab-separated-values; charset=utf-8"),
    ".xlsx": ("excel", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    ".xls": ("excel", "application/vnd.ms-excel"),
}
# Leading bytes every file of the format starts with; CSV and plain text have none.
SIGNATURES = {
    ".pdf": b"%PDF-",
    ".docx": b"PK\x03\x04",
    ".xlsx": b"PK\x03\x04",
    ".xls": b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
}
HEAD_BYTES = 8192

FILE_ERRORS = {
    403: {"model": ErrorResponse, "description": "Project Manager or Researcher role is required"},
    404: {"model": ErrorResponse, "description": "The project or file was not found"},
    409: {"model": ErrorResponse, "description": "The project is archived"},
}
UPLOAD_ERRORS = {
    **FILE_ERRORS,
    413: {"model": ErrorResponse, "description": "The file is larger than the upload limit"},
    415: {
        "model": ErrorResponse,
        "description": (
            "Only PDF, Word (.docx), Text/Markdown (.txt, .md, .rst, .tex, .json, .yaml, .yml), "
            "CSV/TSV and Excel (.xlsx, .xls) files are accepted"
        ),
    },
    422: {"model": ErrorResponse, "description": "The file is empty or is not what its name says"},
}


class ProjectFileItem(BaseModel):
    id: str
    project_id: str
    filename: str
    uploaded_filename: str | None = Field(
        default=None, description="The name it was uploaded under, once a content name renamed it."
    )
    kind: FileKind
    content_type: str
    size_bytes: int
    sha256: str = Field(description="SHA-256 of the stored file, as lowercase hex.")
    created_by_user_id: str
    created_at: datetime
    classification: dict | None = None
    index_supported: bool = False
    duplicate: bool = False


class UploadMeta(ResponseMeta):
    duplicate: bool


class UploadResponse(ApiResponse[ProjectFileItem]):
    meta: UploadMeta


def _item(
    row: ProjectFile, classified=None, legacy_indexed=False, duplicate=False
) -> ProjectFileItem:
    return ProjectFileItem(
        id=str(row.id),
        project_id=str(row.project_id),
        filename=row.original_filename,
        uploaded_filename=row.uploaded_filename,
        kind=row.kind,
        content_type=row.content_type,
        size_bytes=row.size_bytes,
        sha256=row.sha256,
        created_by_user_id=str(row.created_by_user_id),
        created_at=row.created_at,
        duplicate=duplicate,
        index_supported=index_supported(row),
        classification=(
            classification.item(classified, row, legacy_indexed)
            if row.kind in classification.SUPPORTED
            else None
        ),
    )


async def _get_file(db: AsyncSession, project_id: UUID, file_id: UUID) -> ProjectFile:
    row = await db.scalar(
        select(ProjectFile).where(ProjectFile.id == file_id, ProjectFile.project_id == project_id)
    )
    if row is None:
        raise APIError(404, "NOT_FOUND", "File was not found")
    return row


def _is_utf8_text(handle) -> bool:
    """Whether the whole file decodes as UTF-8 and holds no NUL byte; the file is rewound."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        while chunk := handle.read(1 << 20):
            if b"\x00" in chunk:
                return False
            decoder.decode(chunk)
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    finally:
        handle.seek(0)
    return True


def _is_valid_docx(handle) -> bool:
    """Whether the file is a valid ZIP containing word/document.xml; the file is rewound."""
    try:
        with zipfile.ZipFile(handle) as archive:
            return "word/document.xml" in archive.namelist()
    except (zipfile.BadZipFile, OSError):
        return False
    finally:
        handle.seek(0)


async def _check_upload(upload: UploadFile) -> tuple[str, str]:
    """Return the cleaned file name and its extension, or refuse the upload."""
    filename = safe_filename(upload.filename, "")
    extension = PurePosixPath(filename).suffix.lower()
    if extension not in FILE_TYPES:
        raise APIError(
            415,
            "UNSUPPORTED_FILE_TYPE",
            "Only .pdf, .docx, .txt, .md, .rst, .tex, .json, .yaml, .yml, .csv, .tsv, .xlsx "
            "and .xls files are accepted",
        )
    head = await run_in_threadpool(upload.file.read, HEAD_BYTES)
    await run_in_threadpool(upload.file.seek, 0)
    if not head:
        raise APIError(422, "EMPTY_FILE", "The file is empty")
    signature = SIGNATURES.get(extension)
    # A renamed file is refused, so what is stored always matches the type shown to members.
    looks_right = head.startswith(signature) if signature else b"\x00" not in head
    if looks_right and FILE_TYPES[extension][0] == "text":
        looks_right = await run_in_threadpool(_is_utf8_text, upload.file)
    elif looks_right and extension == ".docx":
        looks_right = await run_in_threadpool(_is_valid_docx, upload.file)
    if not looks_right:
        raise APIError(422, "INVALID_FILE", f"The file content is not a valid {extension} file")
    return filename, extension


@router.get(
    "",
    response_model=ApiResponse[list[ProjectFileItem]],
    summary="List the project's files, newest first",
    description="Any project member can read.",
    responses={404: FILE_ERRORS[404]},
)
async def list_project_files(
    project_id: UUID,
    q: SearchTerm = None,
    kind: FileKind | None = None,
    documentation_only: bool = Query(
        default=False,
        description=(
            "Only return files that can be attached as dataset documentation (pdf, docx, text)."
        ),
    ),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ProjectFileItem]]:
    await require_project_access(db, principal, project_id)
    filters = [ProjectFile.project_id == project_id]
    if kind is not None:
        filters.append(ProjectFile.kind == kind)
    elif documentation_only:
        filters.append(ProjectFile.kind.in_(("pdf", "docx", "text")))
    if q:
        paper = (
            select(PaperIndex.title)
            .where(PaperIndex.project_file_id == ProjectFile.id)
            .scalar_subquery()
        )
        profile_title = (
            select(PaperProfile.profile["title"].as_string())
            .where(PaperProfile.project_file_id == ProjectFile.id)
            .scalar_subquery()
        )
        suggested_name = (
            select(PaperIndex.name_suggestion["name"].as_string())
            .where(
                PaperIndex.project_file_id == ProjectFile.id,
                PaperIndex.name_suggestion["status"].as_string() == "suggested",
            )
            .scalar_subquery()
        )
        filters.append(
            matches(
                q,
                ProjectFile.original_filename,
                ProjectFile.uploaded_filename,
                paper,
                profile_title,
                suggested_name,
            )
        )
    total = int(await db.scalar(select(func.count()).select_from(ProjectFile).where(*filters)) or 0)
    rows = (
        await db.scalars(
            select(ProjectFile)
            .where(*filters)
            .order_by(ProjectFile.created_at.desc(), ProjectFile.id)
            .limit(limit)
            .offset(offset)
        )
    ).all()
    ids = [row.id for row in rows]
    classified = {
        row.project_file_id: row
        for row in await db.scalars(
            select(DocumentClassification).where(DocumentClassification.project_file_id.in_(ids))
        )
    }
    indexed = set(
        await db.scalars(
            select(PaperIndex.project_file_id).where(PaperIndex.project_file_id.in_(ids))
        )
    )
    other = aliased(ProjectFile)
    duplicate_ids = set(
        await db.scalars(
            select(ProjectFile.id).where(
                ProjectFile.id.in_(ids),
                select(other.id)
                .where(
                    other.project_id == ProjectFile.project_id,
                    other.sha256 == ProjectFile.sha256,
                    other.id != ProjectFile.id,
                )
                .exists(),
            )
        )
    )
    return paginated(
        [
            _item(
                row,
                classified.get(row.id),
                row.id in indexed and row.id not in classified,
                row.id in duplicate_ids,
            )
            for row in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=UploadResponse,
    status_code=201,
    summary="Upload a file to the project",
    description=(
        "Send a multipart form with one `file`: PDF, Word (`.docx`), CSV/TSV, Excel "
        "(`.xlsx`, `.xls`) or UTF-8 text "
        "(`.txt`, `.md`, `.rst`, `.tex`, `.json`, `.yaml`, `.yml`). "
        "Project Manager or Researcher only. To give a run data, upload a dataset."
    ),
    responses=UPLOAD_ERRORS,
)
async def upload_project_file(
    project_id: UUID,
    request: Request,
    file: UploadFile = File(
        description=(
            "A .pdf, .docx, .txt, .md, .rst, .tex, .json, .yaml, .yml, .csv, .tsv, "
            ".xlsx or .xls file"
        )
    ),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> UploadResponse:
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    filename, extension = await _check_upload(file)
    kind, content_type = FILE_TYPES[extension]

    # The file is stored before any lock is taken, so a slow upload never blocks the project.
    file_id = uuid4()
    storage_key = f"projects/{project_id}/files/{file_id}/original{extension}"
    stored = await store.put(storage_key, iter_file(file.file))
    try:
        await lock_project_scope(db, project_id)
        project, _ = await require_project_access(
            db, principal, project_id, contribute=True, lock=True
        )
        ensure_writable_project(project)
        existing = await db.scalar(
            select(ProjectFile)
            .where(ProjectFile.project_id == project_id, ProjectFile.sha256 == stored.sha256)
            .order_by(ProjectFile.created_at, ProjectFile.id)
            .limit(1)
        )
        if existing is not None:
            await store.delete(storage_key)
            classified = await db.get(DocumentClassification, existing.id)
            indexed = bool(
                await db.scalar(
                    select(PaperIndex.id).where(PaperIndex.project_file_id == existing.id)
                )
            )
            has_other_copy = bool(
                await db.scalar(
                    select(ProjectFile.id)
                    .where(
                        ProjectFile.project_id == project_id,
                        ProjectFile.sha256 == stored.sha256,
                        ProjectFile.id != existing.id,
                    )
                    .limit(1)
                )
            )
            response = ok(
                _item(
                    existing,
                    classified,
                    indexed and not classified,
                    has_other_copy,
                ),
                "File already exists",
            )
            return UploadResponse(
                data=response.data,
                message=response.message,
                meta=UploadMeta(request_id=response.meta.request_id, duplicate=True),
            )
        row = ProjectFile(
            id=file_id,
            project_id=project_id,
            kind=kind,
            original_filename=filename,
            content_type=content_type,
            storage_key=storage_key,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
            created_by_user_id=principal.user.id,
        )
        db.add(row)
        # The queued index references the new file; persist the parent first.
        await db.flush()
        classified = classification.queue(db, row) if kind in classification.SUPPORTED else None
        if index_supported(row):
            request.app.state.queue_paper_file(db, row, principal.user.id)
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="project_file.uploaded",
            resource_type="project_file",
            resource_id=file_id,
            project_id=project_id,
            request_id=getattr(request.state, "request_id", None),
            details={
                "filename": filename,
                "kind": kind,
                "sha256": stored.sha256,
                "size_bytes": stored.size_bytes,
            },
        )
        await db.flush()
    except Exception:
        await store.delete(storage_key)
        raise
    response = ok(_item(row, classified), "File uploaded")
    return UploadResponse(
        data=response.data,
        message=response.message,
        meta=UploadMeta(request_id=response.meta.request_id, duplicate=False),
    )


class ClassificationConfirm(BaseModel):
    type: Literal["paper", "other"]


async def _classification(db, project_id, file_id):
    file = await _get_file(db, project_id, file_id)
    if file.kind not in classification.SUPPORTED:
        raise APIError(
            409, "UNSUPPORTED_KIND", "Only PDF, Word and text documents can be classified"
        )
    row = await db.get(DocumentClassification, file.id)
    indexed = bool(
        await db.scalar(select(PaperIndex.id).where(PaperIndex.project_file_id == file.id))
    )
    return file, row, indexed


@router.get("/{file_id}/classification", response_model=ApiResponse[dict])
async def get_classification(
    project_id: UUID,
    file_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await require_project_access(db, principal, project_id)
    file, row, indexed = await _classification(db, project_id, file_id)
    return ok(classification.item(row, file, indexed and not row))


@router.post("/{file_id}/classification/suggest", status_code=202, response_model=ApiResponse[dict])
async def suggest_classification(
    project_id: UUID,
    file_id: UUID,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    file, row, indexed = await _classification(db, project_id, file_id)
    if row is None:
        row = classification.queue(db, file)
    elif row.status not in ("queued", "running"):
        row.status, row.attempts, row.error, row.next_run_at = "queued", 0, None, None
        row.suggestion, row.rationale, row.model, row.prompt_version = None, None, None, None
        row.lease_id = None
    await db.flush()
    return ok(classification.item(row, file, False))


@router.put("/{file_id}/classification", response_model=ApiResponse[dict])
async def confirm_classification(
    project_id: UUID,
    file_id: UUID,
    body: ClassificationConfirm,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    file, row, indexed = await _classification(db, project_id, file_id)
    if row is None:
        row = classification.queue(db, file)
        await db.flush()
    else:
        row = await db.scalar(
            select(DocumentClassification)
            .where(DocumentClassification.project_file_id == file_id)
            .execution_options(populate_existing=True)
            .with_for_update()
        )
    previous_type = row.confirmed_type
    if previous_type == body.type:
        return ok(classification.item(row, file, False))
    row.confirmed_type, row.confirmed_by, row.confirmed_at = (
        body.type,
        principal.user.id,
        datetime.now(UTC),
    )
    row.updated_at = datetime.now(UTC)
    paper = await db.scalar(
        select(PaperIndex).where(PaperIndex.project_file_id == file_id).with_for_update()
    )
    if body.type == "other" and paper:
        if paper.status in ("profiling", "ready"):
            paper.status = "searchable"
        paper.profile_error = None
        profile = await db.get(PaperProfile, file_id)
        if profile is not None and profile.edited_by is None:
            await db.delete(profile)
        if db.bind.dialect.name == "postgresql":
            await db.execute(
                text(
                    "DELETE FROM papers.profile_vectors "
                    "WHERE project_id=:project_id AND file_id=:file_id"
                ),
                {"project_id": project_id, "file_id": file_id},
            )
    if body.type == "paper" and paper is None and index_supported(file):
        paper = request.app.state.queue_paper_file(db, file, principal.user.id)
    if body.type == "paper" and paper and paper.name_suggestion is None:
        paper.name_suggestion = {"status": "pending", "attempts": 0}
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="document.classification_confirmed",
        resource_type="project_file",
        resource_id=file_id,
        project_id=project_id,
        details={"confirmed_type": body.type},
    )
    await db.flush()
    return ok(classification.item(row, file, False))


@router.get(
    "/{file_id}/download",
    summary="Download a project file",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {content_type: {} for _, content_type in FILE_TYPES.values()},
            "description": "The file exactly as it was uploaded",
        },
        404: FILE_ERRORS[404],
    },
)
async def download_project_file(
    project_id: UUID,
    file_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> StreamingResponse:
    await require_project_access(db, principal, project_id)
    row = await _get_file(db, project_id, file_id)
    if not await store.exists(row.storage_key):
        raise APIError(404, "NOT_FOUND", "File was not found")
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="project_file",
        resource_id=row.id,
        project_id=project_id,
        details={"what": "project_file"},
    )
    # End the transaction now so a slow download does not hold a database connection.
    await db.commit()
    return StreamingResponse(
        store.open(row.storage_key),
        media_type=row.content_type,
        headers={
            **attachment_headers(row.original_filename),
            "Content-Length": str(row.size_bytes),
        },
    )


@router.get("/{file_id}/content", response_class=StreamingResponse)
async def inline_project_file(
    project_id: UUID,
    file_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> StreamingResponse:
    await require_project_access(db, principal, project_id)
    row = await _get_file(db, project_id, file_id)
    if row.kind != "pdf" or not await store.exists(row.storage_key):
        raise APIError(404, "NOT_FOUND", "PDF file was not found")
    await db.commit()
    return StreamingResponse(
        store.open(row.storage_key),
        media_type="application/pdf",
        headers={
            "Content-Disposition": "inline",
            "Content-Length": str(row.size_bytes),
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete(
    "/{file_id}",
    response_model=ApiResponse[None],
    summary="Delete a project file",
    description=(
        "Removes the file for everyone. Project Manager or Researcher only. Answers 409 "
        "FILE_IN_USE when a research run names it as documentation."
    ),
    responses=FILE_ERRORS,
)
async def delete_project_file(
    project_id: UUID,
    file_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[None]:
    # The project row is locked as placing a hold locks it, so a hold cannot slip in between.
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    await ensure_no_legal_hold(db, project_id)
    row = await _get_file(db, project_id, file_id)
    if await db.scalar(
        select(PaperEvidence.id).where(PaperEvidence.project_file_id == file_id).limit(1)
    ):
        raise APIError(409, "PAPER_HAS_EVIDENCE", "This file has confirmed paper evidence")
    named = await db.scalars(
        select(ResearchRun.documentation_file_ids).where(ResearchRun.project_id == project_id)
    )
    if any(str(file_id) in ids for ids in named):
        raise APIError(
            409,
            "FILE_IN_USE",
            f"{row.original_filename} is the documentation of a research run and can't be deleted",
        )
    storage_key = row.storage_key
    paper_row = await db.scalar(
        select(PaperIndex).where(PaperIndex.project_file_id == file_id).with_for_update()
    )
    if paper_row is not None:
        await db.delete(paper_row)
    await db.delete(row)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="project_file.deleted",
        resource_type="project_file",
        resource_id=file_id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"filename": row.original_filename, "sha256": row.sha256},
    )
    # Commit first: a row pointing at a missing file is worse than a file nothing points at.
    await db.commit()
    try:
        await store.delete(storage_key)
    except Exception:
        logger.warning("stored file was not removed", exc_info=True, extra={"key": storage_key})
    return ok(None, "File deleted")
