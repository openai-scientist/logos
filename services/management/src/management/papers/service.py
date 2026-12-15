"""Project paper index lifecycle."""

import re
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel
from sqlalchemy import or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.core.errors import APIError
from management.papers import client
from management.papers.models import PaperEvidence, PaperIndex, PaperProfile
from management.projects.legal_holds import ensure_no_legal_hold
from management.projects.models import DocumentClassification, ProjectFile

TEXT_EXTENSIONS = frozenset(
    {".pdf", ".docx", ".md", ".txt", ".rst", ".tex", ".json", ".yaml", ".yml"}
)
TABULAR_EXTENSIONS = frozenset({".csv", ".tsv", ".xlsx"})
TABULAR_MAX_BYTES = 5 * 1024 * 1024


def index_supported(file: ProjectFile) -> bool:
    suffix = PurePosixPath(file.original_filename).suffix.lower()
    kinds = {".pdf": "pdf", ".docx": "docx", ".csv": "csv", ".tsv": "csv", ".xlsx": "excel"}
    return file.kind == kinds.get(suffix, "text") and (
        suffix in TEXT_EXTENSIONS
        or (suffix in TABULAR_EXTENSIONS and file.size_bytes <= TABULAR_MAX_BYTES)
    )


class PaperItem(BaseModel):
    document_type: Literal["paper", "document"] = "document"
    display_name: str | None = None
    name_suggestion: dict | None = None
    id: str
    project_id: str
    project_file_id: str
    filename: str
    kind: str
    sha256: str
    pipeline_version: str | None
    status: str
    progress: float
    error: str | None
    profile_error: str | None
    chunk_count: int
    title: str | None
    doi: str | None
    profile_preview: dict | None = None
    indexed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class PapersListResponse(BaseModel):
    enabled: bool
    items: list[PaperItem]


_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def content_filename(name: str, original: str) -> str | None:
    """``name`` as a file name with ``original``'s extension, or None when nothing is left."""
    stem = " ".join(_UNSAFE_NAME.sub(" ", name).split()).strip(" .")[:200].rstrip(" .")
    return stem + PurePosixPath(original).suffix.lower() if stem else None


def rename_to_content_name(
    row: PaperIndex, file_row: ProjectFile, profile: PaperProfile | None = None
) -> bool:
    """Rename a paper's file to its suggested content name, once, keeping the uploaded name in
    ``uploaded_filename``. A file renamed before, or whose title a person set, keeps its name."""
    suggestion = row.name_suggestion or {}
    if (
        file_row.uploaded_filename is not None
        or row.title
        or (profile is not None and profile.edited_by is not None)
        or suggestion.get("status") != "suggested"
        or suggestion.get("sha256") != file_row.sha256
    ):
        return False
    name = content_filename(str(suggestion.get("name") or ""), file_row.original_filename)
    if not name or name == file_row.original_filename:
        return False
    file_row.uploaded_filename, file_row.original_filename = file_row.original_filename, name
    return True


def paper_display_name(
    row: PaperIndex, file_row: ProjectFile, profile: PaperProfile | None = None
) -> str:
    if profile is not None and profile.edited_by is not None:
        return profile.profile.get("title") or file_row.original_filename
    if row.title:
        return row.title
    if profile is not None and profile.sha256 == file_row.sha256:
        title = profile.profile.get("title")
        if title:
            return title
    suggestion = row.name_suggestion
    suggested = (
        suggestion.get("name")
        if suggestion
        and suggestion.get("status") == "suggested"
        and suggestion.get("sha256") == file_row.sha256
        else None
    )
    return suggested or file_row.original_filename


def paper_item(
    row: PaperIndex,
    file_row: ProjectFile,
    profile: PaperProfile | None = None,
    *,
    confirmed_paper: bool = False,
) -> PaperItem:
    return PaperItem(
        document_type="paper" if confirmed_paper else "document",
        display_name=(
            paper_display_name(row, file_row, profile)
            if confirmed_paper
            else file_row.original_filename
        ),
        name_suggestion=row.name_suggestion,
        id=str(row.id),
        project_id=str(row.project_id),
        project_file_id=str(row.project_file_id),
        filename=file_row.original_filename,
        kind=file_row.kind,
        sha256=row.sha256,
        pipeline_version=row.pipeline_version,
        status=row.status,
        progress=row.progress,
        error=row.error,
        profile_error=row.profile_error,
        chunk_count=row.chunk_count,
        title=row.title if confirmed_paper else None,
        doi=row.doi if confirmed_paper else None,
        indexed_at=row.indexed_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


async def list_papers(db: AsyncSession, project_id: UUID) -> list[PaperItem]:
    rows = (
        await db.execute(
            select(PaperIndex, ProjectFile, DocumentClassification.confirmed_type)
            .join(ProjectFile, PaperIndex.project_file_id == ProjectFile.id)
            .outerjoin(
                DocumentClassification, DocumentClassification.project_file_id == ProjectFile.id
            )
            .where(PaperIndex.project_id == project_id)
            .order_by(PaperIndex.created_at.desc(), PaperIndex.id)
        )
    ).all()
    profiles = {
        profile.project_file_id: profile
        for profile in await db.scalars(
            select(PaperProfile).where(
                PaperProfile.project_file_id.in_([file.id for _, file, _ in rows])
            )
        )
    }
    items = []
    for paper, file, confirmed_type in rows:
        profile = profiles.get(file.id) if confirmed_type == "paper" else None
        result = paper_item(paper, file, profile, confirmed_paper=confirmed_type == "paper")
        if profile is not None:
            result.profile_preview = {
                key: profile.profile.get(key)
                for key in ("field", "topics", "paper_type", "summary")
            }
        items.append(result)
    return items


async def find_paper(db: AsyncSession, project_id: UUID, paper_id: UUID):
    row = (
        await db.execute(
            select(PaperIndex, ProjectFile)
            .join(ProjectFile, PaperIndex.project_file_id == ProjectFile.id)
            .where(
                PaperIndex.project_id == project_id,
                or_(PaperIndex.id == paper_id, PaperIndex.project_file_id == paper_id),
            )
        )
    ).first()
    if row is None:
        raise APIError(404, "NOT_FOUND", "Paper was not found")
    return row[0], row[1]


def queue_file(db: AsyncSession, file: ProjectFile, user_id: UUID) -> PaperIndex:
    row = PaperIndex(
        project_id=file.project_id,
        project_file_id=file.id,
        sha256=file.sha256,
        status="queued",
        created_by_user_id=user_id,
        progress=0,
        chunk_count=0,
        attempts=0,
    )
    db.add(row)
    return row


async def index_paper(
    state: Any,
    db: AsyncSession,
    store: Any,
    project_id: UUID,
    project_file_id: UUID,
    user_id: UUID,
    *,
    title: str | None = None,
    doi: str | None = None,
    request_id: str | None = None,
) -> PaperItem:
    if not client.papers_enabled(state.settings):
        raise APIError(503, "PAPERS_OFF", "Paper indexing is not configured")
    await ensure_no_legal_hold(db, project_id)
    file = await db.scalar(
        select(ProjectFile).where(
            ProjectFile.id == project_file_id, ProjectFile.project_id == project_id
        )
    )
    if file is None:
        raise APIError(404, "NOT_FOUND", "File was not found")
    if not index_supported(file):
        raise APIError(409, "UNSUPPORTED_KIND", "This file format or size cannot be indexed")
    decision = await db.get(DocumentClassification, file.id)
    row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == file.id))
    if row is None:
        row = queue_file(db, file, user_id)
        row.title, row.doi = title, doi
        if decision is not None and decision.confirmed_type == "paper":
            row.name_suggestion = {"status": "pending", "attempts": 0}
        await db.flush()
    confirmed = decision is not None and decision.confirmed_type == "paper"
    return paper_item(
        row,
        file,
        await db.get(PaperProfile, file.id) if confirmed else None,
        confirmed_paper=confirmed,
    )


async def reindex_paper(
    state: Any,
    db: AsyncSession,
    store: Any,
    project_id: UUID,
    paper_id: UUID,
    user_id: UUID,
    *,
    request_id: str | None = None,
) -> PaperItem:
    if not client.papers_enabled(state.settings):
        raise APIError(503, "PAPERS_OFF", "Paper indexing is not configured")
    await ensure_no_legal_hold(db, project_id)
    row, file = await find_paper(db, project_id, paper_id)
    row = await db.scalar(
        select(PaperIndex)
        .where(PaperIndex.id == row.id)
        .execution_options(populate_existing=True)
        .with_for_update()
    )
    if row is None:
        raise APIError(404, "NOT_FOUND", "Paper was not found")
    decision = await db.get(DocumentClassification, file.id)
    if not index_supported(file):
        raise APIError(409, "UNSUPPORTED_KIND", "This file format or size cannot be indexed")
    if row.status == "deleting":
        raise APIError(409, "PAPER_DELETING", "Paper is being removed")
    if db.bind.dialect.name == "postgresql":
        await db.execute(
            text(
                "UPDATE papers.jobs SET status='failed', generation=:generation "
                "WHERE project_id=:project_id AND file_id=:file_id"
            ),
            {"generation": uuid4(), "project_id": project_id, "file_id": file.id},
        )
    row.status, row.error, row.attempts = "queued", None, 0
    row.lease_id = None
    row.profile_error = None
    row.sha256, row.next_run_at, row.updated_at = file.sha256, None, datetime.now(UTC)
    await db.flush()
    confirmed = decision is not None and decision.confirmed_type == "paper"
    return paper_item(
        row,
        file,
        await db.get(PaperProfile, file.id) if confirmed else None,
        confirmed_paper=confirmed,
    )


async def remove_paper(
    state: Any,
    db: AsyncSession,
    project_id: UUID,
    paper_id: UUID,
    user_id: UUID,
    *,
    request_id: str | None = None,
) -> None:
    await ensure_no_legal_hold(db, project_id)
    row, file = await find_paper(db, project_id, paper_id)
    row = await db.scalar(
        select(PaperIndex)
        .where(PaperIndex.id == row.id)
        .execution_options(populate_existing=True)
        .with_for_update()
    )
    if row is None:
        raise APIError(404, "NOT_FOUND", "Paper was not found")
    if await db.scalar(
        select(PaperEvidence.id).where(PaperEvidence.project_file_id == file.id).limit(1)
    ):
        raise APIError(409, "PAPER_HAS_EVIDENCE", "This file has confirmed paper evidence")
    if db.bind.dialect.name == "postgresql":
        await db.execute(
            text(
                "DELETE FROM papers.profile_vectors "
                "WHERE project_id=:project_id AND file_id=:file_id"
            ),
            {"project_id": project_id, "file_id": file.id},
        )
        await db.execute(
            text("DELETE FROM papers.jobs WHERE project_id=:project_id AND file_id=:file_id"),
            {"project_id": project_id, "file_id": file.id},
        )
    profile = await db.get(PaperProfile, file.id)
    if profile is not None:
        await db.delete(profile)
    await db.delete(row)
    record_audit(
        db,
        actor_user_id=user_id,
        action="paper.removed",
        resource_type="paper",
        resource_id=row.id,
        project_id=project_id,
        request_id=request_id,
        details={"project_file_id": str(file.id), "filename": file.original_filename},
    )


async def reindex_for_model(db: AsyncSession, provider: str, model: str) -> int:
    """Queue every indexed document that another embedding model indexed (or that failed) for
    reindexing with ``model``. Documents still waiting to be sent use it already. Returns how
    many were queued; the caller commits."""
    rows = (
        await db.scalars(
            select(PaperIndex)
            .where(PaperIndex.status.notin_(("queued", "deleting")))
            .with_for_update()
        )
    ).all()
    queued = 0
    for row in rows:
        if row.status != "failed" and client.pipeline_matches(
            row.pipeline_version, provider, model
        ):
            continue
        file = await db.get(ProjectFile, row.project_file_id)
        if file is None or not index_supported(file):
            continue
        if db.bind.dialect.name == "postgresql":
            await db.execute(
                text(
                    "UPDATE papers.jobs SET status='failed', generation=:generation "
                    "WHERE project_id=:project_id AND file_id=:file_id"
                ),
                {"generation": uuid4(), "project_id": row.project_id, "file_id": file.id},
            )
        row.status, row.error, row.attempts, row.lease_id = "queued", None, 0, None
        row.profile_error = None
        row.sha256, row.next_run_at, row.updated_at = file.sha256, None, datetime.now(UTC)
        queued += 1
    return queued
