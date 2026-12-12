"""Project paper index lifecycle."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.core.errors import APIError
from management.papers import client
from management.papers.models import PaperEvidence, PaperIndex, PaperProfile
from management.projects.legal_holds import ensure_no_legal_hold
from management.projects.models import DocumentClassification, ProjectFile

SUPPORTED_KINDS = frozenset({"pdf", "docx", "text"})


class PaperItem(BaseModel):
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
    row: PaperIndex, file_row: ProjectFile, profile: PaperProfile | None = None
) -> PaperItem:
    return PaperItem(
        display_name=paper_display_name(row, file_row, profile),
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
        title=row.title,
        doi=row.doi,
        indexed_at=row.indexed_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


async def list_papers(db: AsyncSession, project_id: UUID) -> list[PaperItem]:
    rows = (
        await db.execute(
            select(PaperIndex, ProjectFile)
            .join(ProjectFile, PaperIndex.project_file_id == ProjectFile.id)
            .outerjoin(
                DocumentClassification, DocumentClassification.project_file_id == ProjectFile.id
            )
            .where(PaperIndex.project_id == project_id)
            .where(
                or_(
                    DocumentClassification.confirmed_type.is_(None),
                    DocumentClassification.confirmed_type != "other",
                )
            )
            .order_by(PaperIndex.created_at.desc(), PaperIndex.id)
        )
    ).all()
    profiles = {
        profile.project_file_id: profile
        for profile in await db.scalars(
            select(PaperProfile).where(
                PaperProfile.project_file_id.in_([file.id for _, file in rows])
            )
        )
    }
    items = []
    for paper, file in rows:
        profile = profiles.get(file.id)
        result = paper_item(paper, file, profile)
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
        name_suggestion={"status": "pending", "attempts": 0},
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
    if file.kind not in SUPPORTED_KINDS:
        raise APIError(409, "UNSUPPORTED_KIND", "Only PDF, Word and text files can be indexed")
    decision = await db.get(DocumentClassification, file.id)
    if decision is None or decision.confirmed_type != "paper":
        raise APIError(409, "PAPER_CONFIRMATION_REQUIRED", "Confirm this document as a paper first")
    row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == file.id))
    if row is None:
        row = queue_file(db, file, user_id)
        row.title, row.doi = title, doi
        await db.flush()
    return paper_item(row, file, await db.get(PaperProfile, file.id))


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
    if decision is None or decision.confirmed_type != "paper":
        raise APIError(409, "PAPER_CONFIRMATION_REQUIRED", "Confirm this document as a paper first")
    if row.status == "deleting":
        raise APIError(409, "PAPER_DELETING", "Paper is being removed")
    row.status, row.error, row.attempts = "queued", None, 0
    row.lease_id = None
    row.profile_error = None
    row.sha256, row.next_run_at, row.updated_at = file.sha256, None, datetime.now(UTC)
    await db.flush()
    return paper_item(row, file, await db.get(PaperProfile, file.id))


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
