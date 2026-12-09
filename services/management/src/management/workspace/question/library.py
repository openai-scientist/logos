"""The project's library as the question stage reads it: the PDFs uploaded to the project's
files, and the text the server extracts from each. The text is read from the stored file every
time a quote is checked (cached by the file's sha256), so no one can hand in words the file does
not hold."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from logos_dataset.dictionary import extract_text
from logos_question import library
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.projects.models import ProjectFile

#: The most characters of a file one read returns, so a long paper is read in parts.
PART = 8000


async def pdf_files(db: AsyncSession, project_id: UUID) -> list[ProjectFile]:
    rows = await db.scalars(
        select(ProjectFile)
        .where(ProjectFile.project_id == project_id, ProjectFile.kind == "pdf")
        .order_by(ProjectFile.created_at)
    )
    return list(rows)


async def pdf_file(db: AsyncSession, project_id: UUID, file_id: str) -> ProjectFile:
    """A PDF of this project's library; another project's file is as unknown as a made-up id."""
    try:
        key = UUID(str(file_id))
    except ValueError:
        raise ValueError(f"no PDF {file_id} in the project's library") from None
    row = await db.get(ProjectFile, key)
    if row is None or row.project_id != project_id or row.kind != "pdf":
        raise ValueError(f"no PDF {file_id} in the project's library")
    return row


async def text_of(app_state: Any, row: ProjectFile) -> str:
    """The text of a stored PDF, extracted once per content."""
    cache = getattr(app_state, "question_library_text", None)
    if cache is None:
        cache = app_state.question_library_text = {}
    if row.sha256 not in cache:
        data = b"".join([chunk async for chunk in app_state.file_store.open(row.storage_key)])
        cache[row.sha256] = extract_text(row.original_filename, data)
    return cache[row.sha256]


def listed(row: ProjectFile, text: str) -> dict[str, Any]:
    """What the library shows of one file: its id, name, size of its text and the DOI it prints."""
    return {
        "id": str(row.id),
        "name": row.original_filename,
        "characters": len(text),
        "doi": library.doi_in(text),
        "opening": " ".join(text[:300].split()),
    }
