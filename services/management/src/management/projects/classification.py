"""Durable, non-authoritative document classification suggestions."""

import asyncio
import io
import logging
import zipfile
from datetime import UTC, datetime, timedelta
from uuid import uuid4
from xml.etree import ElementTree

from sqlalchemy import or_, select

from management.projects.models import DocumentClassification, ProjectFile

logger = logging.getLogger(__name__)
PROMPT_VERSION = "document-type-v1"
SUPPORTED = frozenset({"pdf", "docx", "text"})


def queue(db, file):
    row = DocumentClassification(
        project_file_id=file.id, sha256=file.sha256, status="queued", attempts=0
    )
    db.add(row)
    return row


def extract(kind: str, content: bytes) -> str:
    """Read a bounded preview; no OCR and no external access."""
    if kind == "text":
        return content[:48000].decode("utf-8", errors="replace")[:12000]
    if kind == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDF cannot be classified")
        return "\n".join((page.extract_text() or "")[:6000] for page in reader.pages[:2])[:12000]
    if kind == "docx":
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            item = archive.getinfo("word/document.xml")
            if item.file_size > 2_000_000:
                raise ValueError("Document preview is too large")
            root = ElementTree.fromstring(archive.read(item))  # noqa: S314 - size bounded above
            return " ".join(node.text or "" for node in root.iter() if node.tag.endswith("}t"))[
                :12000
            ]
    raise ValueError("Unsupported document type")


def item(row, file, legacy_indexed=False):
    return {
        "project_file_id": str(file.id),
        "sha256": file.sha256,
        "status": row.status if row else "not_requested",
        "suggestion": row.suggestion if row else None,
        "rationale": row.rationale if row else None,
        "model": row.model if row else None,
        "prompt_version": row.prompt_version if row else None,
        "input_scope": (
            {"pdf": "first_two_pages", "docx": "document_text", "text": "text_prefix"}.get(
                file.kind
            )
            if row and row.status in ("suggested", "uncertain")
            else None
        ),
        "error": row.error if row else None,
        "attempts": row.attempts if row else 0,
        "confirmed_type": row.confirmed_type if row else None,
        "confirmed_by": str(row.confirmed_by) if row and row.confirmed_by else None,
        "confirmed_at": row.confirmed_at if row else None,
        "updated_at": row.updated_at if row else None,
        "legacy_indexed": legacy_indexed,
    }


async def poll_once(state):
    now = datetime.now(UTC)
    async with state.session_factory() as db:
        statement = (
            select(DocumentClassification, ProjectFile)
            .join(ProjectFile, ProjectFile.id == DocumentClassification.project_file_id)
            .where(
                or_(
                    DocumentClassification.status == "queued",
                    (DocumentClassification.status == "running")
                    & (DocumentClassification.next_run_at <= now),
                ),
                or_(
                    DocumentClassification.next_run_at.is_(None),
                    DocumentClassification.next_run_at <= now,
                ),
            )
            .order_by(DocumentClassification.updated_at)
            .limit(1)
        )
        if db.bind.dialect.name == "postgresql":
            statement = statement.with_for_update(skip_locked=True, of=DocumentClassification)
        found = (await db.execute(statement)).first()
        if not found:
            return False
        row, file = found
        if row.attempts >= 3:
            row.status = "failed"
            row.error = "Classification was interrupted too many times"
            row.lease_id = None
            row.updated_at = now
            await db.commit()
            return True
        file_id, project_id, user_id, sha, key, kind, filename = (
            file.id,
            file.project_id,
            file.created_by_user_id,
            file.sha256,
            file.storage_key,
            file.kind,
            file.original_filename,
        )
        lease = uuid4()
        row.status, row.lease_id, row.next_run_at = "running", lease, now + timedelta(minutes=10)
        row.attempts += 1
        await db.commit()
        try:
            content = b"".join([chunk async for chunk in state.file_store.open(key)])
            preview = await asyncio.to_thread(extract, kind, content)
            if len(preview.strip()) < 80:
                suggestion, rationale, model = (
                    None,
                    "Insufficient extractable text to suggest a type.",
                    None,
                )
            else:
                suggestion, rationale, model = await state.classify_document(
                    state, db, filename, preview, project_id, user_id
                )
            row = await db.scalar(
                select(DocumentClassification)
                .where(DocumentClassification.project_file_id == file_id)
                .execution_options(populate_existing=True)
                .with_for_update()
            )
            if row and row.lease_id == lease and row.sha256 == sha:
                row.status = "suggested" if suggestion in ("paper", "other") else "uncertain"
                row.suggestion, row.rationale, row.model = suggestion, rationale[:500], model
                row.prompt_version, row.error, row.lease_id = (
                    PROMPT_VERSION if model else None,
                    None,
                    None,
                )
                row.updated_at = datetime.now(UTC)
                await db.commit()
        except Exception as exc:  # noqa: BLE001 - persist sanitized failures and retry safely
            await db.rollback()
            logger.warning("Document classification failed (%s)", type(exc).__name__)
            row = await db.scalar(
                select(DocumentClassification)
                .where(DocumentClassification.project_file_id == file_id)
                .execution_options(populate_existing=True)
                .with_for_update()
            )
            if row and row.lease_id == lease:
                row.status = "queued" if row.attempts < 3 else "failed"
                # what went wrong is in the log; the reader needs what to do
                row.error = "The file could not be checked. Try again, or choose its type."
                row.next_run_at = now + timedelta(seconds=30 * 2**row.attempts)
                row.lease_id, row.updated_at = None, datetime.now(UTC)
                await db.commit()
    return True


async def poll_forever(state):
    while True:
        try:
            if not await poll_once(state):
                await asyncio.sleep(5)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Document classification worker failed")
            await asyncio.sleep(5)
