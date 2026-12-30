"""Durably deliver queued files and synchronize index status."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
from sqlalchemy import delete, or_, select

from management.access.service import get_project
from management.core.errors import APIError
from management.notifications.service import notify_project_members
from management.papers import client, profiles
from management.papers.models import PaperIndex, PaperProfile
from management.projects.legal_holds import ensure_no_legal_hold
from management.projects.models import DocumentClassification, Notification, ProjectFile

logger = logging.getLogger(__name__)


async def _tell_read(state: Any, db: Any, row: PaperIndex, name: str) -> None:
    """Tell who added the document that it was read, or could not be: that takes minutes, and
    they are elsewhere by then. What they have not looked at yet counts in one notice, so a
    folder of documents is no pile of notices. A document read before is no news."""
    if row.status not in ("searchable", "failed") or row.indexed_at is not None:
        return
    # outside a request the session does not reach the open pages by itself
    if (hub := getattr(state, "notification_hub", None)) is not None:
        hub.bind(db)
    outcome, count = "failed" if row.status == "failed" else "ready", 1
    for old in await db.scalars(
        select(Notification).where(
            Notification.kind == "documents_read",
            Notification.project_id == row.project_id,
            Notification.recipient_user_id == row.created_by_user_id,
            Notification.read_at.is_(None),
            Notification.note.startswith(f"{outcome}: "),
        )
    ):
        count += int((old.note or "").split(": ")[1])
        await db.execute(delete(Notification).where(Notification.id == old.id))
    await notify_project_members(
        db,
        row.project_id,
        "documents_read",
        only_user_id=row.created_by_user_id,
        note=f"{outcome}: {count}: {name}",
        email=False,
    )


async def poll_once(state: Any) -> bool:
    if not client.papers_enabled(state.settings):
        return False
    now = datetime.now(UTC)
    async with state.session_factory() as db:
        query = (
            select(PaperIndex, ProjectFile)
            .join(ProjectFile, ProjectFile.id == PaperIndex.project_file_id)
            .where(
                PaperIndex.status.in_(("queued", "parsing", "embedding")),
                or_(PaperIndex.next_run_at.is_(None), PaperIndex.next_run_at <= now),
            )
            .order_by(PaperIndex.updated_at)
            .limit(1)
        )
        result = (await db.execute(query)).first()
        if result is None:
            return False
        row, file = result
        await get_project(db, row.project_id, lock=True)
        row = await db.scalar(
            select(PaperIndex)
            .where(
                PaperIndex.id == row.id,
                PaperIndex.status.in_(("queued", "parsing", "embedding")),
                or_(PaperIndex.next_run_at.is_(None), PaperIndex.next_run_at <= now),
            )
            .execution_options(populate_existing=True)
            .with_for_update(skip_locked=True)
        )
        if row is None:
            return False
        row_id, project_id, file_id, expected_sha = row.id, row.project_id, file.id, row.sha256
        name = file.original_filename
        sending = row.status == "queued"
        if sending:
            embedding, _ = await client.embedding_preference(db)
            try:
                await ensure_no_legal_hold(db, project_id)
            except APIError as exc:
                if exc.code != "LEGAL_HOLD":
                    raise
                row.next_run_at = now + timedelta(seconds=30)
                row.error = "Indexing is paused while the project has a legal hold"
                await db.commit()
                return True
        lease = uuid4()
        row.next_run_at, row.lease_id = now + timedelta(seconds=120), lease
        if sending:
            row.status = "parsing"
            row.attempts += 1
        await db.commit()
        try:
            if sending:
                content = b"".join(
                    [chunk async for chunk in state.file_store.open(file.storage_key)]
                )
                result = await client.submit(state, project_id, file, content, embedding)
            else:
                result = await client.status(state, project_id, file_id)
        except (httpx.HTTPError, OSError) as exc:
            row = await db.scalar(
                select(PaperIndex)
                .where(PaperIndex.id == row_id)
                .execution_options(populate_existing=True)
                .with_for_update()
            )
            if (
                row
                and row.lease_id == lease
                and row.sha256 == expected_sha
                and row.status in ("parsing", "embedding")
            ):
                missing = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 404
                terminal = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (
                    413,
                    415,
                )
                if terminal:
                    row.status = "failed"
                elif sending or missing:
                    row.status = "queued" if row.attempts < 3 else "failed"
                row.error = (
                    f"Indexing rejected the file (HTTP {exc.response.status_code}); "
                    "check format and size"
                    if terminal
                    else f"Paper service request failed ({type(exc).__name__})"
                )
                row.next_run_at = now + timedelta(seconds=30 * 2 ** min(row.attempts, 5))
                row.lease_id = None
                await _tell_read(state, db, row, name)
                await db.commit()
            return True
        row = await db.scalar(
            select(PaperIndex)
            .where(PaperIndex.id == row_id)
            .execution_options(populate_existing=True)
            .with_for_update()
        )
        if (
            row
            and row.lease_id == lease
            and row.sha256 == expected_sha
            and row.status in ("parsing", "embedding")
        ):
            # Older releases paused service jobs on reclassification. Resubmit them through
            # the normal queue instead of persisting an unsupported management status.
            status = result["status"]
            row.status = (
                "queued" if status == "paused" else "parsing" if status == "queued" else status
            )
            row.pipeline_version = result.get("pipeline_version")
            row.chunk_count = result.get("chunk_count", row.chunk_count)
            row.error = result.get("error")
            row.updated_at = datetime.now(UTC)
            row.next_run_at = now + timedelta(seconds=state.settings.papers_poll_interval_seconds)
            row.lease_id = None
            await _tell_read(state, db, row, name)
            if row.status == "searchable":
                row.indexed_at, row.progress = row.updated_at, 1.0
            await db.commit()
    return True


async def profile_once(state: Any) -> bool:
    if not client.papers_enabled(state.settings):
        return False
    now = datetime.now(UTC)
    async with state.session_factory() as db:
        query = (
            select(PaperIndex)
            .join(
                DocumentClassification,
                DocumentClassification.project_file_id == PaperIndex.project_file_id,
            )
            .where(
                DocumentClassification.confirmed_type == "paper",
                or_(
                    (PaperIndex.status == "searchable") & PaperIndex.profile_error.is_(None),
                    (PaperIndex.status == "profiling") & (PaperIndex.next_run_at <= now),
                ),
            )
            .order_by(PaperIndex.updated_at)
            .limit(1)
        )
        if db.bind.dialect.name == "postgresql":
            query = query.with_for_update(skip_locked=True, of=PaperIndex)
        row = await db.scalar(query)
        if row is None:
            return False
        existing = await db.get(PaperProfile, row.project_file_id)
        if existing is not None and existing.edited_by is not None:
            row.status = "ready"
            await db.commit()
            try:
                await profiles.embed(
                    state,
                    row.project_id,
                    row.project_file_id,
                    row.sha256,
                    existing.profile.get("summary", ""),
                )
            except Exception:  # noqa: BLE001 - preserve the edited profile on embedding failure
                row.status = "searchable"
                row.profile_error = "Profile summary embedding is unavailable"
                await db.commit()
            return True
        row_id, file_id, project_id, sha = row.id, row.project_file_id, row.project_id, row.sha256
        user_id = row.created_by_user_id
        row.status, row.next_run_at = "profiling", now + timedelta(minutes=10)
        await db.commit()
        try:
            profile, model = await state.generate_paper_profile(
                state, db, project_id, file_id, sha, user_id
            )
            row = await db.scalar(
                select(PaperIndex)
                .join(
                    DocumentClassification,
                    DocumentClassification.project_file_id == PaperIndex.project_file_id,
                )
                .where(PaperIndex.id == row_id, DocumentClassification.confirmed_type == "paper")
                .execution_options(populate_existing=True)
                .with_for_update(of=PaperIndex)
            )
            if row is None or row.sha256 != sha or row.status != "profiling":
                return True
            existing = await db.get(PaperProfile, file_id)
            if existing is None:
                existing = PaperProfile(
                    project_file_id=file_id,
                    sha256=sha,
                    profile={},
                    model=model,
                    prompt_version=profiles.PROMPT_VERSION,
                )
                db.add(existing)
            if existing.edited_by is None:
                existing.sha256, existing.profile = sha, profile.model_dump()
                existing.model, existing.prompt_version = model, profiles.PROMPT_VERSION
                existing.updated_at = datetime.now(UTC)
            row.status, row.profile_error = "ready", None
            await db.commit()
            if existing.edited_by is None:
                await profiles.embed(state, project_id, file_id, sha, profile.summary)
        except Exception as exc:  # noqa: BLE001 - profiling cannot make chunks unsearchable
            await db.rollback()
            logger.warning("Paper profile failed: %s", type(exc).__name__)
            row = await db.get(PaperIndex, row_id)
            current_profile = await db.get(PaperProfile, file_id)
            decision = await db.get(DocumentClassification, file_id)
            if (
                row
                and decision is not None
                and decision.confirmed_type == "paper"
                and row.sha256 == sha
                and row.status in ("profiling", "ready")
                and (current_profile is None or current_profile.edited_by is None)
            ):
                row.status = "searchable"
                row.profile_error = f"Profile generation failed ({type(exc).__name__})"
                await db.commit()
    return True


async def poll_forever(state: Any) -> None:
    while True:
        try:
            if not await poll_once(state) and not await profile_once(state):
                await asyncio.sleep(state.settings.papers_poll_interval_seconds)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Paper index polling failed")
            await asyncio.sleep(state.settings.papers_poll_interval_seconds)
