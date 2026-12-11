"""Writing and reading the Study Record, and waking the streams of the Workspaces it touches.

Every write goes through ``study_writes``: one session at a time per Workspace in a process (two
Workspaces never wait for each other), the Workspace row
locked while its next ``seq`` is taken, an audit row in the same transaction, and the streams
woken once it commits. So a Workspace's records are numbered without gaps and a stream that
reads past its last ``seq`` never misses one.
"""

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.workspace.models import StudyRecord, Workspace

AUDIT_ACTION = "study_record.appended"


class WorkspaceHub:
    """In-process wake-ups for open streams: ``records`` after a commit, ``delta`` for the live
    text of an answer, which is never stored."""

    def __init__(self) -> None:
        self.locks: dict[UUID | None, asyncio.Lock] = {}
        self.queues: dict[UUID, set[asyncio.Queue]] = {}

    def lock_of(self, key: UUID | None) -> asyncio.Lock:
        """The lock of one Workspace; ``None`` for writes that belong to no Workspace."""
        return self.locks.setdefault(key, asyncio.Lock())

    def publish(self, workspace_id: UUID, message: tuple) -> None:
        for queue in list(self.queues.get(workspace_id, ())):
            queue.put_nowait(message)

    @asynccontextmanager
    async def subscribe(self, workspace_id: UUID) -> AsyncIterator[asyncio.Queue]:
        queue: asyncio.Queue = asyncio.Queue()
        self.queues.setdefault(workspace_id, set()).add(queue)
        try:
            yield queue
        finally:
            self.queues[workspace_id].discard(queue)
            if not self.queues[workspace_id]:
                del self.queues[workspace_id]


def hub_of(app_state) -> WorkspaceHub:
    hub = getattr(app_state, "workspace_hub", None)
    if hub is None:
        hub = app_state.workspace_hub = WorkspaceHub()
    return hub


@asynccontextmanager
async def study_writes(app_state, workspace_id: UUID | None = None) -> AsyncIterator[AsyncSession]:
    """A session for Study Record writes; it commits on leaving and then wakes the streams."""
    hub = hub_of(app_state)
    async with hub.lock_of(workspace_id), app_state.session_factory() as db:
        db.info["touched_workspaces"] = set()
        try:
            yield db
            await db.commit()
        except BaseException:
            await db.rollback()
            raise
        for workspace_id in db.info["touched_workspaces"]:
            hub.publish(workspace_id, ("records",))


@asynccontextmanager
async def study_reads(app_state, workspace_id: UUID | None = None) -> AsyncIterator[AsyncSession]:
    """A session for reads that run beside the writes of a turn: under the Workspace's lock, so a
    read never ends inside a write of the same Workspace (with one shared connection, as SQLite
    has, its closing rollback would undo it)."""
    async with hub_of(app_state).lock_of(workspace_id), app_state.session_factory() as db:
        yield db


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _sha256(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def record_content(row: StudyRecord) -> dict[str, Any]:
    """What ``record_sha256`` covers."""
    return {
        "study_id": str(row.study_id),
        "workspace_id": str(row.workspace_id),
        "seq": row.seq,
        "kind": row.kind,
        "object_id": row.object_id,
        "object_kind": row.object_kind,
        "version": row.version,
        "status": row.status,
        "refs": row.refs,
        "based_on": row.based_on,
        "labels": row.labels,
        "payload": row.payload,
        "actor_kind": row.actor_kind,
        "actor_user_id": None if row.actor_user_id is None else str(row.actor_user_id),
        "actor_label": row.actor_label,
    }


async def append_record(
    db: AsyncSession,
    workspace_id: UUID,
    *,
    kind: str,
    payload: Mapping[str, Any],
    actor_kind: str,
    actor_user_id: UUID | None,
    actor_label: str | None = None,
    refs: Iterable[Mapping[str, Any]] = (),
    based_on: Iterable[Mapping[str, Any]] = (),
    labels: Iterable[str] = (),
    object_id: str | None = None,
    object_kind: str | None = None,
    version: int | None = None,
    status: str | None = None,
) -> StudyRecord:
    """Append one record to a Workspace's part of the Study Record, in ``db``'s transaction."""
    workspace = await db.scalar(
        select(Workspace).where(Workspace.id == workspace_id).with_for_update()
    )
    if workspace is None:
        raise LookupError("workspace not found")
    workspace.last_seq += 1
    row = StudyRecord(
        id=uuid4(),
        study_id=workspace.project_id,
        workspace_id=workspace.id,
        seq=workspace.last_seq,
        kind=kind,
        object_id=object_id,
        object_kind=object_kind,
        version=version,
        status=status,
        refs=[dict(r) for r in refs],
        based_on=[dict(r) for r in based_on],
        labels=list(labels),
        payload=dict(payload),
        actor_kind=actor_kind,
        actor_user_id=actor_user_id,
        actor_label=actor_label,
        created_at=datetime.now(UTC),
    )
    row.record_sha256 = _sha256(record_content(row))
    db.add(row)
    # an agent, or the platform's own code (the design's dry run), acts on the user's behalf
    agent = actor_kind in ("agent", "platform")
    record_audit(
        db,
        actor_user_id=None if agent else actor_user_id,
        on_behalf_of_user_id=actor_user_id if agent else None,
        actor_kind="service" if agent else "user",
        action=AUDIT_ACTION,
        resource_type="study_record",
        resource_id=row.id,
        project_id=workspace.project_id,
        details={
            "workspace_id": str(workspace.id),
            "seq": row.seq,
            "kind": kind,
            "record_sha256": row.record_sha256,
        },
    )
    db.info.setdefault("touched_workspaces", set()).add(workspace.id)
    await db.flush()
    return row


def record_item(row: StudyRecord) -> dict[str, Any]:
    """A record as the API and the stream send it."""
    return {
        "id": str(row.id),
        "seq": row.seq,
        "study_id": str(row.study_id),
        "workspace_id": str(row.workspace_id),
        "kind": row.kind,
        "object_id": row.object_id,
        "object_kind": row.object_kind,
        "version": row.version,
        "status": row.status,
        "refs": row.refs,
        "based_on": row.based_on,
        "labels": row.labels,
        "payload": row.payload,
        "actor": {
            "kind": row.actor_kind,
            "user_id": None if row.actor_user_id is None else str(row.actor_user_id),
            "label": row.actor_label,
        },
        "created_at": row.created_at.isoformat(),
    }


async def records_after(
    db: AsyncSession, workspace_id: UUID, after: int, limit: int
) -> list[StudyRecord]:
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.seq > after)
            .order_by(StudyRecord.seq.asc())
            .limit(limit)
        )
    )
