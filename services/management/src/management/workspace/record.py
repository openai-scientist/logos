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
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from logos_data.objects import KINDS, Stored
from sqlalchemy import event, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import with_loader_criteria

from management.audit.chain import canonical
from management.audit.service import record_audit
from management.core.responses import request_id_context
from management.workspace.models import StudyRecord, Workspace

AUDIT_ACTION = "study_record.appended"


#: The key of a research event's payload that holds the core object's line.
CORE = "core"
#: the Record's own records of a change of phase, beside the core objects that hold it
PHASE_ENTERED = "phase.entered"
PHASE_SUMMARY = "phase.summary"
#: the decision on whether rows are kept sealed
SEAL_DECIDED = "seal.decided"
#: the records of a kind that the closing page of a study reads too (``closing``): the code the
#: design assistant ran, a cell of an Explore notebook, and what the researcher concluded
COMPUTE = "design.compute"
CELL = "explore.cell"
CONCLUSION = "execution.conclusion"
#: what the researcher concludes while the sealed rows stay closed: the development rows' reading,
#: labelled exploration. Never ``state.reading``: a sealed analysis and a later opening still wait
#: for the reading of the whole family, as locked
INITIAL = "execution.initial_conclusion"
#: What joins a core id to the Workspace in an object id.
MARK = "~"
#: before the id of an object an earlier Workspace handed on
INPUT = "input:"


@contextmanager
def as_of(db: AsyncSession, workspace_id: UUID, seq: int) -> Iterator[None]:
    """Within it ``db`` reads the record of ``workspace_id`` as it was at ``seq``."""

    def until(state) -> None:
        if state.is_select:
            state.statement = state.statement.options(with_loader_criteria(
                StudyRecord,
                or_(StudyRecord.workspace_id != workspace_id, StudyRecord.seq <= seq),
            ))  # fmt: skip

    event.listen(db.sync_session, "do_orm_execute", until)
    try:
        yield
    finally:
        event.remove(db.sync_session, "do_orm_execute", until)


def object_id(core_id: str, workspace_id: UUID) -> str:
    return f"{core_id}{MARK}{workspace_id.hex[:8]}"


def core_id(any_id: str) -> str:
    """The core id of a Workspace object id, or the id itself."""
    return any_id.split(MARK, 1)[0]


def parse(line: str) -> Stored:
    """The core object of a research event's line."""
    entry = json.loads(line)
    return KINDS[entry["type"]].model_validate(entry["object"])


def core_events(workspace_id: UUID, prefix: str):
    """The research events of a Workspace that hold core objects of ``prefix`` (``data.``,
    ``question.``): what its state is rebuilt from."""
    return select(StudyRecord).where(
        StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind.like(f"{prefix}%")
    )


def core_lines(rows: Iterable[StudyRecord]) -> list[str]:
    return [row.payload[CORE] for row in rows if CORE in (row.payload or {})]


async def replay(
    db: AsyncSession,
    workspace_id: UUID,
    prefix: str,
    *,
    after: int | None = None,
    until: int | None = None,
) -> list[str]:
    """The core lines of a Workspace's research events of ``prefix``, in order (``after`` and
    ``until`` bound the sequence): the one replay every kind rebuilds its state from."""
    query = core_events(workspace_id, prefix)
    if after is not None:
        query = query.where(StudyRecord.seq > after)
    if until is not None:
        query = query.where(StudyRecord.seq <= until)
    return core_lines(await db.scalars(query.order_by(StudyRecord.seq.asc())))


@dataclass(frozen=True)
class Actor:
    """Who wrote a record: a user, or an agent acting for one (``label``: its role and model)."""

    kind: str  # user or agent
    user_id: UUID | None
    label: str | None = None


class WorkspaceHub:
    """In-process wake-ups for open streams: ``records`` after a commit, ``delta`` for the live
    text of an answer, which is never stored."""

    def __init__(self) -> None:
        self.locks: dict[UUID | None, asyncio.Lock] = {}
        self.queues: dict[UUID, set[asyncio.Queue]] = {}

    def lock_of(self, key: UUID | str | None) -> asyncio.Lock:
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


def work_of(workspace_id: UUID) -> str:
    """The name of every task that works in the Workspace beside its turns, by which they are
    found."""
    return f"work in {workspace_id}"


@asynccontextmanager
async def study_writes(app_state, workspace_id: UUID | None = None) -> AsyncIterator[AsyncSession]:
    """A session for Study Record writes; it commits on leaving and then wakes the streams."""
    hub = hub_of(app_state)
    async with hub.lock_of(workspace_id), app_state.session_factory() as db:
        db.info["touched_workspaces"] = set()
        # a notice written here (a handoff, a design) reaches its recipient's open pages at once
        notices = getattr(app_state, "notification_hub", None)
        if notices is not None:
            notices.bind(db)
        try:
            from management.workspace.run_scope import guard_write

            await guard_write(db, workspace_id)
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
        # added with event sourcing: a record written before them keeps the hash it had
        **({"schema_version": row.schema_version} if (row.schema_version or 1) != 1 else {}),
        **({"correlation_id": row.correlation_id} if row.correlation_id else {}),
        **({"causation_id": str(row.causation_id)} if row.causation_id else {}),
    }


#: The kinds of record that are events of the research record: what the Workspace's state is
#: rebuilt from (event sourcing). Every other kind (``turn.*``, ``tool.*``, the exposure ledger,
#: usage) is an audit of what happened, never read back as state.
DOMAIN_PREFIXES = ("object.", "phase.", "input.", "ask.", "claim.", "run.")
#: The request or agent turn a chain of records comes from, and the record that caused the next.
CORRELATION: ContextVar[str | None] = ContextVar("study_correlation", default=None)
CAUSATION: ContextVar[UUID | None] = ContextVar("study_causation", default=None)


@contextmanager
def caused_by(record_id: UUID | None) -> Iterator[None]:
    """The records written inside name ``record_id`` as their cause: code that writes after an
    agent's turn (what the turn found) links each record to that turn, or to the call that asked
    for it. ``None`` keeps the cause already set."""
    if record_id is None:
        yield
        return
    token = CAUSATION.set(record_id)
    try:
        yield
    finally:
        CAUSATION.reset(token)


class RecordMoved(Exception):
    """The record moved on since it was read: a write decided on an older state is refused, so
    two people never overwrite each other's logical state; read it again and decide again."""

    def __init__(self, expected: int, found: int) -> None:
        super().__init__(
            f"the Workspace's record moved on since it was read (at {expected}, now {found}): "
            "read it again"
        )
        self.expected, self.found = expected, found


def _domain_head(workspace_id: UUID):
    return select(func.coalesce(func.max(StudyRecord.seq), 0)).where(
        StudyRecord.workspace_id == workspace_id,
        or_(*(StudyRecord.kind.like(f"{p}%") for p in DOMAIN_PREFIXES)),
    )


async def head(db: AsyncSession, workspace_id: UUID) -> int:
    """The sequence of the Workspace's last research event: what a write decided on this state
    expects to find unchanged. The audit records (an agent's turns and tools) do not count: they
    change no state, so they never make a write conflict."""
    return int(await db.scalar(_domain_head(workspace_id)))


async def expect(db: AsyncSession, workspace_id: UUID, seq: int) -> None:
    """Optimistic concurrency: lock the Workspace's record and refuse the write (``RecordMoved``)
    when a research event came in since it was read at ``seq``."""
    await db.scalar(select(Workspace.id).where(Workspace.id == workspace_id).with_for_update())
    found = int(await db.scalar(_domain_head(workspace_id)))
    if found != seq:
        raise RecordMoved(seq, found)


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
    schema_version: int = 1,
) -> StudyRecord:
    """Append one record to a Workspace's part of the Study Record, in ``db``'s transaction.
    The correlation and causation come from the request or turn running (``CORRELATION``,
    ``CAUSATION``); a writer that decided on a state it read checks it first (``expect``)."""
    # populate_existing: a Workspace already in the session must be read again under the lock,
    # or its cached ``last_seq`` hands out a sequence another writer took meanwhile
    workspace = await db.scalar(
        select(Workspace)
        .where(Workspace.id == workspace_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if workspace is None:
        raise LookupError("workspace not found")
    from management.workspace.run_scope import guard_write, requested_run

    if kind != "run.started":
        await guard_write(db, workspace_id)
    requested = requested_run.get()
    workspace.last_seq += 1
    row = StudyRecord(
        id=uuid4(),
        study_id=workspace.project_id,
        workspace_id=workspace.id,
        run_id=(requested[1] or None)
        if requested is not None and requested[0] == workspace_id
        else None,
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
        schema_version=schema_version,
        correlation_id=CORRELATION.get() or request_id_context.get(),
        causation_id=CAUSATION.get(),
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
        "schema_version": row.schema_version,
        "correlation_id": row.correlation_id,
        "causation_id": None if row.causation_id is None else str(row.causation_id),
    }


async def records_after(
    db: AsyncSession, workspace_id: UUID, after: int, limit: int, *, run_id: str | None = None
) -> list[StudyRecord]:
    query = select(StudyRecord).where(
        StudyRecord.workspace_id == workspace_id, StudyRecord.seq > after
    )
    if run_id is not None:
        query = query.where(StudyRecord.run_id == run_id)
    return list(await db.scalars(query.order_by(StudyRecord.seq.asc()).limit(limit)))
