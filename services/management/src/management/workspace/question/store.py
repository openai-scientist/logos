"""The question core's record kept in the platform's Study Record.

The question stage reads the data stage directly: before an operation, the core lines of the
data Workspace it reads (``data_workspace``: the one it pinned, ``data.*``) and the question
Workspace's own lines (``question.*``) are read into one ``QuestionRecord``. The core runs on
it; then every object it appended becomes a record of the question Workspace, in order.
Nothing is ever written to the data Workspace.

Each core object is a Workspace object of kind ``question.<type>`` whose id is the core's content
id with the Workspace's mark; the core line is kept in ``payload.core``.
"""

from __future__ import annotations

from typing import Any

from logos_data.objects import Stored
from logos_data.record import MemoryRecord
from logos_question.objects import (
    Decision,
    Hypothesis,
    Question,
    QuestionPhaseEntered,
    QuestionPhaseSummary,
    Stopped,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace import objects
from management.workspace.data.store import CORE, Actor, object_id, parse
from management.workspace.data.store import KIND_PREFIX as DATA_PREFIX
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record

KIND_PREFIX = "question."
PHASE_ENTERED = "phase.entered"


def object_kind(item: Stored) -> str:
    return KIND_PREFIX + type(item).__name__.lower()


class QuestionRecord(MemoryRecord):
    """The data Workspace's core lines, then the question Workspace's own; ``new_lines`` are
    what the operation appended. ``data_workspace``: the data Workspace read, if any."""

    def __init__(self, data_lines: list[str], own_lines: list[str], data_workspace=None) -> None:
        super().__init__()
        self.lines = [*data_lines, *own_lines]
        self.loaded = len(self.lines)
        self.data_from = len(data_lines)
        self.data_workspace = data_workspace

    def new_lines(self) -> list[str]:
        return self.lines[self.loaded :]


async def data_workspace(db: AsyncSession, workspace: Workspace) -> Workspace | None:
    """The data Workspace the question stage reads: the one whose object this Workspace pinned
    (a data handoff accepted through a link), the latest pin first. With no such pin, the
    project's data Workspace when it has exactly one; with several and none pinned, none: which
    one is the researcher's to pin, never the code's to guess."""
    for pinned in reversed(await objects.active_inputs(db, workspace.id)):
        if pinned.source_workspace_id is None:
            continue
        source = await db.get(Workspace, pinned.source_workspace_id)
        if source is not None and source.kind == "data":
            return source
    found = list(
        await db.scalars(
            select(Workspace)
            .where(Workspace.project_id == workspace.project_id, Workspace.kind == "data")
            .limit(2)
        )
    )
    return found[0] if len(found) == 1 else None


async def _lines(db: AsyncSession, workspace_id, prefix: str) -> list[str]:
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind.like(f"{prefix}%"))
        .order_by(StudyRecord.seq.asc())
    )
    return [row.payload[CORE] for row in rows if CORE in (row.payload or {})]


async def load(db: AsyncSession, workspace: Workspace) -> QuestionRecord:
    data = await data_workspace(db, workspace)
    data_lines = [] if data is None else await _lines(db, data.id, DATA_PREFIX)
    return QuestionRecord(data_lines, await _lines(db, workspace.id, KIND_PREFIX), data)


def _summary(item: Stored) -> str:
    match item:
        case Question():
            chosen = f", chosen by {item.chosen_by}" if item.chosen_by else ""
            return f"Question ({item.family}, ceiling {item.ceiling}{chosen}): {item.text}"
        case Hypothesis():
            return f"Hypothesis ({item.form}): {item.statement}"
        case Decision():
            return f"Decision at {item.stop} on {item.subject}: {item.choice}"
        case QuestionPhaseEntered():
            moved = f" from {item.from_phase}" if item.from_phase else ""
            why = f": {item.reason}" if item.reason else ""
            return f"Entered phase {item.phase}{moved} ({item.by}){why}."
        case Stopped():
            return f"Stopped ({item.by}): {item.why}"
        case QuestionPhaseSummary():
            left = f"; {len(item.carried)} carried to the handoff" if item.carried else ""
            return f"Left phase {item.phase} ({item.by}): {item.text}{left}."
        case _:
            return f"{type(item).__name__}."


async def flush(
    db: AsyncSession, workspace: Workspace, record: QuestionRecord, actor: Actor
) -> list[dict[str, Any]]:
    """Write every object the operation appended as records of ``workspace``; returns their refs."""
    refs: dict[str, dict[str, Any]] = {}
    for line in record.lines[record.data_from : record.loaded]:
        item = parse(line)
        refs[item.id] = objects.ref(object_kind(item), object_id(item.id, workspace.id), 1)
    actor_args = {
        "actor_kind": actor.kind,
        "actor_user_id": actor.user_id,
        "actor_label": actor.label,
    }
    written = []
    for line in record.new_lines():
        item = parse(line)
        if item.id in refs:  # the same content again: the object is already on the record
            continue
        mine = refs[item.id] = objects.ref(object_kind(item), object_id(item.id, workspace.id), 1)
        summary = _summary(item)
        await append_record(
            db,
            workspace.id,
            kind="object.committed",
            payload={"summary": summary, "data": item.model_dump(mode="json"), CORE: line},
            based_on=[refs[b] for b in item.based_on if b in refs],
            object_id=mine["id"],
            object_kind=mine["kind"],
            version=1,
            status="committed",
            **actor_args,
        )
        if isinstance(item, QuestionPhaseEntered):
            await append_record(
                db,
                workspace.id,
                kind=PHASE_ENTERED,
                payload={"summary": summary, **item.model_dump(mode="json")},
                refs=[mine],
                **actor_args,
            )
        written.append(mine)
    return written


async def readiness_of(app_state, data: Workspace | None, actor: Actor) -> str | None:
    """The level the data Workspace's clean version reaches, as its handoff says; None while it
    has no data version or its handoff cannot be made yet."""
    if data is None:
        return None
    from logos_data.objects import DatasetVersion

    from management.workspace.data import service
    from management.workspace.data.jobs import KNOWN, jobs_of

    def level(record) -> str | None:
        if not any(True for _ in record.items(DatasetVersion)):
            return None
        return service.handoff(record)["readiness"]["level"]

    try:
        return await jobs_of(app_state).run(app_state, data.id, level, actor)
    except KNOWN:
        return None
