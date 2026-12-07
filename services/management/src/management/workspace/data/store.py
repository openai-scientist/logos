"""The data core's study record kept in the platform's Study Record.

The core is a library with a synchronous record port. Before an operation, the objects a data
Workspace holds are read from the Study Record into a ``WorkspaceRecord`` (with the raw bytes of
its data versions from the file store); the core runs on it in a thread; then every object it
appended becomes a record of the Workspace, in order, chained into the audit log. So the Study
Record is the only record: nothing of the core is kept anywhere else.

Each core object is a Workspace object of kind ``data.<type>`` at version 1, whose id is the
core's content id with the Workspace's mark (two Workspaces of a Study may hold the same
content). A step keeps one object for its life: proposed, then approved, rejected or superseded
by a transition of that object, each carrying the core's new state. ``based_on`` holds the refs
of the objects the core says it is based on. The core line is kept in ``payload.core`` and the
object in ``payload.data``; neither holds a row of data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from logos_data.objects import KINDS, Seal, Step, Stored
from logos_data.record import MemoryRecord
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import DatasetVersion as PlatformVersion
from management.workspace import objects
from management.workspace.data.tables import ParentUnreadable, parent_table
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record

KIND_PREFIX = "data."
CORE = "core"
SOURCE_PREFIX = "platform:"
SEAL_DECIDED = "seal.decided"
MARK = "~"


@dataclass(frozen=True)
class Actor:
    kind: str  # user or agent
    user_id: UUID | None
    label: str | None = None


def object_id(core_id: str, workspace_id: UUID) -> str:
    return f"{core_id}{MARK}{workspace_id.hex[:8]}"


def core_id(any_id: str) -> str:
    """The core id of a Workspace object id, or the id itself."""
    return any_id.split(MARK, 1)[0]


def object_kind(item: Stored) -> str:
    return KIND_PREFIX + type(item).__name__.lower()


def parse(line: str) -> Stored:
    entry = json.loads(line)
    return KINDS[entry["type"]].model_validate(entry["object"])


class WorkspaceRecord(MemoryRecord):
    """The core's record of one data Workspace for one operation: what the Study Record held,
    and what the operation appends (``new_lines``)."""

    def __init__(self, lines: list[str], raws: dict[str, bytes]) -> None:
        super().__init__()
        self.lines = list(lines)
        self.loaded = len(self.lines)
        self.raws = dict(raws)

    def new_lines(self) -> list[str]:
        return self.lines[self.loaded :]


async def _bytes(file_store, key: str) -> bytes:
    chunks = [chunk async for chunk in file_store.open(key)]
    return b"".join(chunks)


async def load(db: AsyncSession, file_store, workspace: Workspace) -> WorkspaceRecord:
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace.id,
            StudyRecord.object_kind.like(f"{KIND_PREFIX}%"),
        )
        .order_by(StudyRecord.seq.asc())
    )
    lines = [row.payload[CORE] for row in rows if CORE in (row.payload or {})]
    raws: dict[str, bytes] = {}
    for line in lines:
        entry = json.loads(line)
        if entry["type"] != "DatasetVersion":
            continue
        item = entry["object"]
        source = str(item.get("source") or "")
        if item["raw_sha256"] in raws or not source.startswith(SOURCE_PREFIX):
            continue
        platform = await db.get(PlatformVersion, UUID(source.removeprefix(SOURCE_PREFIX)))
        if platform is not None and platform.kind != "raw":
            # an intake or a published version: its table, read as the checks read it
            try:
                raws[item["raw_sha256"]] = await parent_table(db, file_store, platform)
            except ParentUnreadable:
                continue
        elif platform is not None and platform.storage_key:
            raws[item["raw_sha256"]] = await _bytes(file_store, platform.storage_key)
    return WorkspaceRecord(lines, raws)


def _summary(item: Stored) -> str:
    match item:
        case Step():
            names = {
                "proposed": "đề xuất",
                "approved": "đã duyệt",
                "rejected": "bị từ chối",
                "superseded": "bị thay thế",
            }
            learns = item.locality.get("label")
            return (
                f"Bước {item.kind} trên {', '.join(item.columns)}: {names[item.state]}"
                + (f" ({learns})" if learns else "")
                + "."
            )
        case _:
            name = type(item).__name__
            detail = {
                "Finding": lambda: f"{getattr(item, 'check')} / {getattr(item, 'kind')}",
                "CleanVersion": lambda: f"v{getattr(item, 'number')} ({getattr(item, 'branch')})",
                "Verification": lambda: getattr(item, "label"),
                "Constraint": lambda: getattr(item, "kind"),
                "Seal": lambda: f"{getattr(item, 'method')} {getattr(item, 'fraction')}",
            }.get(name)
            return f"{name}: {detail()}." if detail else f"{name}."


async def flush(
    db: AsyncSession, workspace: Workspace, record: WorkspaceRecord, actor: Actor
) -> list[dict[str, Any]]:
    """Write every object the operation appended as records of ``workspace``; returns their
    refs, in order."""
    refs: dict[str, dict[str, Any]] = {}
    roots: dict[str, str] = {}

    def register(item: Stored) -> None:
        if isinstance(item, Step):
            earlier = [b for b in item.based_on if b in roots]
            roots[item.id] = roots[earlier[-1]] if earlier else item.id
            root = roots[item.id]
            refs[item.id] = objects.ref(object_kind(item), object_id(root, workspace.id), 1)
        else:
            refs[item.id] = objects.ref(object_kind(item), object_id(item.id, workspace.id), 1)

    for line in record.lines[: record.loaded]:
        register(parse(line))
    written: list[dict[str, Any]] = []
    for line in record.new_lines():
        item = parse(line)
        register(item)
        ref = refs[item.id]
        data = item.model_dump(mode="json")
        actor_args = {
            "actor_kind": actor.kind,
            "actor_user_id": actor.user_id,
            "actor_label": actor.label,
        }
        if isinstance(item, Step) and roots[item.id] != item.id:
            await objects.transition(
                db,
                workspace.project_id,
                ref["id"],
                1,
                item.state,
                payload={"summary": _summary(item), "data": data, CORE: line},
                **actor_args,
            )
        else:
            status = "proposed" if isinstance(item, Step) else "committed"
            await append_record(
                db,
                workspace.id,
                kind=f"object.{status}",
                payload={"summary": _summary(item), "data": data, CORE: line},
                based_on=[refs[b] for b in item.based_on if b in refs],
                object_id=ref["id"],
                object_kind=ref["kind"],
                version=1,
                status=status,
                **actor_args,
            )
        if isinstance(item, Seal):
            # the Study's seal: from now on the agent's tools that read the outcome may run
            await append_record(
                db,
                workspace.id,
                kind=SEAL_DECIDED,
                payload={"summary": f"Đã niêm phong: {item.method} {item.fraction}."},
                refs=[ref],
                **actor_args,
            )
        written.append(ref)
    return written
