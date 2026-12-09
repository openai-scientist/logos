"""The data core's study record kept in the platform's Study Record.

The core is a library with a synchronous record port. Before an operation, the objects a data
Workspace holds are read from the Study Record into a ``WorkspaceRecord`` (with the raw bytes of
its data versions from the file store); the core runs on it in a thread; then every object it
appended becomes a record of the Workspace, in order, chained into the audit log. So the Study
Record is the only record: nothing of the core is kept anywhere else.

Each core object is a Workspace object of kind ``data.<type>`` at version 1, whose id is the
core's content id with the Workspace's mark (two Workspaces of a Study may hold the same
content). A feature keeps one object for its life: proposed, then approved or rejected by a
transition of that object, each carrying the core's new state; steps are not core objects, the
Working Revision (the ``recipe`` object) keeps them. A new claim of a feature or a pattern
("đã hiệu chỉnh") is a new version of its object, the version before it superseded.
``based_on`` holds the refs of the objects the core says it is based on. The core line is kept
in ``payload.core`` and the object in ``payload.data``; neither holds a row of data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from logos_data.explore import CLAIMS
from logos_data.objects import (
    KINDS,
    Feature,
    Multiverse,
    NumberWarning,
    Pattern,
    PhaseEntered,
    PhaseSummary,
    Seal,
    Stored,
)
from logos_data.objects import DatasetVersion as CoreVersion
from logos_data.record import MemoryRecord
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion as PlatformVersion
from management.workspace import objects
from management.workspace.data.tables import ParentUnreadable, cached_parent
from management.workspace.models import StudyRecord, Workspace
from management.workspace.objects import OFFICIAL
from management.workspace.record import append_record

KIND_PREFIX = "data."
CORE = "core"
SOURCE_PREFIX = "platform:"
SEAL_DECIDED = "seal.decided"
#: The Study Record's own records of a change of phase, beside the core objects that hold it.
PHASE_ENTERED = "phase.entered"
PHASE_SUMMARY = "phase.summary"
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
    and what the operation appends (``new_lines``). ``steps``: the steps of the latest Working
    Revision (None when the Workspace was not opened from a dataset version) and
    ``opened_from`` its dataset version (``parent_table``: its table, when the core does not
    hold it yet); an operation that changes the steps sets ``change``, and the steps are
    committed as the next revision."""

    def __init__(
        self,
        lines: list[str],
        raws: dict[str, bytes],
        steps: list[dict[str, Any]] | None = None,
        opened_from: str | None = None,
    ) -> None:
        super().__init__()
        self.lines = list(lines)
        self.loaded = len(self.lines)
        self.raws = dict(raws)
        self.steps = None if steps is None else [dict(s) for s in steps]
        self.opened_from = opened_from
        self.outcome: str | None = None  # the revision's outcome
        self.purpose: str | None = None  # the Workspace's purpose, from its opening
        self.parent_table: bytes | None = None  # read when the core holds no layer 1 of it yet
        self.change: str | None = None

    def new_lines(self) -> list[str]:
        return self.lines[self.loaded :]


async def _bytes(file_store, key: str) -> bytes:
    try:
        chunks = [chunk async for chunk in file_store.open(key)]
    except FileNotFoundError as error:
        raise APIError(
            409,
            "DATASET_FILE_MISSING",
            "The file of this dataset version is no longer in storage; upload it again.",
        ) from error
    return b"".join(chunks)


async def load(db: AsyncSession, app_state, workspace: Workspace) -> WorkspaceRecord:
    """The core record of ``workspace``; a parent's table comes from the cache by hash, so a
    call does not build the Intake again from its raw file."""
    file_store = app_state.file_store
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
                raws[item["raw_sha256"]] = await cached_parent(app_state, db, platform)
            except ParentUnreadable:
                continue
        elif platform is not None and platform.storage_key:
            raws[item["raw_sha256"]] = await _bytes(file_store, platform.storage_key)
    return WorkspaceRecord(lines, raws)


#: Core objects whose later versions are the same Workspace object: its life (proposed, then
#: approved or rejected) by transitions, a new claim ("đã hiệu chỉnh") by a new version.
LINEAGES = (Feature, Pattern)
STATES = {
    "proposed": "đề xuất",
    "approved": "đã duyệt",
    "rejected": "bị từ chối",
}


def _summary(item: Stored) -> str:
    match item:
        case Feature():
            return (
                f"Đặc trưng {item.name} = {item.formula}: {STATES[item.state]} ({item.label}; "
                f"{CLAIMS[item.claim]}; {item.runs} lần chạy, {item.looks} lần nhìn outcome)."
            )
        case Pattern():
            return (
                f"Mẫu hình trên {', '.join(item.columns)}: {CLAIMS[item.claim]}; "
                f"{item.runs} lần chạy, {item.looks} lần nhìn outcome."
            )
        case NumberWarning():
            return f"Cảnh báo: số không có trong bằng chứng được trích: {', '.join(item.numbers)}."
        case PhaseEntered():
            moved = f" from {item.from_phase}" if item.from_phase else ""
            why = f": {item.reason}" if item.reason else ""
            return f"Entered phase {item.phase}{moved} ({item.by}){why}."
        case PhaseSummary():
            left = f"; still open: {'; '.join(item.open)}" if item.open else ""
            return f"Summary of phase {item.phase}: {item.text}{left}"
        case Multiverse():
            return (
                f"Multiverse làm sạch: {len(item.universes)}/{item.combinations} tổ hợp, "
                f"{len(item.limitations)} giới hạn."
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


@dataclass
class _Life:
    """Where an object of a lineage is: its Workspace object, version and status."""

    kind: str
    root: str
    version: int
    status: str
    claim: str | None


def _place(item: Stored, lives: dict[str, _Life]) -> tuple[str, _Life, _Life | None]:
    """What ``item`` is in the Study Record: a new object (``create``), the next step of the life
    of its version (``transition``), or a new version of its object (``version``); and the place
    of the version of the same lineage it follows."""
    kind = type(item).__name__
    claim = getattr(item, "claim", None)
    status = getattr(item, "state", "proposed")
    if not isinstance(item, LINEAGES):
        return "create", _Life(kind, item.id, 1, "committed", None), None
    earlier = [b for b in item.based_on if b in lives and lives[b].kind == kind]
    if not earlier:
        first = "committed" if isinstance(item, Pattern) else status
        return "create", _Life(kind, item.id, 1, first, claim), None
    before = lives[earlier[-1]]
    if claim != before.claim:
        return "version", _Life(kind, before.root, before.version + 1, "committed", claim), before
    return "transition", _Life(kind, before.root, before.version, status, claim), before


async def flush(
    db: AsyncSession, workspace: Workspace, record: WorkspaceRecord, actor: Actor
) -> list[dict[str, Any]]:
    """Write every object the operation appended as records of ``workspace``; returns their
    refs, in order."""
    lives: dict[str, _Life] = {}
    refs: dict[str, dict[str, Any]] = {}

    def ref(item: Stored, life: _Life) -> dict[str, Any]:
        return objects.ref(object_kind(item), object_id(life.root, workspace.id), life.version)

    versions: list[tuple[str, int]] = []
    for line in record.lines[: record.loaded]:
        item = parse(line)
        lives[item.id] = _place(item, lives)[1]
        refs[item.id] = ref(item, lives[item.id])
        if isinstance(item, CoreVersion):
            versions.append((refs[item.id]["id"], 1))
    written: list[dict[str, Any]] = []
    actor_args = {
        "actor_kind": actor.kind,
        "actor_user_id": actor.user_id,
        "actor_label": actor.label,
    }
    for line in record.new_lines():
        item = parse(line)
        action, life, previous = _place(item, lives)
        lives[item.id] = life
        mine = refs[item.id] = ref(item, life)
        payload = {"summary": _summary(item), "data": item.model_dump(mode="json"), CORE: line}
        if action == "transition":
            await objects.transition(
                db, workspace.project_id, mine["id"], life.version, life.status, payload=payload,
                **actor_args,
            )  # fmt: skip
        else:
            await append_record(
                db,
                workspace.id,
                kind=f"object.{life.status}",
                payload=payload,
                based_on=[refs[b] for b in item.based_on if b in refs],
                object_id=mine["id"],
                object_kind=mine["kind"],
                version=life.version,
                status=life.status,
                **actor_args,
            )
            if action == "version" and previous is not None and previous.status in OFFICIAL:
                await objects.transition(
                    db, workspace.project_id, mine["id"], previous.version, "superseded",
                    payload={"summary": f"Thay bằng phiên bản {life.version}."}, **actor_args,
                )  # fmt: skip
        if isinstance(item, CoreVersion) and (mine["id"], 1) not in versions:
            # a new data version: what rests on the older ones is stale (nothing runs again)
            await objects._mark_stale(db, workspace.project_id, list(versions), mine)
            versions.append((mine["id"], 1))
        if isinstance(item, Seal):
            # the Study's seal: from now on the agent's tools that read the outcome may run
            await append_record(
                db,
                workspace.id,
                kind=SEAL_DECIDED,
                payload={"summary": f"Đã niêm phong: {item.method} {item.fraction}."},
                refs=[mine],
                **actor_args,
            )
        if isinstance(item, PhaseEntered | PhaseSummary):
            # the change of phase as the Study Record names it: the current phase is the
            # phase of the last ``phase.entered``
            await append_record(
                db,
                workspace.id,
                kind=PHASE_ENTERED if isinstance(item, PhaseEntered) else PHASE_SUMMARY,
                payload={"summary": payload["summary"], **item.model_dump(mode="json")},
                refs=[mine],
                **actor_args,
            )
        written.append(mine)
    return written
