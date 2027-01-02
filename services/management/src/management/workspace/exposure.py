"""What the model may see in a Workspace, and the ledger of what it saw.

The scope comes from the permission of the data, not from a rule of this module: a Workspace whose
dataset is classified ``public`` or ``internal`` is ``open``: tool results and the output of code
reach the model as they are, without the columns of personal data (``personal_columns``), which
the tables leave out. A Workspace that reads a dataset of
any other level, or one whose data is not known yet, is ``strict``: results pass
``CellDisclosure`` and code output passes ``ExecDisclosure``. Data of an open level is
``unread``, and held as ``strict`` holds it, until somebody has read its column names and said
which hold personal data; the turn goes on ``open`` from there. A kind
that reads no dataset holds no row: it reads its own record, the literature, the project's
documents and what an upstream Workspace handed on through its exit, so it is ``open``.

Whatever the scope, every tool result that reaches the model is one ``exposure`` record of the
Study Record: which call, in which scope, on which part of the rows, whether it read the outcome,
the objects it touched, the hash and size of what was sent, and, for a call that read or may have
read the outcome, the columns of the study's data its call or its result names (``columns``). It
never holds a value; what code cannot know (the rows a free command printed) is recorded as unknown
(``None``), never estimated.
What leaves the Workspace (publish, handoff, nomination) is checked at its exit, not here.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any
from uuid import UUID

from logos_agent import CellDisclosure, OpenDisclosure
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.governance import classification
from management.datasets.holdings import SOURCE_PREFIX
from management.datasets.models import DatasetVersion
from management.datasets.personal_columns import Personal, personal_of
from management.workspace import kinds
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import study_reads

OPEN, STRICT = "open", "strict"
UNREAD = "unread"  # open data whose column names nobody has read yet: shown as ``strict`` is
OPEN_LEVELS = frozenset({"public", "internal"})
EXPOSURE = "exposure"
#: The parts of the rows a result can rest on.
FEATURES = "features"  # every row, the outcome kept out
EXPLORATION = "exploration"  # the exploration rows, with the outcome, after the seal
UNSEALED = "unsealed"  # every row, with the outcome, before any seal
RECIPE = "recipe"  # a data Workspace's recipe, one version per revision
DATA_VERSION = "data.datasetversion"  # the data core's ``DatasetVersion`` in the record
DATA_CONTEXT = "data.datacontext"  # the data core's ``DataContext`` in the record


def _named(payload: Mapping[str, Any] | None) -> list[str]:
    """The platform versions a data version or a revision of the record names."""
    data = (payload or {}).get("data") or {}
    source = str(data.get("source") or "")
    found = [source.removeprefix(SOURCE_PREFIX)] if source.startswith(SOURCE_PREFIX) else []
    found += [str(data.get("opened_from_version_id") or "")]
    found += [str(i.get("version_id") or "") for i in data.get("inputs") or []]
    return [x.partition("#")[0] for x in found if x]


async def versions_named(db: AsyncSession, named: Iterable[str]) -> list[DatasetVersion]:
    """The versions of ``named``, in its order."""
    ids: dict[UUID, None] = {}
    for one in named:
        with contextlib.suppress(ValueError):
            ids[UUID(one)] = None
    if not ids:
        return []
    found = await db.scalars(select(DatasetVersion).where(DatasetVersion.id.in_(ids)))
    held = {v.id: v for v in found}
    return [held[i] for i in ids if i in held]


async def versions_now(db: AsyncSession, workspace_id: UUID) -> list[DatasetVersion]:
    """The dataset versions a data Workspace reads now: the one its latest revision was opened
    from, then those it combines, else the newest its record holds."""
    for kind in (RECIPE, DATA_VERSION):
        payload = await db.scalar(
            select(StudyRecord.payload)
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == kind)
            .order_by(StudyRecord.seq.desc())
            .limit(1)
        )
        if found := await versions_named(db, _named(payload)):
            return found
    return []


async def versions_published(db: AsyncSession, workspace_id: UUID) -> list[DatasetVersion]:
    """The versions published from the Workspace's recipe, the columns its steps made included."""
    recipe = select(StudyRecord.object_id).where(
        StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == RECIPE
    )
    made = DatasetVersion.source_details["recipe_object_id"].as_string()
    return list(await db.scalars(select(DatasetVersion).where(made.in_(recipe))))


async def personal_now(db: AsyncSession, workspace: Workspace) -> Personal:
    """What is kept from the models of the data the Workspace reads now."""
    return await personal_of(db, workspace.project_id, await versions_now(db, workspace.id))


async def scope_of(db: AsyncSession, workspace: Workspace) -> str:
    """``open`` when the data the Workspace reads may reach the model, ``unread`` until its column
    names were read, else ``strict``. A kind that reads no dataset has no row to keep from the
    model."""
    if not kinds.kind_of(workspace.kind).reads_datasets:
        return OPEN
    versions = await versions_now(db, workspace.id)
    if not versions:
        return STRICT
    for dataset_id in {v.dataset_id for v in versions}:
        level, _ = await classification(db, dataset_id)
        if level not in OPEN_LEVELS:
            return STRICT
    personal = await personal_of(db, workspace.project_id, versions)
    return UNREAD if personal.unread else OPEN


class ScopedDisclosure:
    """The disclosure of ``context.scope`` as it stands at each call: the scope changes in the
    middle of a turn, when a new table is taken in."""

    def __init__(self, context: Any) -> None:
        self.context = context

    def check(self, payload: Any, *, allowed: frozenset[str] = frozenset()) -> Any:
        if self.context.scope == OPEN:
            return OpenDisclosure().check(payload, allowed=allowed)
        if self.context.min_cell is None:
            raise ValueError("a strict Workspace names the fewest rows a cell may rest on")
        return CellDisclosure(self.context.min_cell).check(payload, allowed=allowed)


async def may_see(app_state, workspace: Workspace, user_id: UUID) -> tuple[dict[str, Any], str]:
    """What a context tells its tools and its runtime: the ``scope`` and, where the Workspace holds
    rows, the fewest a cell may rest on, as its record holds it: the scope may close in a turn.
    Every model comes to the data through here, so names nobody read are read first
    (``data.names``); beside it, what the assistant says of that reading, empty when none ran."""
    read_names = kinds.kind_of("data").read_names
    note = await read_names(app_state, workspace.project_id, user_id, workspace=workspace)
    rule = kinds.kind_of(workspace.kind).min_cell
    async with study_reads(app_state, workspace.id) as db:
        least = None if rule is None else await rule(app_state, db, workspace.id)
        return {"scope": await scope_of(db, workspace), "min_cell": least}, note


def part_of(reads_outcome: bool | None, sealed: bool) -> str | None:
    """The rows a result rests on: ``None`` when the tool does not say (code in the sandbox)."""
    if reads_outcome is None:
        return None
    if not reads_outcome:
        return FEATURES
    return EXPLORATION if sealed else UNSEALED


#: how the columns of a line were found
NAMED = "named in the call or its result"
_WORD = re.compile(r"[^\W\d][\w.\-]*")


def columns_named(names: Iterable[str], *texts: str) -> list[str]:
    """The columns of ``names`` a call's arguments or its result name, as words or quoted. A
    column read without being named (a whole table loaded) is not found: the line says how its
    columns were found (``NAMED``)."""
    words = {w for t in texts for w in _WORD.findall(t)}
    joined = "\n".join(texts)
    return sorted({n for n in names if n in words or f'"{n}"' in joined or f"'{n}'" in joined})


async def study_columns(db: AsyncSession, study_id: UUID) -> list[str]:
    """The columns of every data version the study's record holds."""
    rows = await db.scalars(
        select(StudyRecord.payload)
        .where(StudyRecord.study_id == study_id, StudyRecord.object_kind == DATA_VERSION)
        .execution_options(include_all_runs=True)
    )
    versions = await versions_named(db, [n for payload in rows for n in _named(payload)])
    return sorted({c for v in versions for c in v.column_names or []})


def columns_read(event: Mapping[str, Any], arguments: Any, names: Iterable[str]) -> dict[str, Any]:
    """For a call that read the outcome, or may have (code in the sandbox): the columns it names.
    Empty for a call that reads no outcome."""
    if event.get("reads_outcome") is False:
        return {}
    texts = [str(event.get("sent_text"))]
    if event.get("status") != "refused":  # a refused call ran on nothing: what it was sent only
        texts.append(json.dumps(arguments, ensure_ascii=False, default=str))
    return {"columns": columns_named(names, *texts), "columns_basis": NAMED}


def exposure(
    event: Mapping[str, Any], scope: str, sealed: bool, columns: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The ledger's line for one ``tool.finished`` event: what reached the model, never a value.
    ``columns``: the columns a call that read the outcome names (``columns_read``)."""
    reads = event.get("reads_outcome")
    return {
        "turn_id": event.get("turn_id"),
        "role": event.get("role"),
        "model": event.get("model"),
        "call_id": event.get("call_id"),
        "tool": event.get("tool"),
        "status": event.get("status"),
        "scope": scope,
        "part": part_of(reads, sealed),
        "reads_outcome": reads,
        "refs": list(event.get("refs") or []),
        "rows_shown": event.get("rows_shown"),
        "sent_sha256": event.get("sent_sha256"),
        "sent_bytes": event.get("sent_bytes"),
        "result_sha256": event.get("result_sha256"),
        "discarded": bool(event.get("discarded")),
        **(columns or {}),
    }


async def ledger(db: AsyncSession, workspace_id: UUID) -> dict[str, Any]:
    """The Workspace's exposures, oldest first, with their totals by scope and part."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind == EXPOSURE)
        .order_by(StudyRecord.seq.asc())
    )
    items = [{"seq": r.seq, "at": r.created_at, **(r.payload or {})} for r in rows]
    totals: dict[str, int] = {}
    for item in items:
        for key in (f"scope:{item.get('scope')}", f"part:{item.get('part')}"):
            totals[key] = totals.get(key, 0) + 1
    outcome = sum(1 for i in items if i.get("reads_outcome"))
    return {"exposures": items, "n": len(items), "reads_outcome": outcome, "by": totals}
