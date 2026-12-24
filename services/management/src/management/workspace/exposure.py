"""What the model may see in a Workspace, and the ledger of what it saw.

The scope comes from the permission of the data, not from a rule of this module: a Workspace whose
dataset is classified ``public`` or ``internal`` is ``open``: tool results and the output of code
reach the model as they are. A Workspace that reads a dataset of any other level, or one whose
data is not known yet, is ``strict``: results pass ``CellDisclosure`` and code output passes
``ExecDisclosure``. A dataset of an open level that holds a column of personal data the project
masks (``holds_personal``) is ``strict`` too: a label alone keeps nothing from the model. A kind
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

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.governance import classification
from management.datasets.models import DatasetVersion
from management.datasets.personal_columns import stored_overrides
from management.datasets.preview import guess_personal_column
from management.projects.settings_service import effective_section
from management.workspace import kinds
from management.workspace.data.store import SOURCE_PREFIX
from management.workspace.models import StudyRecord, Workspace

OPEN, STRICT = "open", "strict"
OPEN_LEVELS = frozenset({"public", "internal"})
EXPOSURE = "exposure"
TOOL_FINISHED = "tool.finished"
#: The parts of the rows a result can rest on.
FEATURES = "features"  # every row, the outcome kept out
EXPLORATION = "exploration"  # the exploration rows, with the outcome, after the seal
UNSEALED = "unsealed"  # every row, with the outcome, before any seal
DATA_VERSION = "data.datasetversion"  # the data core's ``DatasetVersion`` in the record


async def scope_of(db: AsyncSession, workspace: Workspace) -> str:
    """``open`` when the data the Workspace reads may reach the model, else ``strict``: the newest
    dataset version its record holds names the platform version it was read from. A kind that
    reads no dataset has no row to keep from the model."""
    if not kinds.kind_of(workspace.kind).reads_datasets:
        return OPEN
    row = await db.scalar(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace.id, StudyRecord.object_kind == DATA_VERSION)
        .order_by(StudyRecord.seq.desc())
        .limit(1)
    )
    source = str(((row.payload or {}).get("data") or {}).get("source") or "") if row else ""
    if not source.startswith(SOURCE_PREFIX):
        return STRICT
    try:
        version = await db.get(DatasetVersion, UUID(source.removeprefix(SOURCE_PREFIX)))
    except ValueError:
        return STRICT
    if version is None:
        return STRICT
    level, _ = await classification(db, version.dataset_id)
    if level not in OPEN_LEVELS:
        return STRICT
    return STRICT if await holds_personal(db, workspace.project_id, version) else OPEN


async def holds_personal(db: AsyncSession, project_id: UUID, version: DatasetVersion) -> bool:
    """Whether the version has a column of personal data the project keeps from view: decided
    ``personal`` by a person, or not decided and named like one or holding values that read as
    personal at upload (``personal_values``). Such a column keeps the
    Workspace ``strict`` whatever the dataset's level, so its values never reach the model."""
    data = await effective_section(db, project_id, "data")
    if not (data.get("pii") and data.get("mask")):
        return False
    decided = await stored_overrides(db, version.dataset_id)
    # what was scanned on the version and on each it comes from, up to the original
    scanned: set[str] = set()
    seen: DatasetVersion | None = version
    while seen is not None:
        scanned |= set(seen.personal_values or [])
        if seen.output_sha256:
            # the upload profile reads every cell of each column, not the first rows only
            scanned |= await _profiled_personal(db, seen.output_sha256)
        elif seen.package_sha256:
            scanned |= await _profiled_personal(db, seen.package_sha256)
        parent = seen.parent_version_id
        seen = await db.get(DatasetVersion, parent) if parent is not None else None
    return any(
        decided.get(name, guess_personal_column(name) or name in scanned)
        for name in version.column_names or []
    )


async def _profiled_personal(db: AsyncSession, table_sha256: str) -> set[str]:
    """The columns the upload profile's personal-data scan found in a table, if it ran."""
    from management.datasets import profiling

    row = (await profiling.current_checks(db, table_sha256)).get("privacy")
    if row is None or row.status != "done" or not row.result:
        return set()
    return set((row.result.get("columns") or {}).keys())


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
        select(StudyRecord.payload).where(
            StudyRecord.study_id == study_id, StudyRecord.object_kind == DATA_VERSION
        )
    )
    ids: set[UUID] = set()
    for payload in rows:
        source = str(((payload or {}).get("data") or {}).get("source") or "")
        if source.startswith(SOURCE_PREFIX):
            try:
                ids.add(UUID(source.removeprefix(SOURCE_PREFIX)))
            except ValueError:
                continue
    if not ids:
        return []
    versions = await db.scalars(select(DatasetVersion).where(DatasetVersion.id.in_(ids)))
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
