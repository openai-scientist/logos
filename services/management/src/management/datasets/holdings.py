"""Read dataset seals and outcomes without opening data files."""

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import DatasetVersion
from management.workspace.models import StudyRecord, Workspace

SOURCE_PREFIX = "platform:"
_CORE_KINDS = ("data.datasetversion", "data.seal", "data.constraint")


@dataclass
class Holding:
    """How the data Workspaces of the project hold one dataset version."""

    sealed: dict[UUID, str] = field(default_factory=dict)  # workspace id -> its name
    #: by those Workspaces: the version id each reads it as, and the seals that keep its rows
    seals: dict[UUID, tuple[str, set[str]]] = field(default_factory=dict)
    #: outcome columns declared (not yet behind a seal) in Workspaces that hold the version
    outcomes: set[str] = field(default_factory=set)


async def holdings(db: AsyncSession, project_id: UUID) -> dict[str, Holding]:
    """By platform version id: which data Workspaces sealed it, read from their records without
    reading a table."""
    names = {
        w.id: w.name
        for w in await db.scalars(
            select(Workspace).where(Workspace.project_id == project_id, Workspace.kind == "data")
        )
    }
    if not names:
        return {}
    rows = await db.execute(
        select(StudyRecord.workspace_id, StudyRecord.payload)
        .where(StudyRecord.study_id == project_id, StudyRecord.object_kind.in_(_CORE_KINDS))
        .order_by(StudyRecord.workspace_id, StudyRecord.seq)
    )
    versions: dict[UUID, list[dict[str, Any]]] = {}
    seals: dict[UUID, list[dict[str, Any]]] = {}
    outcomes: dict[UUID, list[dict[str, Any]]] = {}
    for workspace_id, payload in rows:
        if workspace_id not in names or "core" not in (payload or {}):
            continue
        entry = json.loads(payload["core"])
        item = entry["object"]
        match entry["type"]:
            case "DatasetVersion":
                versions.setdefault(workspace_id, []).append(item)
            case "Seal":
                seals.setdefault(workspace_id, []).append(item)
            case "Constraint" if item.get("kind") == "outcome":
                outcomes.setdefault(workspace_id, []).append(item)
    held: dict[str, Holding] = {}
    for workspace_id, found in versions.items():
        for version in found:
            source = str(version.get("source") or "")
            if not source.startswith(SOURCE_PREFIX):
                continue
            entry = held.setdefault(source.removeprefix(SOURCE_PREFIX).partition("#")[0], Holding())
            mine = seals.get(workspace_id, [])
            replaced = {b for s in mine for b in s.get("based_on") or []}
            unsealing = {s["id"] for s in mine if s.get("method") == "none"}
            sealed = {
                s["id"]
                for s in mine
                if s.get("raw_sha256") == version["raw_sha256"]
                or s.get("tier1_sha256") == version["tier1_sha256"]
            }
            if sealed:
                entry.sealed[workspace_id] = names[workspace_id]
                read_as = source.removeprefix(SOURCE_PREFIX).partition("#")[0]
                entry.seals[workspace_id] = (read_as, sealed - replaced - unsealing)
                continue
            for o in outcomes.get(workspace_id, []):
                if version["id"] in (o.get("based_on") or []) and o.get("columns"):
                    entry.outcomes.add(o["columns"][0])
    # a raw file holds the rows of its intake: sealed there, it is read as the intake is
    intakes = [UUID(i) for i, entry in held.items() if entry.sealed]
    for intake, raw in await db.execute(
        select(DatasetVersion.id, DatasetVersion.parent_version_id)
        .where(DatasetVersion.id.in_(intakes), DatasetVersion.kind == "intake")
    ):  # fmt: skip
        entry = held.setdefault(str(raw), Holding())
        entry.sealed |= held[str(intake)].sealed
        entry.seals |= held[str(intake)].seals
    return held
