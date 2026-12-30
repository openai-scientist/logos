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
    sealed_runs: set[tuple[UUID, str | None]] = field(default_factory=set)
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
        select(StudyRecord.workspace_id, StudyRecord.run_id, StudyRecord.payload)
        .where(StudyRecord.study_id == project_id, StudyRecord.object_kind.in_(_CORE_KINDS))
        .execution_options(include_all_runs=True)
        .order_by(StudyRecord.workspace_id, StudyRecord.seq)
    )
    versions: dict[tuple[UUID, str | None], list[dict[str, Any]]] = {}
    seals: dict[tuple[UUID, str | None], list[dict[str, Any]]] = {}
    outcomes: dict[tuple[UUID, str | None], list[dict[str, Any]]] = {}
    for workspace_id, run_id, payload in rows:
        if workspace_id not in names or "core" not in (payload or {}):
            continue
        entry = json.loads(payload["core"])
        item = entry["object"]
        scope = (workspace_id, run_id)
        match entry["type"]:
            case "DatasetVersion":
                versions.setdefault(scope, []).append(item)
            case "Seal":
                seals.setdefault(scope, []).append(item)
            case "Constraint" if item.get("kind") == "outcome":
                outcomes.setdefault(scope, []).append(item)
    held: dict[str, Holding] = {}
    for scope, found in versions.items():
        workspace_id, _run_id = scope
        for version in found:
            source = str(version.get("source") or "")
            if not source.startswith(SOURCE_PREFIX):
                continue
            entry = held.setdefault(source.removeprefix(SOURCE_PREFIX).partition("#")[0], Holding())
            decided = [
                s
                for s in seals.get(scope, [])
                if s.get("raw_sha256") == version["raw_sha256"]
                or s.get("tier1_sha256") == version["tier1_sha256"]
            ]
            sealed = {s["id"] for s in decided if s.get("method") != "none"}
            if sealed:
                entry.sealed[workspace_id] = names[workspace_id]
                entry.sealed_runs.add(scope)
                read_as = source.removeprefix(SOURCE_PREFIX).partition("#")[0]
                replaced = {b for s in seals.get(scope, []) for b in s.get("based_on") or []}
                _, before = entry.seals.get(workspace_id, (read_as, set()))
                entry.seals[workspace_id] = (read_as, before | (sealed - replaced))
                continue
            if decided:
                # the researcher settled that no rows are kept aside: nothing is sealed, and no
                # seal is still to come that the outcome would have to wait for
                continue
            for o in outcomes.get(scope, []):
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
        entry.sealed_runs |= held[str(intake)].sealed_runs
        entry.seals |= held[str(intake)].seals
    return held
