"""What the team's writer reads of a study: the research package a link pinned, and what the
Workspaces recorded of it that the package does not carry."""

from __future__ import annotations

import base64
import json
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.sessions import as_utc
from management.workspace import objects
from management.workspace.data.lifecycle import PUBLISHED
from management.workspace.execution.service import PACKAGE
from management.workspace.exposure import DATA_CONTEXT, DATA_VERSION
from management.workspace.models import StudyRecord, Workspace
from management.workspace.writing import service


async def package_at(
    db: AsyncSession, project_id: UUID, object_id: str, version: int
) -> dict[str, Any] | None:
    """One research package of a project: its files (text, and the drawn figures as bytes), its
    title and where it came from; None when the object is no research package."""
    row = await objects.creation(db, project_id, object_id, version)
    if row is None or row.object_kind != PACKAGE:
        return None
    # as this Workspace may be told it: checked against its hashes, and without the values of a
    # column marked as personal, for a model reads what is built from it
    told = await service.package_at(db, project_id, object_id, version)
    service.ensure_usable(told)
    data = row.payload["data"]
    binary = set(data.get("binary") or [])
    files = {**(data.get("files") or {}), "contents.json": json.dumps(told["contents"])}
    return {
        "object_id": row.object_id,
        "version": int(row.version or 1),
        "source_workspace_id": str(row.workspace_id),
        "run_id": row.run_id,
        "title": data.get("title"),
        "sha256": data.get("sha256"),
        "contents": told["contents"],
        "files": {name: body for name, body in files.items() if name not in binary},
        "figures": {
            name: base64.b64decode(body)
            for name, body in files.items()
            if name in binary and name.startswith("figures/")
        },
    }


async def recorded(db: AsyncSession, project_id: UUID, package: dict[str, Any]) -> dict[str, Any]:
    """What the Workspaces recorded and the package does not carry (``bridge.build``'s
    arguments): when the designs the package ran were locked, when Execution's first run
    started, which designs were locked again after it, when the sealed rows were opened, how
    many rows the source file held when the Data Workspace read it, and what that Workspace
    settled of the data's context. The paper says the plan was locked before the first run, and
    that no row was removed since."""
    products = (package["contents"].get("trace") or {}).get("products") or []
    designs = [
        (str(p["ref"]["object_id"]), int(p["ref"]["version"]))
        for p in products
        if p.get("kind") == "design.protocol" and (p.get("ref") or {}).get("object_id")
    ]
    in_project = select(Workspace.id).where(Workspace.project_id == project_id)

    async def first(kind: str) -> datetime | None:
        at = await db.scalar(
            select(func.min(StudyRecord.created_at)).where(
                StudyRecord.workspace_id == UUID(str(package["source_workspace_id"])),
                StudyRecord.workspace_id.in_(in_project),
                StudyRecord.kind == kind,
                *([StudyRecord.run_id == run] if (run := package.get("run_id")) else []),
            )
        )
        return None if at is None else as_utc(at)

    commits = {
        object_id: [
            as_utc(at)
            for at in await db.scalars(
                select(StudyRecord.created_at)
                .where(
                    StudyRecord.workspace_id.in_(in_project),
                    StudyRecord.kind == "object.committed",
                    StudyRecord.object_id == object_id,
                    StudyRecord.version <= version,
                )
                .order_by(StudyRecord.created_at)
            )
        ]
        for object_id, version in designs
    }
    started = await first("execution.run_started")
    data = next(
        (
            p["ref"]
            for p in products
            if p.get("kind") == "data.version" and (p.get("ref") or {}).get("workspace_id")
        ),
        {},
    )
    read_in = UUID(str(data["workspace_id"])) if data else None
    # the Workspace may have read other tables since, and in other Runs at the same time
    published = None
    if data.get("publication_id"):
        published = await db.scalar(
            select(StudyRecord).where(
                StudyRecord.workspace_id == read_in,
                StudyRecord.kind == PUBLISHED,
                StudyRecord.payload["dataset_version_id"].as_string()
                == str(data["publication_id"]),
            )
        )

    async def newest(kind: str) -> dict[str, Any]:
        """The newest version of one kind of object the Data Workspace holds."""
        payload = await db.scalar(
            select(StudyRecord.payload)
            .where(
                StudyRecord.workspace_id == read_in,
                StudyRecord.workspace_id.in_(in_project),
                StudyRecord.object_kind == kind,
                *([] if published is None else [StudyRecord.seq < published.seq]),
                *(
                    [StudyRecord.run_id == published.run_id]
                    if published and published.run_id
                    else []
                ),
            )
            .order_by(StudyRecord.seq.desc())
            .limit(1)
        )
        return (payload or {}).get("data") or {}

    return {
        **lock_times(commits, started),
        "opened_at": await first("execution.seal_opened"),
        "source_rows": (await newest(DATA_VERSION)).get("rows"),
        "data_context": await newest(DATA_CONTEXT),
    }


def lock_times(commits: dict[str, list[datetime]], started: datetime | None) -> dict[str, Any]:
    """The lock of the plan the runs started under, and the designs locked again after the first
    run: a design's lock is its last commit before that run (its first when none came before)."""
    if not commits or not all(commits.values()):
        return {"locked_at": None, "started_at": started, "relocked": []}
    before = {
        d: [t for t in times if started is None or t <= started] for d, times in commits.items()
    }
    return {
        "locked_at": max(b[-1] if b else commits[d][0] for d, b in before.items()),
        "started_at": started,
        "relocked": [
            {"design": d, "at": t}
            for d, times in commits.items()
            for t in times[max(len(before[d]), 1) :]
        ],
    }
