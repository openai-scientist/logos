"""Project Explore: Data Formulator over the dataset versions of a project's library.

The same answer engine as the data Workspace's (``workspace.data.formulator``), outside every
workflow. What it may read of a version follows the seal:

- a version sealed in no data Workspace: every row and column, no Look (the outcome a Workspace
  declared for it before sealing is left out);
- a version sealed in exactly one Workspace: that Workspace's exploration rows, through its
  ``SealGate``, with the outcome when its gate allows it; the read is a Look in that Workspace's
  study record (check ``explore_project``);
- a version sealed in several Workspaces: refused (409 SEALED_IN_SEVERAL): the exploration part of
  one is the confirmation part of another.
"""

from __future__ import annotations

import io
import json
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_data.layers import ReadError, read_file
from logos_data.rebuild import table_from_bytes
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import Dataset, DatasetVersion
from management.explore.models import (
    ProjectExploreSession,
    ProjectExploreStep,
    ProjectExploreThread,
)
from management.infra.file_store import FileStore
from management.workspace.data import formulator
from management.workspace.data.jobs import KNOWN, jobs_of, refusal
from management.workspace.data.store import CORE, SOURCE_PREFIX, Actor
from management.workspace.data.tables import ParentUnreadable, parent_table
from management.workspace.models import StudyRecord, Workspace

#: The check an exploration of the project is recorded under, as a Look in a Workspace's record.
LOOK_CHECK = "explore_project"
MAX_VERSIONS = 5
LABEL = "khám phá"
_CORE_KINDS = ("data.datasetversion", "data.seal", "data.constraint")


@dataclass
class Holding:
    """How the data Workspaces of the project hold one dataset version."""

    sealed: dict[UUID, str] = field(default_factory=dict)  # workspace id -> its name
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
        if workspace_id not in names or CORE not in (payload or {}):
            continue
        entry = json.loads(payload[CORE])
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
            entry = held.setdefault(source.removeprefix(SOURCE_PREFIX), Holding())
            sealed = any(
                s.get("raw_sha256") == version["raw_sha256"]
                or s.get("tier1_sha256") == version["tier1_sha256"]
                for s in seals.get(workspace_id, [])
            )
            if sealed:
                entry.sealed[workspace_id] = names[workspace_id]
                continue
            for o in outcomes.get(workspace_id, []):
                if version["id"] in (o.get("based_on") or []) and o.get("columns"):
                    entry.outcomes.add(o["columns"][0])
    return held


async def unreadable(db: AsyncSession, store: FileStore, version: DatasetVersion) -> str | None:
    """Why a platform-stored version cannot be read now (None when it can)."""
    if version.storage != "platform":
        return "PLATFORM_STORAGE_REQUIRED"
    if version.kind == "raw":
        found = bool(version.storage_key) and await store.exists(version.storage_key)
        return None if found else "DATASET_FILE_MISSING"
    key = version.storage_key
    if version.kind == "intake":
        # an intake keeps no file: its table is built again from its raw file
        raw = await db.get(DatasetVersion, version.parent_version_id)
        key = None if raw is None else raw.storage_key
    return None if key and await store.exists(key) else "PARENT_UNREADABLE"


async def sources(db: AsyncSession, store: FileStore, project_id: UUID) -> list[dict[str, Any]]:
    """Every platform-stored dataset version of the project, latest first within a dataset."""
    datasets = (
        await db.scalars(
            select(Dataset)
            .where(Dataset.project_id == project_id, Dataset.approval_status != "rejected")
            .order_by(func.lower(Dataset.name), Dataset.id)
        )
    ).all()
    held = await holdings(db, project_id)
    out: list[dict[str, Any]] = []
    for dataset in datasets:
        versions = (
            await db.scalars(
                select(DatasetVersion)
                .where(
                    DatasetVersion.dataset_id == dataset.id,
                    DatasetVersion.storage == "platform",
                    DatasetVersion.status != "withdrawn",
                )
                .order_by(DatasetVersion.created_at.desc(), DatasetVersion.version_number.desc())
            )
        ).all()
        for v in versions:
            reason = await unreadable(db, store, v)
            out.append(
                {
                    "dataset_id": dataset.id,
                    "dataset_name": dataset.name,
                    "version_id": v.id,
                    "version_label": f"{v.kind} v{v.version_number}",
                    "rows": v.row_count,
                    "columns": len(v.column_names or []),
                    "source_kind": v.kind,
                    "readable": reason is None,
                    "reason": reason,
                    "sealed_in": [
                        {"workspace_id": w, "workspace_name": n}
                        for w, n in sorted(
                            held.get(str(v.id), Holding()).sealed.items(), key=lambda x: x[1]
                        )
                    ],
                }
            )
    return out


# ---- threads --------------------------------------------------------------------------------


def step_item(step: ProjectExploreStep) -> dict[str, Any]:
    return {
        "id": step.id,
        "thread_id": step.thread_id,
        "parent_step_id": step.parent_step_id,
        "question": step.question,
        "status": step.status,
        "message": step.message,
        "code": step.code,
        "rows": step.rows or [],
        # no column for it: rows held back leave row_count above zero with no row kept
        "rows_hidden": step.status == "ok" and not step.rows and (step.row_count or 0) > 0,
        "row_count": step.row_count,
        "columns": step.columns or [],
        "chart": step.chart,
        "refined_goal": step.refined_goal,
        "explanation": step.explanation,
        "part": step.part,
        "rows_read": step.rows_read,
        "with_outcome": step.with_outcome,
        "label": LABEL if step.with_outcome else None,
        "tables": step.tables,
        "df_version": step.df_version,
        "created_at": step.created_at,
        "created_by": step.created_by,
    }


def thread_item(
    thread: ProjectExploreThread,
    step_count: int,
    last_step_at: datetime | None,
    versions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": thread.id,
        "session_id": thread.session_id,
        "title": thread.title,
        "created_at": thread.created_at,
        "created_by": thread.created_by,
        "step_count": step_count,
        "last_step_at": last_step_at,
        # a copy of the session's data, kept for one release
        "dataset_version_ids": [UUID(v) for v in (versions or thread.dataset_version_ids)],
    }


async def _counts(db: AsyncSession, thread_ids: list[UUID]) -> dict[UUID, tuple[int, datetime]]:
    if not thread_ids:
        return {}
    rows = await db.execute(
        select(
            ProjectExploreStep.thread_id,
            func.count(ProjectExploreStep.id),
            func.max(ProjectExploreStep.created_at),
        )
        .where(ProjectExploreStep.thread_id.in_(thread_ids))
        .group_by(ProjectExploreStep.thread_id)
    )
    return {thread_id: (n, last) for thread_id, n, last in rows}


async def _thread_items(
    db: AsyncSession, found: list[ProjectExploreThread]
) -> list[dict[str, Any]]:
    counts = await _counts(db, [t.id for t in found])
    held = {
        s.id: s.dataset_version_ids
        for s in await db.scalars(
            select(ProjectExploreSession).where(
                ProjectExploreSession.id.in_({t.session_id for t in found})
            )
        )
    }
    return [thread_item(t, *counts.get(t.id, (0, None)), held.get(t.session_id)) for t in found]


async def threads(
    db: AsyncSession, project_id: UUID, session_id: UUID | None = None
) -> list[dict[str, Any]]:
    """The project's threads, newest first; of one session with ``session_id``."""
    query = select(ProjectExploreThread).where(ProjectExploreThread.project_id == project_id)
    if session_id is not None:
        query = query.where(ProjectExploreThread.session_id == session_id)
    found = (
        await db.scalars(
            query.order_by(ProjectExploreThread.created_at.desc(), ProjectExploreThread.id.desc())
        )
    ).all()
    return await _thread_items(db, list(found))


async def item_of(db: AsyncSession, thread: ProjectExploreThread) -> dict[str, Any]:
    return (await _thread_items(db, [thread]))[0]


async def thread_of(db: AsyncSession, project_id: UUID, thread_id: UUID) -> ProjectExploreThread:
    thread = await db.get(ProjectExploreThread, thread_id)
    if thread is None or thread.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Thread was not found")
    return thread


async def versions_of(
    db: AsyncSession, project_id: UUID, ids: list[UUID], *, minimum: int = 1
) -> list[tuple[DatasetVersion, Dataset]]:
    """The versions of this project in the order given; 404 for one of another project, 422 for a
    count outside ``minimum``..5, a repeat, or a version not stored on the platform."""
    if not minimum <= len(ids) <= MAX_VERSIONS or len(set(ids)) != len(ids):
        raise APIError(
            422,
            "VALIDATION_ERROR",
            f"Choose between {minimum} and {MAX_VERSIONS} different dataset versions",
        )
    found: list[tuple[DatasetVersion, Dataset]] = []
    for version_id in ids:
        version = await db.get(DatasetVersion, version_id)
        dataset = None if version is None else await db.get(Dataset, version.dataset_id)
        if version is None or dataset is None or dataset.project_id != project_id:
            raise APIError(404, "NOT_FOUND", "Dataset version was not found")
        if version.storage != "platform":
            raise APIError(
                422, "PLATFORM_STORAGE_REQUIRED", "Only a version stored on the platform"
            )
        found.append((version, dataset))
    return found


# ---- sessions -------------------------------------------------------------------------------


async def session_of(db: AsyncSession, project_id: UUID, session_id: UUID) -> ProjectExploreSession:
    session = await db.get(ProjectExploreSession, session_id)
    if session is None or session.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Session was not found")
    return session


async def session_items(
    db: AsyncSession, found: list[ProjectExploreSession]
) -> list[dict[str, Any]]:
    """Each session with its thread and step counts and the time of its last activity."""
    ids = [s.id for s in found]
    threads_by: dict[UUID, tuple[int, datetime | None]] = {}
    steps_by: dict[UUID, tuple[int, datetime | None]] = {}
    if ids:
        for sid, n, last in await db.execute(
            select(
                ProjectExploreThread.session_id,
                func.count(ProjectExploreThread.id),
                func.max(ProjectExploreThread.created_at),
            )
            .where(ProjectExploreThread.session_id.in_(ids))
            .group_by(ProjectExploreThread.session_id)
        ):
            threads_by[sid] = (n, last)
        for sid, n, last in await db.execute(
            select(
                ProjectExploreThread.session_id,
                func.count(ProjectExploreStep.id),
                func.max(ProjectExploreStep.created_at),
            )
            .join(ProjectExploreStep, ProjectExploreStep.thread_id == ProjectExploreThread.id)
            .where(ProjectExploreThread.session_id.in_(ids))
            .group_by(ProjectExploreThread.session_id)
        ):
            steps_by[sid] = (n, last)
    out = []
    for s in found:
        n_threads, thread_at = threads_by.get(s.id, (0, None))
        n_steps, step_at = steps_by.get(s.id, (0, None))
        moments = [m for m in (s.created_at, thread_at, step_at) if m is not None]
        out.append(
            {
                "id": s.id,
                "title": s.title,
                "created_at": s.created_at,
                "created_by": s.created_by,
                "last_activity_at": max(moments, key=_naive),
                "dataset_version_ids": [UUID(v) for v in s.dataset_version_ids],
                "thread_count": n_threads,
                "step_count": n_steps,
            }
        )
    return out


def _naive(moment: datetime) -> datetime:
    return moment.replace(tzinfo=None)


async def sessions(db: AsyncSession, project_id: UUID) -> list[dict[str, Any]]:
    found = (
        await db.scalars(
            select(ProjectExploreSession)
            .where(ProjectExploreSession.project_id == project_id)
            .order_by(ProjectExploreSession.created_at.desc(), ProjectExploreSession.id.desc())
        )
    ).all()
    items = await session_items(db, list(found))
    return sorted(items, key=lambda i: _naive(i["last_activity_at"]), reverse=True)


async def create_session(
    db: AsyncSession, project_id: UUID, title: str | None, ids: list[UUID], by: UUID
) -> ProjectExploreSession:
    await versions_of(db, project_id, ids, minimum=0)
    title = (title or "").strip()
    if not title:
        have = await db.scalar(
            select(func.count(ProjectExploreSession.id)).where(
                ProjectExploreSession.project_id == project_id
            )
        )
        title = f"Session {(have or 0) + 1}"
    session = ProjectExploreSession(
        project_id=project_id,
        title=title,
        dataset_version_ids=[str(v) for v in ids],
        created_by=by,
    )
    db.add(session)
    await db.flush()
    return session


async def delete_session(db: AsyncSession, session: ProjectExploreSession) -> None:
    # explicit, so that it does not rest on the database enforcing the cascade
    thread_ids = list(
        await db.scalars(
            select(ProjectExploreThread.id).where(ProjectExploreThread.session_id == session.id)
        )
    )
    if thread_ids:
        await db.execute(
            delete(ProjectExploreStep).where(ProjectExploreStep.thread_id.in_(thread_ids))
        )
        await db.execute(
            delete(ProjectExploreThread).where(ProjectExploreThread.id.in_(thread_ids))
        )
    await db.delete(session)


async def create(
    db: AsyncSession, session: ProjectExploreSession, title: str | None, by: UUID
) -> ProjectExploreThread:
    title = (title or "").strip()
    if not title:
        have = await db.scalar(
            select(func.count(ProjectExploreThread.id)).where(
                ProjectExploreThread.session_id == session.id
            )
        )
        title = f"Thread {(have or 0) + 1}"
    thread = ProjectExploreThread(
        project_id=session.project_id,
        session_id=session.id,
        title=title,
        dataset_version_ids=list(session.dataset_version_ids),
        created_by=by,
    )
    db.add(thread)
    await db.flush()
    return thread


async def steps(db: AsyncSession, thread_id: UUID) -> list[ProjectExploreStep]:
    return list(
        (
            await db.scalars(
                select(ProjectExploreStep)
                .where(ProjectExploreStep.thread_id == thread_id)
                .order_by(ProjectExploreStep.created_at, ProjectExploreStep.id)
            )
        ).all()
    )


async def delete_thread(db: AsyncSession, thread: ProjectExploreThread) -> None:
    # explicit, so that it does not rest on the database enforcing the cascade
    await db.execute(delete(ProjectExploreStep).where(ProjectExploreStep.thread_id == thread.id))
    await db.delete(thread)


async def parent_of(
    db: AsyncSession, thread: ProjectExploreThread, step_id: UUID
) -> ProjectExploreStep:
    parent = await db.get(ProjectExploreStep, step_id)
    if parent is None or parent.thread_id != thread.id:
        raise APIError(404, "NOT_FOUND", "Step was not found in this thread")
    if parent.status != "ok" or not parent.dialog:
        raise APIError(
            409, "PARENT_NOT_ANSWERED", "A follow-up needs a parent step that was answered"
        )
    return parent


# ---- reading the tables ---------------------------------------------------------------------


def _slug(name: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_").lower()[:40]
    if not text:
        return "data"
    return text if re.match(r"[A-Za-z_]", text) else f"t_{text}"


def table_names(datasets: list[Dataset]) -> list[str]:
    """One name per table, from the dataset's name, distinct in the thread."""
    names: list[str] = []
    for dataset in datasets:
        base = _slug(dataset.name)
        name, n = base, 1
        while name in names:
            n += 1
            name = f"{base}_{n}"
        names.append(name)
    return names


def _parquet(frame: pd.DataFrame) -> bytes:
    frame = frame.reset_index(drop=True)
    frame.columns = [str(c) for c in frame.columns]
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def _unsealed(frame: pd.DataFrame, hidden: set[str]) -> formulator.Table:
    frame = frame.drop(columns=[c for c in hidden if c in frame.columns])
    data = _parquet(frame)
    return formulator.Table(data, len(frame), [str(c) for c in frame.columns], "all", False)


def _read_raw(data: bytes, filename: str) -> pd.DataFrame:
    with tempfile.TemporaryDirectory(prefix="logos-explore-") as folder:
        path = Path(folder) / (Path(filename).name or "table.csv")
        path.write_bytes(data)
        return read_file(path).frame


async def _plain(
    db: AsyncSession, store: FileStore, version: DatasetVersion, hidden: set[str]
) -> formulator.Table:
    """Every row of a version no Workspace sealed, as the checks read it."""
    if version.kind != "raw":
        try:
            data = await parent_table(db, store, version)
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
        frame = await run_in_threadpool(table_from_bytes, data)
        return await run_in_threadpool(_unsealed, frame, hidden)
    if not version.storage_key or not await store.exists(version.storage_key):
        raise APIError(
            409,
            "DATASET_FILE_MISSING",
            "The file of this dataset version is no longer in storage; upload it again.",
        )
    data = b"".join([chunk async for chunk in store.open(version.storage_key)])
    try:
        frame = await run_in_threadpool(_read_raw, data, version.original_filename)
    except (ReadError, ValueError) as error:
        raise APIError(
            409, "DATA_REFUSED", "The file of this version cannot be read as a table."
        ) from error
    return await run_in_threadpool(_unsealed, frame, hidden)


async def _sealed(request, workspace_id: UUID, version_id: UUID, user_id: UUID) -> formulator.Table:
    """The exploration rows of a version sealed in one Workspace, with a Look in its record."""
    wanted = str(version_id)

    def work(record):
        if record.opened_from != wanted:
            record.opened_from, record.outcome = wanted, None
        return formulator.table(record, allow_unsealed=False, check=LOOK_CHECK)

    try:
        return await jobs_of(request.app.state).run(
            request.app.state, workspace_id, work, Actor("user", user_id, None)
        )
    except KNOWN as error:
        raise refusal(error) from error


async def read_all(
    request,
    db: AsyncSession,
    project_id: UUID,
    versions: list[tuple[DatasetVersion, Dataset]],
    user_id: UUID,
) -> list[formulator.Table]:
    """The table of each version under the seal's rules; nothing is read (and no Look written)
    when one of them is sealed in several Workspaces."""
    held = await holdings(db, project_id)
    for version, dataset in versions:
        sealed = held.get(str(version.id), Holding()).sealed
        if len(sealed) > 1:
            raise APIError(
                409,
                "SEALED_IN_SEVERAL",
                f"{dataset.name} ({version.kind} v{version.version_number}) is sealed in "
                f"{len(sealed)} Workspaces ({', '.join(sorted(sealed.values()))}): explore it "
                "inside one of them, or pick another version.",
            )
    store = request.app.state.file_store
    reads: list[formulator.Table] = []
    for version, _dataset in versions:
        mine = held.get(str(version.id), Holding())
        if mine.sealed:
            (workspace_id,) = mine.sealed
            reads.append(await _sealed(request, workspace_id, version.id, user_id))
        else:
            reads.append(await _plain(db, store, version, mine.outcomes))
    return reads


def tables_of(
    versions: list[tuple[DatasetVersion, Dataset]],
    names: list[str],
    reads: list[formulator.Table],
) -> list[dict[str, Any]]:
    return [
        {
            "dataset_version_id": str(v.id),
            "name": name,
            "part": read.part,
            "rows_read": read.rows,
            "with_outcome": read.with_outcome,
        }
        for (v, _d), name, read in zip(versions, names, reads, strict=True)
    ]


def keep(
    thread: ProjectExploreThread,
    answer: dict[str, Any],
    question: str,
    parent: ProjectExploreStep | None,
    tables: list[dict[str, Any]],
    by: UUID,
) -> ProjectExploreStep:
    """The step for the explorer's answer (an error is a step too)."""
    ok = answer.get("status") == "ok"
    return ProjectExploreStep(
        thread_id=thread.id,
        parent_step_id=parent.id if parent else None,
        question=question,
        status="ok" if ok else "error",
        message=str(answer.get("message") or "")[:300] or None,
        code=answer.get("code") if ok else None,
        rows=answer.get("rows") if ok else None,
        row_count=answer.get("row_count") if ok else None,
        columns=answer.get("columns") if ok else None,
        chart=answer.get("chart") if ok else None,
        refined_goal=answer.get("refined_goal") if ok else None,
        explanation=answer.get("explanation") if ok else None,
        part="exploration" if any(t["part"] == "exploration" for t in tables) else "all",
        rows_read=sum(t["rows_read"] for t in tables),
        with_outcome=any(t["with_outcome"] for t in tables),
        tables=tables,
        df_version=answer.get("df_version") if ok else None,
        dialog=answer.get("dialog") if ok else None,
        created_by=by,
    )
