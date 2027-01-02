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
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_dataset.layers import ReadError, read_file
from logos_dataset.rebuild import table_from_bytes
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.holdings import Holding as Holding
from management.datasets.holdings import holdings as holdings
from management.datasets.intake import HEADER
from management.datasets.models import Dataset, DatasetVersion
from management.datasets.package import package_resources
from management.datasets.personal_columns import NOT_SENT_AGAIN, personal_of
from management.datasets.pseudonyms import pseudonyms, without_personal_data
from management.datasets.service import _latest_versions, dataset_display_name
from management.explore.models import (
    ProjectExploreSession,
    ProjectExploreStep,
)
from management.infra.file_store import FileStore
from management.workspace.data import formulator
from management.workspace.data import names as column_names
from management.workspace.data.jobs import KNOWN, jobs_of, refusal
from management.workspace.data.store import Actor
from management.workspace.data.tables import ParentUnreadable, parent_table, rows_now
from management.workspace.opened import may_be_read, sealed_by
from management.workspace.run_scope import finished_run, requested_run, studio_read

#: The check an exploration of the project is recorded under, as a Look in a Workspace's record.
LOOK_CHECK = "explore_project"
MAX_VERSIONS = 5
MAX_TABLES = 10
LABEL = "exploratory"


async def unreadable(db: AsyncSession, store: FileStore, version: DatasetVersion) -> str | None:
    """Why a platform-stored version cannot be read now (None when it can)."""
    if version.layout == "package":
        resources = await package_resources(db, version.id)
        for resource in resources:
            if resource.row_count is not None and not await store.exists(resource.storage_key):
                return "DATASET_FILE_MISSING"
        return None
    if version.kind == "original":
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
    raw_versions = await _latest_versions(db, [dataset.id for dataset in datasets])
    held = await holdings(db, project_id)
    names = {d.id: dataset_display_name(d, raw_versions.get(d.id)) for d in datasets}
    said = Counter(name.casefold() for name in names.values())
    for dataset in datasets:
        # two datasets may be read as the same thing: their own names tell them apart
        if said[names[dataset.id].casefold()] > 1 and dataset.name != names[dataset.id]:
            names[dataset.id] = f"{names[dataset.id]} ({dataset.name})"
    out: list[dict[str, Any]] = []
    for dataset in datasets:
        versions = (
            await db.scalars(
                select(DatasetVersion)
                .where(
                    DatasetVersion.dataset_id == dataset.id,
                    DatasetVersion.status != "withdrawn",
                )
                .order_by(DatasetVersion.created_at.desc(), DatasetVersion.version_number.desc())
            )
        ).all()
        for v in versions:
            reason = await unreadable(db, store, v)
            item = {
                "dataset_id": dataset.id,
                "dataset_name": names[dataset.id],
                "version_id": v.id,
                "version_label": f"{v.kind} v{v.version_number}",
                "rows": v.row_count,
                "columns": len(v.column_names or []),
                "column_names": list(v.column_names or []),
                "source_kind": v.kind,
                "layout": v.layout,
                "resource_count": len((v.descriptor or {}).get("resources", []))
                if v.layout == "package"
                else 1,
                "readable": reason is None,
                "reason": reason,
                "sealed_in": [
                    {"workspace_id": w, "workspace_name": n}
                    for w, n in sorted(
                        held.get(str(v.id), Holding()).sealed.items(), key=lambda x: x[1]
                    )
                ],
            }
            if v.layout == "package":
                resources = await package_resources(db, v.id)
                item.update(
                    layout="package",
                    resources=[
                        {"name": r.name, "role": r.role, "row_count": r.row_count}
                        for r in resources
                    ],
                )
            out.append(item)
    return out


# ---- steps ---------------------------------------------------------------------------------


def step_item(step: ProjectExploreStep, evidence: dict[int, Any] | None = None) -> dict[str, Any]:
    paper_answer = step.paper_answer
    if paper_answer is not None:
        evidence = evidence or {}
        citations = []
        for citation in paper_answer.get("citations", []):
            saved = evidence.get(citation.get("n"))
            source = (
                paper_answer.get("snapshot", {})
                .get("sources", {})
                .get(str(citation.get("project_file_id")), {})
            )
            matches = (
                saved is not None
                and str(saved.project_file_id) == str(citation.get("project_file_id"))
                and saved.sha256 == source.get("sha256")
                and bool(citation.get("chunk_id"))
                and saved.citation.get("chunk_id") == citation.get("chunk_id")
            )
            citations.append(
                {
                    **citation,
                    "confirmed": matches,
                    "evidence_id": str(saved.id) if matches else None,
                }
            )
        paper_answer = {**paper_answer, "citations": citations}
    extra = (step.tables or [{}])[0].get("_explore", {}) if step.kind != "paper_answer" else {}
    return {
        **{key: value for key, value in extra.items() if key != "request_fingerprint"},
        "id": step.id,
        "session_id": step.session_id,
        "parent_step_id": step.parent_step_id,
        "question": step.question,
        "status": step.status,
        "kind": step.kind,
        "progress": step.progress or [],
        "report": step.report,
        "paper_answer": paper_answer,
        "insight": step.insight,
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
        "explanation_status": step.explanation_status,
        "explanation_detail": step.explanation_detail,
        "part": step.part,
        "rows_read": step.rows_read,
        "with_outcome": step.with_outcome,
        "label": LABEL if step.with_outcome else None,
        "tables": [
            {
                key: value
                for key, value in table.items()
                if key
                in {
                    "dataset_version_id",
                    "name",
                    "part",
                    "rows_read",
                    "with_outcome",
                    "hidden_columns",
                }
                or (key == "resource_name" and value is not None)
            }
            for table in (step.tables or [])
        ],
        "df_version": step.df_version,
        "started_at": step.started_at,
        "duration_ms": step.duration_ms,
        "created_at": step.created_at,
        "created_by": step.created_by,
    }


async def step_items_with_evidence(
    db: AsyncSession, project_id: UUID, steps: list[ProjectExploreStep]
) -> list[dict[str, Any]]:
    """Overlay confirmed evidence from this project without changing saved answer snapshots."""
    from management.papers.models import PaperEvidence

    step_ids = [step.id for step in steps if step.kind == "paper_answer"]
    by_step: dict[UUID, dict[int, PaperEvidence]] = {}
    if step_ids:
        rows = await db.scalars(
            select(PaperEvidence).where(
                PaperEvidence.project_id == project_id, PaperEvidence.step_id.in_(step_ids)
            )
        )
        for row in rows:
            by_step.setdefault(row.step_id, {})[row.number] = row
    return [step_item(step, by_step.get(step.id)) for step in steps]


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
    """Each session with its step count and the time of its last activity."""
    ids = [s.id for s in found]
    steps_by: dict[UUID, tuple[int, datetime | None]] = {}
    first_questions: dict[UUID, str] = {}
    for step in await db.scalars(
        select(ProjectExploreStep)
        .where(ProjectExploreStep.session_id.in_(ids))
        .order_by(ProjectExploreStep.created_at, ProjectExploreStep.id)
    ):
        first_questions.setdefault(step.session_id, step.question[:160])
    if ids:
        for sid, n, last in await db.execute(
            select(
                ProjectExploreStep.session_id,
                func.count(ProjectExploreStep.id),
                func.max(ProjectExploreStep.created_at),
            )
            .where(ProjectExploreStep.session_id.in_(ids))
            .group_by(ProjectExploreStep.session_id)
        ):
            steps_by[sid] = (n, last)
    out = []
    for s in found:
        n_steps, step_at = steps_by.get(s.id, (0, None))
        moments = [m for m in (s.created_at, step_at) if m is not None]
        out.append(
            {
                "id": s.id,
                "title": s.title,
                "title_source": s.title_source,
                "first_question": first_questions.get(s.id),
                "dataset_names": await dataset_names(db, s),
                "created_at": s.created_at,
                "created_by": s.created_by,
                "last_activity_at": max(moments, key=_naive),
                "dataset_version_ids": [UUID(v) for v in s.dataset_version_ids],
                "dataset_resources": s.dataset_resources or {},
                "paper_file_ids": [UUID(v) for v in s.paper_file_ids],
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


def data_title(names: list[str]) -> str:
    if not names:
        return "New analysis"
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} & {names[1]}"
    return f"{names[0]} + {len(names) - 1} more"


async def dataset_names(db: AsyncSession, session: ProjectExploreSession) -> list[str]:
    names = []
    for version_id in session.dataset_version_ids:
        version = await db.get(DatasetVersion, UUID(version_id))
        dataset = await db.get(Dataset, version.dataset_id) if version else None
        if dataset:
            raw = (await _latest_versions(db, [dataset.id])).get(dataset.id)
            names.append(dataset_display_name(dataset, raw))
    return names


async def reset_title(db: AsyncSession, session: ProjectExploreSession) -> None:
    names = await dataset_names(db, session)
    session.title = data_title(names)
    session.title_source = "data" if names else "default"


async def create_session(
    db: AsyncSession, project_id: UUID, title: str | None, ids: list[UUID], by: UUID
) -> ProjectExploreSession:
    versions = await versions_of(db, project_id, ids, minimum=0)
    title = (title or "").strip()
    raw_versions = await _latest_versions(db, [dataset.id for _, dataset in versions])
    names = [dataset_display_name(dataset, raw_versions.get(dataset.id)) for _, dataset in versions]
    session = ProjectExploreSession(
        project_id=project_id,
        title=title or data_title(names),
        title_source="user" if title else ("data" if names else "default"),
        dataset_version_ids=[str(v) for v in ids],
        dataset_resources={},
        created_by=by,
    )
    db.add(session)
    await db.flush()
    return session


async def delete_session(db: AsyncSession, session: ProjectExploreSession) -> None:
    # explicit, so that it does not rest on the database enforcing the cascade
    await db.execute(delete(ProjectExploreStep).where(ProjectExploreStep.session_id == session.id))
    await db.delete(session)


async def steps(db: AsyncSession, session_id: UUID) -> list[ProjectExploreStep]:
    return list(
        (
            await db.scalars(
                select(ProjectExploreStep)
                .where(ProjectExploreStep.session_id == session_id)
                .order_by(ProjectExploreStep.created_at, ProjectExploreStep.id)
            )
        ).all()
    )


async def parent_of(
    db: AsyncSession, session: ProjectExploreSession, step_id: UUID
) -> ProjectExploreStep:
    parent = await db.get(ProjectExploreStep, step_id)
    if parent is None or parent.session_id != session.id:
        raise APIError(404, "NOT_FOUND", "Step was not found in this session")
    clarification = bool(
        parent.tables and parent.tables[0].get("_explore", {}).get("outcome") == "clarification"
    )
    if not clarification and (
        parent.status != "ok" or (parent.kind != "paper_answer" and not parent.dialog)
    ):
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
    """One name per table, from the dataset's name, distinct in the session."""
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


def _table(frame: pd.DataFrame, hidden: set[str], outcome: str | None = None) -> formulator.Table:
    """``outcome``: that of a sealed publication ("" with none), of which these are the
    exploration rows."""
    frame = frame.drop(columns=[c for c in hidden if c in frame.columns])
    data = _parquet(frame)
    part = "all" if outcome is None else "exploration"
    columns = [str(c) for c in frame.columns]
    return formulator.Table(data, len(frame), columns, part, outcome in columns)


def _read_raw(data: bytes, filename: str) -> pd.DataFrame:
    with tempfile.TemporaryDirectory(prefix="logos-explore-") as folder:
        path = Path(folder) / (Path(filename).name or "table.csv")
        path.write_bytes(data)
        return read_file(path, header=HEADER).frame


async def _plain(
    db: AsyncSession, store: FileStore, project_id: UUID, version: DatasetVersion
) -> tuple[pd.DataFrame, str | None]:
    """The rows of a version no Workspace sealed, as the checks read it: every one, or those a
    sealed publication leaves open (``rows_now``), then with its outcome."""
    if version.kind != "original":
        try:
            data = await parent_table(db, store, version)
            frame = await run_in_threadpool(table_from_bytes, data)
            made = version.source_details or {}
            contract = made.get("research_contract") or {}
            rows = await rows_now(db, store, project_id, version, contract, frame)
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
        return rows, None if rows is frame else made.get("outcome") or ""
    if not version.storage_key or not await store.exists(version.storage_key):
        raise APIError(
            409,
            "DATASET_FILE_MISSING",
            "The file of this dataset version is no longer in storage; upload it again.",
        )
    data = b"".join([chunk async for chunk in store.open(version.storage_key)])
    try:
        return await run_in_threadpool(_read_raw, data, version.original_filename), None
    except (ReadError, ValueError) as error:
        raise APIError(
            409, "DATA_REFUSED", "The file of this version cannot be read as a table."
        ) from error


async def _open_now(db: AsyncSession, project_id: UUID, seals: set[str]) -> bool:
    return all([await may_be_read(db, project_id, seal_id) for seal_id in seals])


def _seal_scope(holding: Holding) -> tuple[UUID, str | None]:
    if len(holding.sealed_runs) != 1:
        raise APIError(
            409,
            "SEALED_IN_SEVERAL",
            "This version is sealed in multiple runs. Explore it inside the relevant workspace run "
            "or choose another version.",
        )
    (scope,) = holding.sealed_runs
    return scope


async def _sealed_work(request, db, holding: Holding, work, user_id: UUID):
    """Read through the run that owns the seal, never the workspace's implicit active run."""
    workspace_id, run_id = _seal_scope(holding)
    scope = (workspace_id, run_id or "")
    archived = bool(run_id) and await finished_run(db, workspace_id, run_id)
    run_token = requested_run.set(scope)
    snapshot_token = studio_read.set(scope if archived else None)
    try:
        return await jobs_of(request.app.state).run(
            request.app.state, workspace_id, work, Actor("user", user_id, None)
        )
    except KNOWN as error:
        raise refusal(error) from error
    finally:
        studio_read.reset(snapshot_token)
        requested_run.reset(run_token)


async def _sealed(
    request, db: AsyncSession, project_id: UUID, mine: Holding, user_id: UUID
) -> tuple[formulator.Table, str | None]:
    """The rows of a version sealed in one Workspace, and its outcome: the exploration rows, with
    a Look in that Workspace's record, or every row once those kept aside ``may_be_read``."""
    ((workspace_id, (wanted, seals)),) = mine.seals.items()
    whole = bool(seals) and await _open_now(db, project_id, seals)

    def work(record):
        if record.opened_from != wanted:
            record.opened_from, record.outcome = wanted, None
        from management.workspace.data import service as data_service

        held = data_service.cleaning(record)
        if whole:
            read = _table(held.frame, set(record.personal.hidden))
            return replace(read, with_outcome=held.outcome in read.columns), held.outcome
        return formulator.table(record, allow_unsealed=False, check=LOOK_CHECK), held.outcome

    return await _sealed_work(request, db, mine, work, user_id)


async def table_plan(db, project_id, versions, *, preview=False, selections=None):
    """Expand versions into resource tables and validate before any data is read."""
    held = await holdings(db, project_id)
    entries = []
    for version, dataset in versions:
        holding = held.get(str(version.id), Holding())
        sealed = holding.sealed
        if version.layout == "package" and sealed:
            raise APIError(
                409, "PACKAGE_SEALED_UNSUPPORTED", "Sealed packages cannot be explored yet."
            )
        if len(sealed) > 1 and not preview:
            raise APIError(
                409,
                "SEALED_IN_SEVERAL",
                f"{dataset.name} ({version.kind} v{version.version_number}) is sealed in "
                f"{len(sealed)} Workspaces ({', '.join(sorted(sealed.values()))}): explore it "
                "inside one of them, or pick another version.",
            )
        if len(holding.sealed_runs) > 1 and not preview:
            _seal_scope(holding)
        if version.layout == "package":
            resources = await package_resources(db, version.id)
            tables = [r for r in resources if r.row_count is not None]
            selected = (selections or {}).get(str(version.id))
            if selected is not None:
                if len(selected) != 1:
                    raise APIError(
                        409, "PACKAGE_MULTI_TABLE_UNSUPPORTED", "Select one table for now."
                    )
                tables = [r for r in tables if r.name == selected[0]]
                if not tables:
                    raise APIError(404, "NOT_FOUND", "The selected table was not found.")
            elif (version.descriptor or {}).get("logos:combination_confirmed") is False:
                raise APIError(
                    409, "PACKAGE_RESOURCE_REQUIRED", "Select a table from the collection."
                )
            entries.extend((version, dataset, r) for r in tables)
        else:
            entries.append((version, dataset, None))
    if len(entries) > MAX_TABLES:
        raise APIError(409, "TOO_MANY_TABLES", "At most 10 tables can be explored at once.")
    names = table_names([r if r is not None else d for _, d, r in entries])
    return held, entries, names


async def _resource(store, resource) -> pd.DataFrame:
    if not await store.exists(resource.storage_key):
        raise APIError(409, "DATASET_FILE_MISSING", "A package resource is no longer in storage.")
    data = b"".join([chunk async for chunk in store.open(resource.storage_key)])
    try:
        return await run_in_threadpool(_read_raw, data, resource.path)
    except (ReadError, ValueError) as error:
        raise APIError(
            409, "DATA_REFUSED", "The package resource cannot be read as a table."
        ) from error


async def read_all(
    request, db, project_id, versions, user_id, *, hide_outcome=False, selections=None
):
    await column_names.read(
        request.app.state, project_id, user_id, versions=[v.id for v, _ in versions]
    )
    held, entries, names = await table_plan(db, project_id, versions, selections=selections)
    codes = await pseudonyms(db, project_id)
    reads = []
    for version, dataset, resource in entries:
        mine = held.get(str(version.id), Holding())
        # what holds personal data, or nobody has read the name of, reaches the model in no table
        personal = await personal_of(db, project_id, [version])
        columns = (resource or version).column_names or []
        if mine.sealed:  # never a package (``table_plan``)
            read, outcome = await _sealed(request, db, project_id, mine, user_id)
            drop = {*personal.kept_of(read.columns), *([outcome] if hide_outcome else [])}
            if not drop.isdisjoint(read.columns):
                frame = pd.read_parquet(io.BytesIO(read.parquet))
                frame = frame.drop(columns=[c for c in drop if c in frame.columns])
                read = replace(
                    read, parquet=_parquet(frame), columns=list(frame.columns),
                    with_outcome=read.with_outcome and outcome in frame.columns,
                )  # fmt: skip
        else:
            store = request.app.state.file_store
            frame, outcome = (
                (await _resource(store, resource), None)
                if resource
                else await _plain(db, store, project_id, version)
            )
            columns = [str(c) for c in frame.columns]
            hidden = mine.outcomes | personal.kept_of(columns)
            if hide_outcome and outcome:
                hidden |= {outcome}
            read = await run_in_threadpool(_table, frame, hidden, outcome)
        reads.append(replace(read, unread=sorted(personal.kept_of(columns) - personal.hidden)))
        reads[-1] = await without_personal_data(db, codes, dataset.id, reads[-1])
    return [(v, d) for v, d, _ in entries], names, reads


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


async def snapshot_tables(db, project_id, versions, reads, selections):
    """Snapshot authorized source identity and read scope without retaining rows."""
    held, entries, names = await table_plan(db, project_id, versions, selections=selections)
    tables = tables_of([(v, d) for v, d, _ in entries], names, reads)
    for table, (version, dataset, resource), read in zip(tables, entries, reads, strict=True):
        table.update(
            project_id=str(project_id),
            dataset_name=dataset.name,
            source_id=f"{version.id}:{resource.name if resource else ''}",
            filename=resource.path if resource else version.original_filename,
            resource_name=resource.name if resource else None,
            sha256=resource.sha256 if resource else version.sha256,
            columns=list(read.columns),
            workspace_ids=sorted(str(w) for w in held.get(str(version.id), Holding()).sealed),
        )
        if read.personal:
            table["personal_columns"] = list(read.personal)
    return tables


async def require_sendable(db, project_id, step, code: str) -> None:
    """Refuse to send a kept answer to a model again: one that read columns now left out
    (``Personal.may_go_again``), or every row of data with rows now kept aside."""
    held = await holdings(db, project_id)
    for table in step.tables or []:
        version = await db.get(DatasetVersion, UUID(table["dataset_version_id"]))
        personal = await personal_of(db, project_id, [version] if version else [])
        mine = held.get(table["dataset_version_id"], Holding())
        seals = {s for _, found in mine.seals.values() for s in found}
        if version is not None and (own := sealed_by(version)):
            seals.add(own)
        kept = table.get("part") != "exploration" and not await _open_now(db, project_id, seals)
        if kept or not personal.may_go_again(table.get("columns")):
            raise APIError(422, code, f"{NOT_SENT_AGAIN} Ask the question again.")


def require_same_sources(parent, tables, reads):
    """Reuse dialogs only when their exact data and access scope match."""
    keys = (
        "project_id",
        "dataset_version_id",
        "resource_name",
        "sha256",
        "part",
        "with_outcome",
        "columns",
        "workspace_ids",
    )
    previous = parent.tables or []
    if len(previous) != len(tables) or any(
        not old.get("sha256")
        or not old.get("project_id")
        or any(old.get(key) != new.get(key) for key in keys)
        # the earlier dialog holds the values themselves, or other codes
        or (old.get("personal_columns") or []) != (new.get("personal_columns") or [])
        for old, new in zip(previous, tables, strict=False)
    ):
        before = {c for old in previous for c in old.get("columns") or []}
        note = formulator.left_out(before.intersection(c for r in reads for c in r.unread))
        raise APIError(
            409,
            "SOURCE_CHANGED",
            f"{note} The answer you follow read them: settle them, or start a new analysis."
            if note
            else "Sources or access scope changed. Start a new analysis or restore previous "
            "sources.",
        )


def keep(
    session: ProjectExploreSession,
    answer: dict[str, Any],
    question: str,
    parent: ProjectExploreStep | None,
    tables: list[dict[str, Any]],
    by: UUID,
    note: str | None = None,
) -> ProjectExploreStep:
    """The step for the explorer's answer (an error is a step too); ``note``: the columns it
    could not read (``formulator.left_out``)."""
    ok = answer.get("status") == "ok"
    said = str(answer.get("message") or "")
    if note and note[:300] not in said:
        said = f"{said} {note}".strip()
    return ProjectExploreStep(
        session_id=session.id,
        parent_step_id=parent.id if parent else None,
        question=question,
        status="ok" if ok else "error",
        message=said[:300] or None,
        code=answer.get("code") if ok else None,
        rows=answer.get("rows") if ok else None,
        row_count=answer.get("row_count") if ok else None,
        columns=answer.get("columns") if ok else None,
        chart=answer.get("chart") if ok else None,
        refined_goal=answer.get("refined_goal") if ok else None,
        explanation=answer.get("explanation") if ok else None,
        explanation_status="pending" if ok else None,
        part="exploration" if any(t["part"] == "exploration" for t in tables) else "all",
        rows_read=sum(t["rows_read"] for t in tables),
        with_outcome=any(t["with_outcome"] for t in tables),
        tables=tables,
        df_version=answer.get("df_version") if ok else None,
        dialog=answer.get("dialog") if ok else None,
        created_by=by,
    )


async def session_data(request, db, project_id, versions, user_id, selections=None):
    held, entries, names = await table_plan(
        db, project_id, versions, preview=True, selections=selections
    )
    codes = await pseudonyms(db, project_id)
    result = []
    for (version, dataset, resource), name in zip(entries, names, strict=True):
        item = {"dataset_version_id": version.id, "dataset_name": dataset.name, "table": name}
        mine = held.get(str(version.id), Holding())
        try:
            if len(mine.sealed) > 1:
                raise APIError(409, "SEALED_IN_SEVERAL", "Version is sealed in several workspaces")
            private = (await personal_of(db, project_id, [version])).hidden
            hidden = mine.outcomes | private
            if mine.sealed:
                read, outcome = await _sealed(request, db, project_id, mine, user_id)
                if outcome:
                    hidden.add(outcome)
            elif resource is not None:
                read = _table(await _resource(request.app.state.file_store, resource), set())
            else:
                store = request.app.state.file_store
                frame, outcome = await _plain(db, store, project_id, version)
                read = _table(frame, set(), outcome)
            read = await without_personal_data(db, codes, dataset.id, read)
            frame = pd.read_parquet(io.BytesIO(read.parquet))
            columns = [
                {
                    "name": str(c),
                    "dtype": str(frame[c].dtype),
                    "hidden": str(c) in hidden,
                    "personal": str(c) in read.personal,
                }
                for c in frame.columns
            ]
            columns.extend(
                # why it is hidden: it holds personal data, or it is the outcome kept closed
                {
                    "name": c,
                    "dtype": "unknown",
                    "hidden": True,
                    "personal": c in private and c not in mine.outcomes,
                }
                for c in sorted(hidden - set(frame.columns))
            )
            preview = frame.drop(columns=[c for c in hidden if c in frame.columns]).head(50)
            item.update(
                row_count=read.rows,
                part=read.part,
                columns=columns,
                preview=json.loads(preview.to_json(orient="records", date_format="iso")),
            )
        except APIError as error:
            item["error"] = error.code
            item["error_message"] = error.message
        result.append(item)
    return result
