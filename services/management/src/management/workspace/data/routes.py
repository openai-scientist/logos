"""The routes of a data Workspace: the checks and their findings, the seal, the steps of the
Working Revision (read, preview; they change through ``revisions/{n}/steps``), clean versions,
comparison, verify and the coverage card; the picture story (Vega-Lite specs), the chart of the
outcome behind its gate, the handoff (timing questions, purpose views, constraints, readiness),
the progress of the nine phases, and the features and patterns (read). Heavy work answers with
a job (202); its state and result are read from ``jobs/{id}``.

Only counts, summaries, findings and specs leave: never a row of data. A person outside the
project gets the same refusal as on the other routes of the project."""

from __future__ import annotations

import io
from pathlib import PurePath
from typing import Any, Literal
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, Depends, File, Request, Response, UploadFile
from logos_data.review import Answer
from logos_data.statements import AFTER_OUTCOME, BEFORE_OUTCOME
from logos_dataset.layers import delimiter_of
from logos_dataset.study import SealSpec
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.heavy import PARQUET
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.intake import unreadable_of
from management.datasets.models import Dataset, DatasetVersionResource
from management.datasets.models import DatasetVersion as PlatformVersion
from management.datasets.package import resource_bytes
from management.datasets.personal_columns import stored_overrides
from management.datasets.preview import mask
from management.datasets.pseudonyms import told, workspace_read
from management.datasets.schemas import DatasetPreview
from management.datasets.service import require_dataset_reader
from management.db.session import get_db
from management.projects.settings_service import effective_section
from management.workspace import runs, skill_context
from management.workspace.access import open_workspace
from management.workspace.data import critic, dossier, evidence, formulator, names, service
from management.workspace.data.jobs import FINISHED, KNOWN, QUEUED, job_state, jobs_of, refusal
from management.workspace.data.lifecycle import opening, published_from_recipe
from management.workspace.data.tables import (
    TABLE_NAME,
    ParentUnreadable,
    cached_parent,
    workspace_table,
)
from management.workspace.models import StudyRecord, Workspace
from management.workspace.objects import DATA_HANDOFF
from management.workspace.opened import refuse_kept
from management.workspace.record import Actor, study_reads, study_writes
from management.workspace.review import background_of
from management.workspace.run_scope import requested_run, selected_run_id
from management.workspace.statements import state
from management.workspace.turns import ensure_turn_allowed

#: Mounted under the Workspace router's ``/projects``.
router = APIRouter(prefix="/{project_id}/workspaces/{workspace_id}/data", tags=["workspace data"])


class JobItem(BaseModel):
    id: str
    kind: str | None
    status: Literal["queued", "finished", "failed"]
    result: Any = None
    error: str | None = None


class ChecksRun(BaseModel):
    dataset_version_id: UUID
    resource_name: str | None = Field(default=None, max_length=255)
    outcome: str | None = Field(default=None, max_length=200)
    positive: str | None = Field(default=None, max_length=200)


class OutcomeDeclaration(BaseModel):
    outcome: str = Field(min_length=1, max_length=200)


class SchemaColumn(BaseModel):
    name: str
    type: Literal["integer", "number", "boolean", "datetime", "text"]
    #: How many of its cells are empty, as recorded at the publication; null when not known (a
    #: version not published here, an outcome, whose gaps may tell of sealed rows).
    missing: int | None = None


class PublishedSplit(BaseModel):
    exploration: int
    confirmation: int
    #: the rows kept aside were read already, by an Explore confirmation or by Execution: they open
    #: once, so no later test can be made on them
    opened: bool = False


class VersionSchema(BaseModel):
    dataset_version_id: str
    columns: list[SchemaColumn]
    rows: int
    column_count: int
    #: The rows of a published version open for exploration and kept aside, counted on the version
    #: itself; null when none are kept aside or the version was not published here.
    split: PublishedSplit | None = None


class SealDecision(BaseModel):
    method: Literal["none", "random", "tail_by_order", "by_time", "by_group"]
    fraction: float | None = Field(default=None, ge=0, lt=1)
    columns: list[str] = Field(default_factory=list)
    together: bool = False


class Classification(BaseModel):
    status: Literal["error", "signal", "unknown"]
    reason: str = Field(min_length=1, max_length=4000)


class Comparison(BaseModel):
    a: str = Field(min_length=1, max_length=100)
    b: str = Field(min_length=1, max_length=100)


class Restoration(BaseModel):
    reason: str = Field(default="", max_length=4000)


class RoleConfirmation(BaseModel):
    role: str = Field(min_length=1, max_length=60)


class ParamsChangeAsk(BaseModel):
    field: str = Field(min_length=1, max_length=100)
    value: Any
    reason: str = Field(default="", max_length=4000)


class ContextCorrection(BaseModel):
    reason: str = Field(default="", max_length=4000)
    domain: str | None = Field(default=None, max_length=1000)
    datasheet: dict[str, str] = Field(default_factory=dict)


class VerifyRun(BaseModel):
    version: str | None = Field(default=None, max_length=100)


class OutcomeAsk(BaseModel):
    """The prediction stated before the chart of the outcome: the columns expected to beat the
    noise bar and a note. With neither, the record says that none was stated."""

    expected: list[str] = Field(default_factory=list, max_length=200)
    note: str | None = Field(default=None, max_length=4000)


class TimingAnswer(BaseModel):
    column: str = Field(min_length=1, max_length=200)
    known_before: bool
    reason: str = Field(min_length=1, max_length=4000)


class RowFilter(BaseModel):
    column: str = Field(min_length=1, max_length=200)
    op: Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "not_missing"]
    value: Any = None
    reason: str = Field(min_length=1, max_length=4000)


class PurposeViewCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    purpose: str = Field(min_length=1, max_length=4000)
    columns: list[str] = Field(min_length=1, max_length=2000)
    filters: list[RowFilter] = Field(default_factory=list, max_length=50)
    reason: str = Field(min_length=1, max_length=4000)


async def _data_workspace(
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    workspace_id: UUID,
    *,
    write: bool,
    run_scoped: bool = True,
) -> Workspace:
    row = await open_workspace(db, principal, project_id, workspace_id, write=write)
    if row.kind != "data":
        raise APIError(409, "NOT_A_DATA_WORKSPACE", "This route is for a data Workspace")
    if run_scoped:
        run_id = await selected_run_id(db, workspace_id)
        requested_run.set((workspace_id, run_id or ""))
    return row


def _user(principal: Principal) -> Actor:
    return Actor("user", principal.user.id, None)


def _actor_id(principal: Principal) -> str:
    return str(principal.user.id)


async def _run(
    request: Request, workspace: Workspace, principal: Principal, work, *, expected_floor=None
) -> Any:
    try:
        return await jobs_of(request.app.state).run(
            request.app.state, workspace.id, work, _user(principal), expected_floor=expected_floor
        )
    except KNOWN as error:
        raise refusal(error) from error


async def _job(request: Request, workspace: Workspace, principal: Principal, kind, work):
    jobs = jobs_of(request.app.state)
    job_id = await jobs.submit(request.app.state, workspace.id, kind, work, _user(principal))
    return ok(JobItem(id=job_id, kind=kind, status="queued"))


@router.post("/checks", status_code=202, response_model=ApiResponse[JobItem])
async def run_checks(
    project_id: UUID,
    workspace_id: UUID,
    body: ChecksRun,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """Read a dataset version of the project into layers 0 and 1 and run the check suite; the
    checks that read the outcome wait for the seal, unless the Workspace was opened with a
    purpose (``data/open``): it may go without a seal, and every read of the outcome is then
    recorded as a Look on all rows. An intake or a published version is read as its table."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    job_id = await submit_checks(
        request.app.state, db, _user(principal), workspace, body.dataset_version_id,
        outcome=body.outcome, positive=body.positive, resource_name=body.resource_name,
    )  # fmt: skip
    return ok(JobItem(id=job_id, kind="checks", status="queued"))


async def submit_checks(
    app_state,
    db: AsyncSession,
    actor: Actor,
    workspace: Workspace,
    version_id: UUID,
    *,
    outcome: str | None = None,
    positive: Any = None,
    resource_name: str | None = None,
    split: SealSpec | None = None,
    by_run: bool = False,
) -> str:
    """Queue the check suite on a version of ``workspace``'s project; the job's id. Commits
    ``db``'s reads before queueing. ``by_run``: a Run starts it by itself, and a restart of the
    server that cuts it off starts it again."""
    version = await db.get(PlatformVersion, version_id)
    dataset = None if version is None else await db.get(Dataset, version.dataset_id)
    if version is None or dataset is None or dataset.project_id != workspace.project_id:
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    run = await runs.open_run(db, workspace.id)
    if run is not None and (run.data.get("plan") or {}).get("fresh_data"):
        selected = run.data.get("datasets") or []
        if len(selected) != 1 or str(version_id) != str(selected[0].get("version_id")):
            raise APIError(
                409, "RUN_DATASET_MISMATCH", "Checks must use the dataset selected for this Run."
            )
        if resource_name is not None:
            raise APIError(
                422, "RESOURCE_OVERRIDE_NOT_ALLOWED", "A Run uses the whole selected dataset."
            )
    await refuse_kept(db, workspace.project_id, [version])
    store = app_state.file_store
    if version.layout == "package" and resource_name is None and run is not None:
        try:
            data = await workspace_table(app_state, db, workspace.id, version)
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
        name = TABLE_NAME
    elif version.layout == "package":
        if resource_name is None:
            raise APIError(409, "PACKAGE_RESOURCE_REQUIRED", "Select a table from the collection.")
        if not resource_name:
            raise APIError(409, "PACKAGE_RESOURCE_REQUIRED", "Select a table from the collection.")
        resource = await db.scalar(
            select(DatasetVersionResource).where(
                DatasetVersionResource.version_id == version.id,
                DatasetVersionResource.name == resource_name,
            )
        )
        if resource is None or resource.row_count is None:
            raise APIError(404, "NOT_FOUND", "Table resource was not found")
        if resource.format not in ("csv", "tsv"):
            raise APIError(422, "RESOURCE_FORMAT_UNSUPPORTED", "Checks support CSV and TSV tables.")
        data = await resource_bytes(store, resource)
        name = resource.path.rsplit("/", 1)[-1]
    elif resource_name:
        raise APIError(422, "INVALID_DATASET", "A resource can only be selected from a package.")
    elif version.kind != "original":
        try:
            data = await workspace_table(app_state, db, workspace.id, version)
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
        name = TABLE_NAME
    else:
        if not version.storage_key:
            raise APIError(
                422, "PLATFORM_STORAGE_REQUIRED", "Only a version stored on the platform"
            )
        if not await store.exists(version.storage_key):
            raise APIError(
                409,
                "DATASET_FILE_MISSING",
                "The file of this dataset version is no longer in storage; upload it again.",
            )
        data = b"".join([chunk async for chunk in store.open(version.storage_key)])
        name = version.original_filename
    chosen = f"{version.id}#{resource_name}" if resource_name else str(version.id)
    # the cells the Intake kept as text are empty in its table: the checks name them
    unreadable = unreadable_of(version) if version.kind == "intake" else None
    unsealed = await opening(db, workspace) is not None
    dataset_name = dataset.name
    await db.commit()
    return await jobs_of(app_state).submit(
        app_state,
        workspace.id,
        "checks",
        lambda r: service.run_checks(
            r,
            data,
            name,
            chosen,
            outcome=outcome,
            positive=positive,
            allow_unsealed=unsealed and split is None,
            split=split,
            dataset_name=dataset_name,
            unreadable=unreadable,
        ),
        actor,
        size=len(data) * (PARQUET if name == TABLE_NAME else 1),
        extra={"by_run": str(version.id)} if by_run else None,
    )


async def checked(app_state, db: AsyncSession, workspace_id: UUID) -> bool:
    """Whether the check suite finished in the Workspace already, or runs now (it reads the opened
    version once; a later Run works on what it found)."""
    rows = await db.scalars(
        select(StudyRecord).where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind.in_((QUEUED, FINISHED)),
            StudyRecord.payload["job"].as_string() == "checks",
        )
    )
    live = jobs_of(app_state).tasks
    return any(r.kind == FINISHED or r.payload["job_id"] in live for r in rows)


@router.post("/outcome", response_model=ApiResponse[dict[str, Any]])
async def declare_outcome(
    project_id: UUID,
    workspace_id: UUID,
    body: OutcomeDeclaration,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Declare the outcome column of the latest data version after the checks ran without one
    (the same declaration ``checks`` makes), before or after the seal. Answers
    ``{dataset_version, outcome}``; 409 DATA_REFUSED when the column is not in the table or
    another outcome is already declared; 409 when there are no checks yet."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return ok(
        await _run(
            request, workspace, principal, lambda r: service.declare_outcome(r, body.outcome)
        )
    )


@router.get("/preview", response_model=ApiResponse[DatasetPreview])
async def read_run_preview(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    response: Response,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[DatasetPreview]:
    """Preview the selected run's input, including prepared versions and combined collections."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await require_dataset_reader(db, principal, project_id)
    await db.commit()
    version_id, columns, rows, truncated = await _run(
        request, workspace, principal, service.preview_rows
    )
    version = await db.get(PlatformVersion, version_id)
    dataset = None if version is None else await db.get(Dataset, version.dataset_id)
    if dataset is None or dataset.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    settings = await effective_section(db, project_id, "data")
    masking = bool(settings["pii"] and settings["mask"])
    decided = await stored_overrides(db, dataset.id)
    masked = mask(columns, rows, decided) if masking else None
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="dataset_version",
        resource_id=version_id,
        project_id=project_id,
        details={"what": "dataset_preview", "dataset_id": str(dataset.id), "limit": 40},
    )
    await db.commit()
    response.headers["Cache-Control"] = "private, no-store"
    return ok(
        DatasetPreview(
            dataset_id=str(dataset.id),
            version_id=str(version_id),
            columns=columns,
            rows=masked.rows if masked else rows,
            truncated=truncated,
            masking_applied=masking,
            masked_cells=masked.masked_cells if masked else 0,
            masking_available=masking,
            detection_status="ready" if masking else "off",
            classification_stored=bool(decided),
        )
    )


@router.get("/schema", response_model=ApiResponse[VersionSchema])
async def read_version_schema(
    project_id: UUID,
    workspace_id: UUID,
    dataset_version_id: UUID,
    request: Request,
    resource_name: str | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[VersionSchema]:
    """The schema of a dataset version of the project before it is loaded: column names with a
    type (integer, number, boolean, datetime, text; inferred from the first rows), the row and
    column counts. Never a row. 404 NOT_FOUND, 409 DATASET_FILE_MISSING (the file is gone from
    storage), 422 PLATFORM_STORAGE_REQUIRED, as ``checks``."""
    await _data_workspace(db, principal, project_id, workspace_id, write=False, run_scoped=False)
    version = await db.get(PlatformVersion, dataset_version_id)
    dataset = None if version is None else await db.get(Dataset, version.dataset_id)
    if version is None or dataset is None or dataset.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    if version.layout == "package":
        if not resource_name:
            from management.workspace.data.tables import collection_table

            if (version.descriptor or {}).get("logos:combination_confirmed") is False:
                raise APIError(
                    409, "PACKAGE_RESOURCE_REQUIRED", "Select a table from the collection."
                )
            content, _ = await collection_table(db, request.app.state.file_store, version)
            frame = pd.read_parquet(io.BytesIO(content))
            return ok(_schema(dataset_version_id, frame, len(frame)))
        resource = await db.scalar(
            select(DatasetVersionResource).where(
                DatasetVersionResource.version_id == version.id,
                DatasetVersionResource.name == resource_name,
            )
        )
        if resource is None or resource.row_count is None:
            raise APIError(404, "NOT_FOUND", "Table resource was not found")
        if resource.format not in ("csv", "tsv"):
            raise APIError(422, "RESOURCE_FORMAT_UNSUPPORTED", "Checks support CSV and TSV tables.")
        content = await resource_bytes(request.app.state.file_store, resource)
        text = content.decode("utf-8-sig", errors="replace")
        sep = delimiter_of(text, f".{resource.format}")
        try:
            frame = pd.read_csv(
                io.BytesIO(content),
                nrows=SCHEMA_SAMPLE_ROWS,
                sep=sep,
            )
        except (ValueError, pd.errors.ParserError) as error:
            raise APIError(409, "DATA_REFUSED", "The table could not be read.") from error
        return ok(_schema(dataset_version_id, frame, resource.row_count))
    if resource_name:
        raise APIError(422, "INVALID_DATASET", "A resource can only be selected from a package.")
    store = request.app.state.file_store
    if version.kind != "original":
        try:
            data = await cached_parent(request.app.state, db, version)
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
        facts = await _published_facts(db, workspace_id, dataset_version_id)
        from management.workspace.design.facts import seal_opened

        opened = await seal_opened(db, project_id, (facts.get("seal") or {}).get("id"))
        await db.commit()
        frame = pd.read_parquet(io.BytesIO(data))
        return ok(_schema(dataset_version_id, frame, len(frame), facts, opened))
    if not version.storage_key:
        raise APIError(422, "PLATFORM_STORAGE_REQUIRED", "Only a version stored on the platform")
    key, rows = version.storage_key, version.row_count
    await db.commit()
    if not await store.exists(key):
        raise APIError(
            409,
            "DATASET_FILE_MISSING",
            "The file of this dataset version is no longer in storage; upload it again.",
        )
    head = b""
    async for chunk in store.open(key):
        head += chunk
        if len(head) >= SCHEMA_SAMPLE_BYTES:
            break
    if len(head) >= SCHEMA_SAMPLE_BYTES:
        head = head[: head.rfind(b"\n") + 1] or head
    suffix = PurePath(version.original_filename or "data.csv").suffix.lower()
    sep = delimiter_of(head.decode("utf-8-sig", errors="replace"), suffix)
    try:
        frame = pd.read_csv(io.BytesIO(head), nrows=SCHEMA_SAMPLE_ROWS, sep=sep)
    except (ValueError, pd.errors.ParserError) as error:
        raise APIError(
            409, "DATA_REFUSED", "The file of this version cannot be read as a table."
        ) from error
    return ok(_schema(dataset_version_id, frame, rows))


#: What the schema of a version reads of its file: the first rows, never returned.
SCHEMA_SAMPLE_BYTES = 1 << 20
SCHEMA_SAMPLE_ROWS = 1000


def _kind(series: pd.Series) -> str:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    if pd.api.types.is_numeric_dtype(dtype):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    values = series.dropna().astype(str).head(50)
    if len(values) and values.str.fullmatch(_DATE).all():
        return "datetime"
    return "text"


_DATE = r"\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?"


async def _published_facts(
    db: AsyncSession, workspace_id: UUID, version_id: UUID
) -> dict[str, Any]:
    """What the publication of ``version_id`` recorded of the table it published."""
    handed = await db.scalar(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.object_kind == DATA_HANDOFF,
            StudyRecord.payload["data"]["dataset_version_id"].as_string() == str(version_id),
        )
        .order_by(StudyRecord.seq.desc())
        .limit(1)
    )
    return {} if handed is None else handed.payload["data"].get("facts") or {}


def _schema(
    version_id: UUID,
    frame: pd.DataFrame,
    rows: int,
    facts: dict[str, Any] | None = None,
    opened: bool = False,
) -> VersionSchema:
    gaps, seal = (facts or {}).get("missing") or {}, (facts or {}).get("seal") or {}
    kept = seal.get("confirmation_rows")
    columns = [
        SchemaColumn(
            name=str(c),
            type=_kind(frame[c]),  # type: ignore[arg-type]
            missing=round(gaps[str(c)] * rows) if str(c) in gaps else None,
        )
        for c in frame.columns
    ]
    return VersionSchema(
        dataset_version_id=str(version_id),
        columns=columns,
        rows=rows,
        column_count=len(columns),
        split=PublishedSplit(exploration=rows - kept, confirmation=kept, opened=opened)
        if kept
        else None,
    )


@router.post("/seal", status_code=202, response_model=ApiResponse[JobItem])
async def decide_seal(
    project_id: UUID,
    workspace_id: UUID,
    body: SealDecision,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """Seal the latest data version (once: another decision on the same content is refused) and
    run the suite again, the outcome read on the exploration rows only. With no outcome declared
    yet the seal is made all the same and its result says so in ``notes``: the sealed rows are
    kept apart, and what they can confirm waits for the outcome (``outcome``)."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    outcome = await _run(request, workspace, principal, service.declared_outcome)
    if outcome is not None:
        # the outcome's distribution may already have been seen in the upload profile: say so
        from management.workspace.data.pre_seal import note_pre_seal_view

        await note_pre_seal_view(request.app.state, db, workspace, str(outcome), principal.user.id)
        await db.commit()
    return await _job(
        request,
        workspace,
        principal,
        "seal",
        lambda r: service.seal(r, body.method, body.fraction, body.columns, body.together),
    )


@router.get("/findings", response_model=ApiResponse[list[dict[str, Any]]])
async def list_findings(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    source: Literal["library", "agent", "rejected"] | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The latest version of every finding of the latest data version, rejected ones included;
    with ``source``, those of the library, of the agent (with the runs and looks counted when it
    was added) or rejected (with the reason, the evidence and every version)."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    if source is None:
        return ok(await _run(request, workspace, principal, service.findings))
    return ok(await _run(request, workspace, principal, lambda r: service.findings_of(r, source)))


@router.get("/evidence", response_model=ApiResponse[dict[str, Any]])
async def read_evidence(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    type: Literal["fact", "calculation", "literature", "method", "inference", "value"]
    | None = None,
    verification: Literal[
        "verified", "not_contradicted", "checking", "unchecked", "contradicted", "decided"
    ]
    | None = None,
    stale: bool | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Evidence Registry: everything the system told the researcher here (findings, column
    meanings, runs of code, their answers, what the agent settled or chose), each with its
    `type`, `source`, `method`, `version`, `verification`, `limitation` and whether it is
    `stale` (it rests on a data version that is not the current one). Built by code; filter by
    `type`, `verification` or `stale`. `counts` are of every entry."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    made = await _run(request, workspace, principal, evidence.objects)
    turns, limits = await evidence.from_turns(request.app.state, workspace.id)
    return ok(
        evidence.registry(made, turns, limits, type=type, verification=verification, stale=stale)
    )


@router.post("/findings/{finding_id}/restore", response_model=ApiResponse[dict[str, Any]])
async def restore_finding(
    project_id: UUID,
    workspace_id: UUID,
    finding_id: str,
    body: Restoration,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Take back the agent's rejection of a finding: it is as before the rejection, and its
    history shows both opinions."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _actor_id(principal)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: service.restore(r, finding_id, body.reason, by),
        )
    )


@router.get("/dictionary", response_model=ApiResponse[dict[str, Any]])
async def read_dictionary(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """What each column means, its unit and role, the checked quote ("sourced") or none
    ("no source"), and the source documents."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.dictionary))


@router.post("/dictionary/{column}/confirm", response_model=ApiResponse[dict[str, Any]])
async def confirm_column(
    project_id: UUID,
    workspace_id: UUID,
    column: str,
    body: RoleConfirmation,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher confirms a column's role."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _actor_id(principal)
    made = await _run(
        request, workspace, principal, lambda r: service.confirm(r, column, body.role, by)
    )
    await service.mark_stale_after_role(request.app.state, workspace.id, made, made["stale"])
    return ok(made)


class DocumentExtractAsk(BaseModel):
    kind: Literal["column_meaning", "unit", "code", "timing", "sampling", "collection", "other"]
    content: str = Field(min_length=1, max_length=4000)
    quote: str = Field(min_length=1, max_length=4000)
    columns: list[str] = []
    role: str = ""
    unit: str = ""
    code: str = ""


@router.post(
    "/documents/{sha256}/extracts", status_code=201, response_model=ApiResponse[dict[str, Any]]
)
async def extract_from_document(
    project_id: UUID,
    workspace_id: UUID,
    sha256: str,
    body: DocumentExtractAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher keeps one thing a source document says, quoting it word for word, as the
    assistant's ``data_describe_columns`` does: a ``column_meaning`` with its role goes
    into the column dictionary as sourced. A quote not in the document is refused."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _actor_id(principal)
    asked = body.model_dump()
    made = await _run(
        request,
        workspace,
        principal,
        lambda r: service.extract_from_document(
            r, by, document_sha256=sha256, kind=asked["kind"], content=asked["content"],
            quote=asked["quote"], columns=asked["columns"], role=asked["role"] or None,
            unit=asked["unit"] or None, code=asked["code"] or None,
        ),
    )  # fmt: skip
    if made["context"] is not None:
        await service.mark_stale_after_context(
            request.app.state, workspace.id, made["context"]["context"], made["context"]["replaced"]
        )
    return ok(made)


class UnitUnknown(BaseModel):
    reason: str = Field(min_length=1, max_length=2000)


@router.post("/unit/unknown", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def declare_unit_unknown(
    project_id: UUID,
    workspace_id: UUID,
    body: UnitUnknown,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher settles, with why, that what one row is cannot be established, as the
    assistant's ``data_settle_context`` does: the handoff carries that rows may repeat one
    case."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return ok(
        await _run(request, workspace, principal, lambda r: service.unit_unknown(r, body.reason))
    )


@router.post("/documents", response_model=ApiResponse[dict[str, Any]], status_code=201)
async def upload_document(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    file: UploadFile = File(description="A TXT, Markdown, HTML or PDF file describing the data"),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Keep a file that describes the data (a data dictionary, a codebook, a paper) as a source
    document: its text and the hash of the file, in the Study Record under who uploaded it. The
    size limit is the Workspace's ``document_max_bytes``; a scanned PDF has no text and is
    refused."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    limits = await _run(request, workspace, principal, service.params)
    most = limits["params"]["document_max_bytes"]
    data = await file.read(most + 1)
    if len(data) > most:
        raise APIError(413, "FILE_TOO_LARGE", f"A document is at most {most} bytes")
    name = (file.filename or "document").replace("\\", "/").rsplit("/", 1)[-1][-200:]
    return ok(
        await _run(request, workspace, principal, lambda r: service.upload_document(r, name, data))
    )


@router.get("/runs/{run_id}", response_model=ApiResponse[dict[str, Any]])
async def read_run(
    project_id: UUID,
    workspace_id: UUID,
    run_id: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A run of the agent's code: the command, the hashes of the tables and the image, how it
    ended and its output after the disclosure check (never a row)."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    found = await _run(request, workspace, principal, lambda r: service.run_of(r, run_id))
    if found is None:
        raise APIError(404, "NOT_FOUND", "Run was not found")
    return ok(found)


@router.post("/findings/{finding_id}/classification", response_model=ApiResponse[dict[str, Any]])
async def classify_finding(
    project_id: UUID,
    workspace_id: UUID,
    finding_id: str,
    body: Classification,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A new version of the finding: an error, a signal, or still unknown, with why."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _actor_id(principal)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: service.classify(r, finding_id, body.status, body.reason, by),
        )
    )


class KeepAsIs(BaseModel):
    reason: str = Field(min_length=1, max_length=2000)


@router.post("/findings/{finding_id}/keep", response_model=ApiResponse[dict[str, Any]])
async def keep_finding_as_is(
    project_id: UUID,
    workspace_id: UUID,
    finding_id: str,
    body: KeepAsIs,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher's decision to leave what a finding names as it is, with why: no step,
    and a limitation of its columns that the handoff carries."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _actor_id(principal)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: service.keep_as_is(r, finding_id, body.reason, by),
        )
    )


@router.get("/steps", response_model=ApiResponse[list[dict[str, Any]]])
async def list_steps(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.steps))


@router.post("/steps/{step_id}/preview", status_code=202, response_model=ApiResponse[JobItem])
async def preview_step(
    project_id: UUID,
    workspace_id: UUID,
    step_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """The measured effect of the step on the exploration rows, and its row-locality signal."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return await _job(
        request, workspace, principal, "preview", lambda r: service.preview(r, step_id)
    )


@router.get("/versions", response_model=ApiResponse[list[dict[str, Any]]])
async def list_versions(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The clean versions of the latest data version, each with its recipe."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.versions))


@router.get("/compare", response_model=ApiResponse[dict[str, Any]])
async def read_version_comparison(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    pair: Comparison = Depends(),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Compare two clean version IDs from this run without creating a background job."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    found = await _run(request, workspace, principal, lambda r: service.compare(r, pair.a, pair.b))
    return ok(found)


@router.post("/compare", status_code=202, response_model=ApiResponse[JobItem])
async def compare_versions(
    project_id: UUID,
    workspace_id: UUID,
    body: Comparison,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """Four answers about two clean versions: which steps differ, their effect, why, who
    approved."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return await _job(
        request, workspace, principal, "compare", lambda r: service.compare(r, body.a, body.b)
    )


@router.post("/verify", status_code=202, response_model=ApiResponse[JobItem])
async def verify_version(
    project_id: UUID,
    workspace_id: UUID,
    body: VerifyRun,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """The five conditions on a clean version (the head now by default), with the
    rebuild in a new process, and its label."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    review = await critic.ends_here(db, workspace)
    await db.commit()
    answer = await _job(
        request, workspace, principal, "verify", lambda r: service.verify(r, body.version)
    )
    if review:  # by code: the assistant cannot skip it
        verifying = jobs_of(request.app.state).tasks.get(answer.data.id)
        critic.start(request.app.state, workspace.id, principal.user.id, after=verifying)
    return answer


class Decision(BaseModel):
    answer: Answer = Field(description="`limit`: it stands and travels on the label")
    reason: str = Field(min_length=1, max_length=4000)


@router.post("/critique", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def start_critic_review(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Run the independent critique again now: a blind analysis on the critic's own model,
    locked, then the comparison with the assistant's work. Its state is read from
    ``critique``."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await ensure_turn_allowed(request.app.state, db, project_id)
    await db.commit()
    if not critic.start(request.app.state, workspace.id, principal.user.id, asked=True):
        raise APIError(409, "CRITIQUE_RUNNING", "A critique of this Workspace is running")
    return ok({"state": "running"})


@router.get("/critique", response_model=ApiResponse[dict[str, Any] | None])
async def read_critic_review(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any] | None]:
    """The latest critique: its state (running, done, not_independent, stale, failed, or
    unavailable once it failed again), the critic's
    own findings, each difference with how code judged it, and the limitations it puts on the
    label."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    if background_of(request.app.state).running(workspace.id):
        return ok({"state": "running"})
    async with study_reads(request.app.state, workspace.id) as reads:
        return ok(await critic.latest(reads, workspace))


@router.post("/critique/disagreements/{index}/decision", response_model=ApiResponse[dict[str, Any]])
async def decide_disagreement(
    project_id: UUID,
    workspace_id: UUID,
    index: int,
    body: Decision,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher answers a point of the review, and why. Nothing is applied by itself: a step
    goes through its own review."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return ok(
        await critic.resolve(
            request.app.state,
            workspace,
            principal.user.id,
            index,
            body.answer,
            body.reason,
        )
    )


@router.get("/coverage", response_model=ApiResponse[dict[str, Any]])
async def read_coverage(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """For each kind of error of the catalogue: checked (by which checks), not applicable (why)
    or not checked. A read: the card is computed, not written to the record, so it has no id."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: {**service.coverage_card(service.cleaning(r), keep=False), "id": None},
        )
    )


@router.get("/features", response_model=ApiResponse[list[dict[str, Any]]])
async def list_features(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """Every feature in its latest state: its formula, source columns, why, how it learns, its
    claim, and the runs and looks the study record held when it was made."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.features))


@router.get("/patterns", response_model=ApiResponse[list[dict[str, Any]]])
async def list_patterns(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """Every pattern in its latest state, with its run, its claim, the runs and looks beside it
    and the candidate question it raises (generated after looking)."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.patterns))


@router.get("/jobs/{job_id}", response_model=ApiResponse[JobItem])
async def read_job(
    project_id: UUID,
    workspace_id: UUID,
    job_id: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    async with study_reads(request.app.state, workspace.id) as reads:
        state = await job_state(reads, workspace.id, job_id)
    if state is None:
        raise APIError(404, "NOT_FOUND", "Job was not found")
    return ok(JobItem(**state))


# ---- the picture story and the gate of the outcome --------------------------------------


@router.get("/eda", response_model=ApiResponse[JobItem | None])
async def read_eda(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem | None]:
    """Read the selected run's last successful chart job without starting another one."""
    await _data_workspace(db, principal, project_id, workspace_id, write=False)
    saved = await db.scalar(
        select(StudyRecord.payload)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind == FINISHED,
            StudyRecord.payload["job"].as_string() == "eda",
        )
        .order_by(StudyRecord.seq.desc())
        .limit(1)
    )
    if saved is None:
        return ok(None)
    return ok(JobItem(id=saved["job_id"], kind="eda", status="finished", result=saved["result"]))


@router.post("/eda", status_code=202, response_model=ApiResponse[JobItem])
async def tell_story(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """The charts of the latest data version in seven layers, each a Vega-Lite 5 spec of
    summaries with its explanation in three levels, n and the part of the rows it read. The chart
    of the outcome is not among them: it opens through ``eda/outcome``."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return await _job(request, workspace, principal, "eda", service.eda)


@router.post("/eda/outcome", response_model=ApiResponse[dict[str, Any]])
async def show_outcome(
    project_id: UUID,
    workspace_id: UUID,
    body: OutcomeAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Each column's relation with the outcome against the noise bar of shuffles, labelled
    exploratory. Refused before the seal (409 NOT_SEALED), unless the Workspace was opened with a
    purpose (``data/open``) and may go without one. The prediction (empty when none was stated:
    the chart then says so) and the look based on it are recorded first."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    unsealed = await opening(db, workspace) is not None
    await db.commit()
    expected, note = list(body.expected), body.note
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: service.outcome(r, expected, note, allow_unsealed=unsealed),
        )
    )


@router.get("/eda/outcome/shapes", response_model=ApiResponse[dict[str, Any] | None])
async def read_outcome_shapes(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any] | None]:
    """How the outcome changes along each column its chart compared, as groups of rows (a count
    and the middle half of the outcome, or the share of one level): null until a prediction opened
    that chart (``eda/outcome``). Only a read: it records nothing."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.outcome_shapes))


# ---- a side branch: questions in plain words, answered by Data Formulator ---------------------


class FormulatorAsk(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@router.post("/ask", response_model=ApiResponse[dict[str, Any]])
async def ask_formulator(
    project_id: UUID,
    workspace_id: UUID,
    body: FormulatorAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A question in plain words about the Workspace's table, answered by Data Formulator with
    its code, at most 200 result rows and a chart. Outside the phases: the answer is kept nowhere.
    Before the seal the outcome column is left out; after it, only the exploration rows are read,
    and the read is a look in the study record (``part``, ``with_outcome`` say which). 503
    FORMULATOR_OFF when the explorer or the model is not configured."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    unsealed = await opening(db, workspace) is not None
    await db.commit()
    if not request.app.state.settings.explorer_url:
        raise APIError(503, "FORMULATOR_OFF", "Data Formulator is not available on this server.")
    model = await formulator.model(db, request.app.state, project_id, principal.user.id)
    await names.read(request.app.state, project_id, principal.user.id, workspace=workspace)
    read, version_id = await _run(
        request, workspace, principal,
        lambda r: (
            formulator.table(r, allow_unsealed=unsealed, without=r.personal), r.opened_from
        ),
    )  # fmt: skip
    read = await workspace_read(db, project_id, version_id, read)
    answer = await formulator.ask(
        request.app.state, model, read, told(body.question, list(read.personal))
    )
    answer.pop("dialog", None)  # Data Formulator's conversation never leaves the server
    return ok(answer)


# ---- the handoff --------------------------------------------------------------------


@router.get("/handoff/questions", response_model=ApiResponse[list[dict[str, Any]]])
async def list_timing_questions(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """For each column related to the outcome above the noise bar: is it known before the
    outcome? With the answer once given."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.timing_questions))


@router.post("/handoff/answers", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def answer_timing(
    project_id: UUID,
    workspace_id: UUID,
    body: TimingAnswer,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Whether a column is known before the outcome; one known only after it is handed on as a
    forbidden predictor. A later answer of the same person replaces this one."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    column = body.column
    await _run(request, workspace, principal, lambda r: service.ask_timing(r, [column]))
    moment = BEFORE_OUTCOME if body.known_before else AFTER_OUTCOME
    async with study_writes(request.app.state, workspace_id) as writes:
        actor = Actor("user", principal.user.id)
        await state(writes, workspace_id, actor, column, "timing", moment, because=body.reason)
    return ok(await _run(request, workspace, principal, lambda r: service.timing_answer(r, column)))


@router.post("/handoff/views", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def create_purpose_view(
    project_id: UUID,
    workspace_id: UUID,
    body: PurposeViewCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Layer 3: the columns and rows of the clean version for one purpose, every row
    filter with why. Rows are never chosen by the outcome, and a view that holds the outcome may
    not hold a forbidden column."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _actor_id(principal)
    asked = body.model_dump()
    return ok(
        await _run(request, workspace, principal, lambda r: service.purpose_view(r, by, **asked))
    )


@router.get("/handoff", response_model=ApiResponse[dict[str, Any]])
async def read_handoff(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The handoff document of the clean version, valid against the versioned schema
    ``handoff/schema``: constraints, purpose views, readiness, verification, open questions."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.handoff))


@router.get("/handoff/schema", response_model=ApiResponse[dict[str, Any]])
async def read_handoff_schema(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(service.handoff_core.SCHEMA)


@router.get("/progress", response_model=ApiResponse[dict[str, Any]])
async def read_progress(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The nine phases with their state, the constraints, the limitations, the coverage card and
    the clean label. The handoff is done while a version published from the Workspace's recipe
    is active."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    published = await published_from_recipe(db, workspace)
    await db.commit()
    critique = await critic.state_of(request.app.state, workspace)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: {
                **service.progress(r, published, critique),
                "publication_review": critic.publication_review(critique),
                "open_blockers": critic.open_blockers(critique),
            },
        )
    )


@router.get("/studio-summary", response_model=ApiResponse[dict[str, Any]])
async def read_studio_summary(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Read display summaries from the selected run without starting work or writing."""
    from management.workspace.data import lifecycle, studio_summary
    from management.workspace.data.jobs import KNOWN, at_revision, refusal
    from management.workspace.data.store import load, projections_of

    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    published = await published_from_recipe(db, workspace)
    jobs = {}
    for kind in ("checks", "eda"):
        payload = await db.scalar(
            select(StudyRecord.payload)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind == FINISHED,
                StudyRecord.payload["job"].as_string() == kind,
            )
            .order_by(StudyRecord.seq.desc())
            .limit(1)
        )
        jobs[kind] = payload.get("result") if isinstance(payload, dict) else None
    await db.commit()
    critique = await critic.state_of(request.app.state, workspace)
    async with jobs_of(request.app.state)._lock(workspace.id):
        try:
            async with study_reads(request.app.state, workspace.id) as reads:
                revision = await lifecycle.latest_revision(reads, workspace)
                record = await load(reads, request.app.state, workspace)
                await at_revision(request.app.state, reads, record, revision)
                result = studio_summary.summarize(
                    record, published, critique, jobs.get("checks"), jobs.get("eda")
                )
        except KNOWN as error:
            raise refusal(error) from error
        finally:
            # Derived core objects from a read must not enter the shared projection or be saved.
            projections_of(request.app.state).drop(workspace.id)
    return ok(result)


@router.get("/params", response_model=ApiResponse[dict[str, Any]])
async def read_params(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Workspace's thresholds, every change made to them (who, old, new, why) and the bounds
    of the integrity rules no change crosses."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.params))


@router.post("/params", response_model=ApiResponse[dict[str, Any]])
async def change_params(
    project_id: UUID,
    workspace_id: UUID,
    body: ParamsChangeAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Change one threshold of this Workspace, with why. The change goes into the Study Record;
    what the old thresholds made is marked stale and nothing runs again by itself. A value past
    the bound of an integrity rule is refused."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _actor_id(principal)
    made = await _run(
        request,
        workspace,
        principal,
        lambda r: service.change_param(r, body.field, body.value, body.reason, by),
    )
    stale = await service.mark_stale_after_params(
        request.app.state, workspace.id, made["change"], made["computed"]
    )
    return ok({"change": made["change"], "stale": stale})


@router.get("/context", response_model=ApiResponse[dict[str, Any] | None])
async def read_context(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any] | None]:
    """The context of the data the agent settled (or the researcher corrected): domain, evidence,
    the readings set aside, certainty and datasheet."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.data_context))


@router.post("/context", response_model=ApiResponse[dict[str, Any]])
async def correct_context(
    project_id: UUID,
    workspace_id: UUID,
    body: ContextCorrection,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher corrects the context, with why: a new version; what rested on the old one
    goes stale."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _actor_id(principal)
    made = await _run(
        request,
        workspace,
        principal,
        lambda r: service.correct_data_context(
            r, by, reason=body.reason, domain=body.domain, datasheet=body.datasheet
        ),
    )
    await service.mark_stale_after_context(
        request.app.state, workspace.id, made["context"], made["replaced"]
    )
    return ok(made["context"])


@router.get("/skills", response_model=ApiResponse[list[dict[str, Any]]])
async def list_skills(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The Skills the agents of this Workspace read, from the Skill Registry: the version each
    reads (pinned once read), its hash, and ``upgrade`` when a newer version is offered."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await skill_context.list_skills(request.app.state, workspace))


@router.post("/skills/{name}/upgrade", response_model=ApiResponse[dict[str, Any]])
async def upgrade_skill(
    project_id: UUID,
    workspace_id: UUID,
    name: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Accept the newer version of a pinned Skill: the Workspace pins it from now on, and the
    Study Record says so. Results built on reads of the old version do not change."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return ok(
        await skill_context.upgrade_skill(request.app.state, workspace, name, principal.user.id)
    )


# ---- the cards of what was found and what is proposed -------------------------------------------


class Technical(BaseModel):
    text: str
    sources: list[dict[str, Any]]


class Levels(BaseModel):
    short: str = Field(description="One sentence.")
    paragraph: str
    technical: Technical


class FindingCard(BaseModel):
    id: str
    kind: str
    columns: list[str]
    observed: str
    numbers: dict[str, Any]
    readings: list[str] | None
    status: Literal["error", "signal", "unknown"]
    attention: Literal["first", "look", "more"] = Field(
        description="Where to show it: `first` likely wrong data, `look` strange but maybe real, "
        "`more` good to know (fold it away, never drop it). The cards come in this order."
    )
    status_basis: str
    explanation: Levels
    missing: dict[str, str] = Field(description="For each null field, why it is null.")


class ProposalCard(BaseModel):
    id: str
    source: Literal["working_revision"]
    state: str
    what: dict[str, Any]
    tier: dict[str, Any]
    why: dict[str, Any] = Field(description="`reason`, and the `numbers` of the findings.")
    impact: dict[str, Any] | None
    risk: str | None
    alternatives: list[dict[str, Any]] | None
    question_effect: dict[str, Any] | None
    missing: dict[str, str] = Field(description="For each null field, why it is null.")


class Cards(BaseModel):
    findings: list[FindingCard]
    proposals: list[ProposalCard]
    missing: str | None = Field(description="Why the Study Record gave no card.")


@router.get("/cards", response_model=ApiResponse[Cards])
async def read_cards(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[Cards]:
    """A card for each finding (three levels of explanation) and for each step of the latest
    Working Revision."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    removed = await dossier.removed_steps(db, workspace)
    await db.commit()
    found = await _run(request, workspace, principal, lambda r: dossier.core_cards(r, removed))
    return ok(Cards(**found))
