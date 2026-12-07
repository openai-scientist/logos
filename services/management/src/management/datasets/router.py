import logging
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    manages,
    require_project_access,
)
from management.audit.service import record_audit
from management.connections.connectors import ConnectorFactory, get_connector_factory
from management.connections.connectors.gate import ConnectionGate, get_connection_gate
from management.connections.service import (
    READ_ERRORS,
    saved_connection,
)
from management.core.errors import APIError
from management.core.responses import (
    ApiResponse,
    ErrorResponse,
    ok,
    paginated,
    request_id_context,
)
from management.core.search import SearchTerm, matches
from management.core.sessions import (
    Principal,
    require_active_csrf,
    require_active_principal,
    require_recent_auth,
)
from management.datasets.dataset_ingest import (
    UploadOutcome,
    append_version,
    create_dataset_with_version,
    dataset_is_local,
    media_type_for,
    name_exists,
    name_taken,
    upload_target,
)
from management.datasets.models import Dataset, DatasetVersion
from management.datasets.preview import mask, read_rows
from management.datasets.schemas import (
    DatasetItem,
    DatasetPatch,
    DatasetPreview,
    DatasetUploadMeta,
    DatasetUploadResponse,
    DatasetVersionItem,
    ImportDataset,
    ImportVersion,
    UploadResult,
    _clean_name,
)
from management.datasets.service import (
    _dataset_item,
    _get_dataset,
    _import_csv,
    _latest_versions,
    _version_item,
    receive_csv,
    require_dataset_reader,
)
from management.db.session import get_db
from management.infra.file_store import (
    FileStore,
    attachment_headers,
    get_file_store,
)
from management.infra.secret_box import SecretBox, get_secret_box
from management.projects.legal_holds import ensure_no_legal_hold
from management.projects.project_status import refresh_project_status
from management.projects.settings_service import effective_section
from management.research.models import ResearchRun
from management.workspace.models import StudyRecord

router = APIRouter(prefix="/projects/{project_id}/datasets", tags=["datasets"])
logger = logging.getLogger("management.datasets")


DATASET_ERRORS = {
    403: {
        "model": ErrorResponse,
        "description": "Project Manager or Researcher role is required (ROLE_REQUIRED), or a "
        "Reviewer while `access.reviewers_see_data` is off (DATASET_ACCESS_DENIED)",
    },
    404: {"model": ErrorResponse, "description": "The project or dataset was not found"},
    409: {"model": ErrorResponse, "description": "The project is archived or the name is taken"},
}


UPLOAD_ERRORS = {
    **DATASET_ERRORS,
    413: {
        "model": ErrorResponse,
        "description": "The file is larger than the upload limit, or the data file in a zip is "
        "larger than the dataset engine reads (DATASET_TOO_LARGE)",
    },
    415: {
        "model": ErrorResponse,
        "description": "Only .csv, .tsv, .xlsx, .sav, .zsav, .dta and .zip files are accepted",
    },
    422: {
        "model": ErrorResponse,
        "description": "The file is not a usable dataset (INVALID_DATASET), or its type is "
        "not in the project's `data.types` (DATASET_FILE_TYPE_NOT_ALLOWED)",
    },
}

READ_ERRORS_403 = {403: DATASET_ERRORS[403], 404: DATASET_ERRORS[404]}
# Raw rows and files are never kept by a browser or a proxy cache.
NO_STORE = {"Cache-Control": "private, no-store"}


def _upload_response(
    dataset: Dataset, version: DatasetVersion, outcome: UploadOutcome, message: str
) -> DatasetUploadResponse:
    return DatasetUploadResponse(
        message=message,
        data=_dataset_item(dataset, version),
        meta=DatasetUploadMeta(
            request_id=request_id_context.get(),
            upload=UploadResult(
                outcome=outcome, dataset_id=str(dataset.id), version_id=str(version.id)
            ),
        ),
    )


SAME_NAME_DESCRIPTION = (
    " A name the project already has (ignoring case) follows `data.same_name`: `version` "
    "adds the file as that dataset's next version, `copy` makes a dataset named `<name> (2)`, "
    "`(3)`, ... `meta.upload.outcome` says which happened; `data` is always the dataset with "
    "its new `latest_version`."
)


IMPORT_ERRORS = {
    **READ_ERRORS,
    404: {
        "model": ErrorResponse,
        "description": "The project, dataset or connection was not found",
    },
    413: {"model": ErrorResponse, "description": "The rows are larger than a dataset file may be"},
    422: {
        "model": ErrorResponse,
        "description": (
            "`INVALID_DATASET` when the rows cannot be a dataset (none at all, or columns "
            "without distinct names), `SOURCE_INVALID` when the table or query is the "
            "problem, `CONNECTION_FAILED` when the server could not be used; `error.reason` "
            "says which"
        ),
    },
}


@router.get(
    "",
    response_model=ApiResponse[list[DatasetItem]],
    summary="List the project's datasets",
    description=(
        "Each dataset comes with its newest version. Any project member can read, except a "
        "Reviewer while `access.reviewers_see_data` is off (403 DATASET_ACCESS_DENIED)."
    ),
    responses=READ_ERRORS_403,
)
async def list_datasets(
    project_id: UUID,
    q: SearchTerm = None,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[DatasetItem]]:
    await require_dataset_reader(db, principal, project_id)
    filters = [Dataset.project_id == project_id]
    if q:
        filters.append(matches(q, Dataset.name))
    total = int(await db.scalar(select(func.count()).select_from(Dataset).where(*filters)) or 0)
    datasets = (
        await db.scalars(
            select(Dataset)
            .where(*filters)
            .order_by(Dataset.created_at.desc(), Dataset.id)
            .limit(limit)
            .offset(offset)
        )
    ).all()
    latest = await _latest_versions(db, [dataset.id for dataset in datasets])
    return paginated(
        [_dataset_item(dataset, latest.get(dataset.id)) for dataset in datasets],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=DatasetUploadResponse,
    status_code=201,
    summary="Upload a new dataset",
    description=(
        "Send a multipart form with `name`, optional `description`, and one file: a UTF-8 `.csv` "
        "(comma-separated) or `.tsv` (tab-separated) file, an Excel `.xlsx` workbook (its first "
        "sheet is stored as CSV), an SPSS `.sav` or `.zsav` file, a Stata `.dta` file, or a `.zip` "
        "holding one such data file (`.csv`, `.tsv`, `.sav`, `.zsav` or `.dta`; the largest one is "
        "the data) and optional codebook tables. "
        "The file becomes version 1. Project Manager or Researcher only. The file type must be "
        "in the project's `data.types` (`CSV`, `Excel`)." + SAME_NAME_DESCRIPTION
    ),
    responses=UPLOAD_ERRORS,
)
async def create_dataset(
    project_id: UUID,
    request: Request,
    name: str = Form(min_length=2, max_length=160),
    description: str | None = Form(default=None, max_length=5000),
    file: UploadFile = File(
        description="CSV, TSV, .xlsx workbook, SPSS (.sav, .zsav), Stata (.dta) or .zip file"
    ),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> DatasetUploadResponse:
    try:
        name = _clean_name(name)
    except ValueError as exc:
        raise APIError(422, "VALIDATION_ERROR", str(exc)) from exc
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    data, dataset_id = await upload_target(db, project_id, name)

    # The file is stored before any lock is taken, so a slow upload never blocks the project.
    version_id = uuid4()
    csv = await receive_csv(
        file.filename,
        file.file,
        store,
        version_id,
        project_id,
        dataset_id,
        request.app.state.settings.dataset_max_upload_bytes,
        data,
    )
    dataset, version, outcome = await create_dataset_with_version(
        db,
        store,
        project_id=project_id,
        principal=principal,
        dataset_id=dataset_id,
        name=name,
        description=description,
        csv=csv,
        request_id=getattr(request.state, "request_id", None),
    )
    return _upload_response(dataset, version, outcome, "Dataset uploaded")


@router.post(
    "/from-connection",
    response_model=DatasetUploadResponse,
    status_code=201,
    summary="Import a new dataset from a data connection",
    description=(
        "Reads one table, one SELECT statement or one time series through a saved connection "
        "and stores the "
        "rows as version 1, a CSV file checked the way an upload is. The request stays open "
        "until the rows are in, which can take minutes: when it times out on the way, list "
        "the datasets before trying again, since the import may still have finished. "
        "A result too large for a dataset file is refused (413), never cut. "
        "Project Manager or Researcher only. Rows read from a connection are a table, not "
        "an uploaded file, so `data.types` does not apply." + SAME_NAME_DESCRIPTION
    ),
    responses=IMPORT_ERRORS,
)
async def import_dataset(
    project_id: UUID,
    body: ImportDataset,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
    box: SecretBox | None = Depends(get_secret_box),
    gate: ConnectionGate = Depends(get_connection_gate),
    factory: ConnectorFactory = Depends(get_connector_factory),
) -> DatasetUploadResponse:
    saved = await saved_connection(db, principal, project_id, body.connection_id, box, gate)
    _, dataset_id = await upload_target(db, project_id, body.name)

    csv = await _import_csv(
        request, db, store, gate, factory, project_id, dataset_id, principal, body, saved
    )
    dataset, version, outcome = await create_dataset_with_version(
        db,
        store,
        project_id=project_id,
        principal=principal,
        dataset_id=dataset_id,
        name=body.name,
        description=body.description,
        csv=csv,
        request_id=getattr(request.state, "request_id", None),
    )
    return _upload_response(dataset, version, outcome, "Dataset imported")


@router.get(
    "/{dataset_id}",
    response_model=ApiResponse[DatasetItem],
    summary="Get a dataset",
    responses=READ_ERRORS_403,
)
async def get_dataset(
    project_id: UUID,
    dataset_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[DatasetItem]:
    await require_dataset_reader(db, principal, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    latest = await _latest_versions(db, [dataset.id])
    return ok(_dataset_item(dataset, latest.get(dataset.id)))


@router.patch(
    "/{dataset_id}",
    response_model=ApiResponse[DatasetItem],
    summary="Rename or describe a dataset",
    description="Changes the label only; uploaded files never change.",
    responses=DATASET_ERRORS,
)
async def update_dataset(
    project_id: UUID,
    dataset_id: UUID,
    body: DatasetPatch,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[DatasetItem]:
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    if not body.model_fields_set:
        raise APIError(422, "EMPTY_UPDATE", "Provide at least one dataset field to update")
    dataset = await _get_dataset(db, project_id, dataset_id)
    if "name" in body.model_fields_set and await name_taken(
        db, project_id, body.name, except_id=dataset.id
    ):
        raise name_exists()
    for field in body.model_fields_set:
        setattr(dataset, field, getattr(body, field))
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="dataset.updated",
        resource_type="dataset",
        resource_id=dataset.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"fields": sorted(body.model_fields_set)},
    )
    await db.flush()
    latest = await _latest_versions(db, [dataset.id])
    return ok(_dataset_item(dataset, latest.get(dataset.id)), "Dataset updated")


@router.delete(
    "/{dataset_id}",
    response_model=ApiResponse[None],
    summary="Delete a dataset and all its versions",
    description=(
        "Only the member who uploaded the dataset, or a Project Manager: anyone else gets "
        "`DATASET_OWNER_ONLY` (403). Only a dataset no research run has used: a run must "
        "always be traceable to its input, so `DATASET_IN_USE` (409) names how many runs use "
        "it instead."
    ),
    responses=DATASET_ERRORS,
)
async def delete_dataset(
    project_id: UUID,
    dataset_id: UUID,
    request: Request,
    principal: Principal = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[None]:
    await lock_project_scope(db, project_id)
    project, membership = await require_project_access(
        db, principal, project_id, contribute=True, lock=True
    )
    ensure_writable_project(project)
    await ensure_no_legal_hold(db, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    # Deleting data somebody else brought in is not a Researcher's call to make.
    if dataset.created_by_user_id != principal.user.id and not manages(membership):
        raise APIError(
            403,
            "DATASET_OWNER_ONLY",
            "Only the member who uploaded this dataset or a Project Manager can delete it.",
        )
    versions = (
        await db.scalars(select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id))
    ).all()
    version_ids = [version.id for version in versions]
    runs = int(
        await db.scalar(
            select(func.count())
            .select_from(ResearchRun)
            .where(
                or_(
                    ResearchRun.dataset_version_id.in_(version_ids),
                    ResearchRun.validation_dataset_version_id.in_(version_ids),
                )
            )
        )
        or 0
    )
    if runs:
        raise APIError(
            409,
            "DATASET_IN_USE",
            f"{dataset.name} is used by {runs} research run{'s' if runs != 1 else ''} "
            "and can't be deleted",
        )
    # A data Workspace's recipe (a Study Record object) names the version it was opened from.
    opened = {str(version_id) for version_id in version_ids}
    recipes = await db.scalars(
        select(StudyRecord.payload).where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_kind == "recipe",
            StudyRecord.version == 1,
        )
    )
    if any(payload["data"].get("opened_from_version_id") in opened for payload in recipes):
        raise APIError(
            409,
            "DATASET_IN_USE",
            f"A Workspace works on a version of {dataset.name}, so it can't be deleted",
        )
    storage_keys = [version.storage_key for version in versions if version.storage_key]
    # Children before their parents: published, then intake, then raw files.
    for kind in ("published", "intake", "raw"):
        for version in sorted(
            (v for v in versions if v.kind == kind), key=lambda v: v.created_at, reverse=True
        ):
            await db.delete(version)
            await db.flush()
    await db.delete(dataset)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="dataset.deleted",
        resource_type="dataset",
        resource_id=dataset_id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"name": dataset.name, "versions": len(versions)},
    )
    await refresh_project_status(db, project)
    # Commit first: a row pointing at a missing file is worse than a file nothing points at.
    await db.commit()
    for key in storage_keys:
        try:
            await store.delete(key)
        except Exception:
            logger.warning("stored file was not removed", exc_info=True, extra={"key": key})
    return ok(None, "Dataset deleted")


@router.get(
    "/{dataset_id}/versions",
    response_model=ApiResponse[list[DatasetVersionItem]],
    summary="List a dataset's versions, newest first",
    responses=READ_ERRORS_403,
)
async def list_dataset_versions(
    project_id: UUID,
    dataset_id: UUID,
    kind: Literal["raw", "intake", "published", "all"] = Query(
        default="raw",
        description=(
            "Which kind of version to list: raw files (the default), their intakes, "
            "published versions, or all of them. Each kind is numbered on its own."
        ),
    ),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[DatasetVersionItem]]:
    await require_dataset_reader(db, principal, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    filters = [DatasetVersion.dataset_id == dataset.id]
    if kind != "all":
        filters.append(DatasetVersion.kind == kind)
    total = int(
        await db.scalar(select(func.count()).select_from(DatasetVersion).where(*filters)) or 0
    )
    versions = (
        await db.scalars(
            select(DatasetVersion)
            .where(*filters)
            .order_by(DatasetVersion.version_number.desc(), DatasetVersion.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    return paginated(
        [_version_item(version) for version in versions], total=total, limit=limit, offset=offset
    )


@router.post(
    "/{dataset_id}/versions",
    response_model=ApiResponse[DatasetVersionItem],
    status_code=201,
    summary="Upload a new version of a dataset",
    description=(
        "A `.csv`, `.tsv`, `.xlsx`, `.sav`, `.zsav`, `.dta` or `.zip` file, as for a new dataset, "
        "within the project's "
        "`data.types`. Earlier versions stay as they are. Project Manager or Researcher only."
    ),
    responses=UPLOAD_ERRORS,
)
async def add_dataset_version(
    project_id: UUID,
    dataset_id: UUID,
    request: Request,
    file: UploadFile = File(
        description="CSV, TSV, .xlsx workbook, SPSS (.sav, .zsav), Stata (.dta) or .zip file"
    ),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[DatasetVersionItem]:
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    await _get_dataset(db, project_id, dataset_id)

    version_id = uuid4()
    csv = await receive_csv(
        file.filename,
        file.file,
        store,
        version_id,
        project_id,
        dataset_id,
        request.app.state.settings.dataset_max_upload_bytes,
        await effective_section(db, project_id, "data"),
    )
    version = await append_version(
        db,
        store,
        project_id=project_id,
        principal=principal,
        dataset_id=dataset_id,
        csv=csv,
        request_id=getattr(request.state, "request_id", None),
    )
    return ok(_version_item(version), "Dataset version uploaded")


@router.post(
    "/{dataset_id}/versions/from-connection",
    response_model=ApiResponse[DatasetVersionItem],
    status_code=201,
    summary="Import a new version of a dataset from a data connection",
    description=(
        "Reads the source again and stores what it holds now as the next version; earlier "
        "versions stay as they are. Importing the same source twice gives two versions. "
        "The request stays open until the rows are in: when it times out on the way, list "
        "the versions before trying again. Project Manager or Researcher only."
    ),
    responses=IMPORT_ERRORS,
)
async def import_dataset_version(
    project_id: UUID,
    dataset_id: UUID,
    body: ImportVersion,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
    box: SecretBox | None = Depends(get_secret_box),
    gate: ConnectionGate = Depends(get_connection_gate),
    factory: ConnectorFactory = Depends(get_connector_factory),
) -> ApiResponse[DatasetVersionItem]:
    saved = await saved_connection(db, principal, project_id, body.connection_id, box, gate)
    await _get_dataset(db, project_id, dataset_id)

    csv = await _import_csv(
        request, db, store, gate, factory, project_id, dataset_id, principal, body, saved
    )
    version = await append_version(
        db,
        store,
        project_id=project_id,
        principal=principal,
        dataset_id=dataset_id,
        csv=csv,
        request_id=getattr(request.state, "request_id", None),
    )
    return ok(_version_item(version), "Dataset version imported")


@router.get(
    "/{dataset_id}/versions/{version_id}/download",
    summary="Download the file of a dataset version",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"*/*": {}}, "description": "The version's stored file"},
        **READ_ERRORS_403,
    },
)
async def download_dataset_version(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> StreamingResponse:
    await require_dataset_reader(db, principal, project_id)
    version = await _get_version(db, project_id, dataset_id, version_id)
    _require_raw(version)
    if version.storage == "local":
        raise dataset_is_local()
    if not await store.exists(version.storage_key):
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="dataset_version",
        resource_id=version.id,
        project_id=project_id,
        details={"what": "dataset_file", "dataset_id": str(dataset_id)},
    )
    # End the transaction now so a slow download does not hold a database connection.
    await db.commit()
    media_type = media_type_for(version.original_filename)
    return StreamingResponse(
        store.open(version.storage_key),
        media_type=media_type + "; charset=utf-8" if media_type.startswith("text/") else media_type,
        headers={
            **attachment_headers(version.original_filename),
            **NO_STORE,
            "Content-Length": str(version.size_bytes),
        },
    )


def _require_raw(version: DatasetVersion) -> None:
    """Only a raw file is a file to download or preview: an intake or a published version is a
    table the Platform builds, and its rows never leave through these routes."""
    if version.kind != "raw":
        raise APIError(
            409,
            "DATASET_VERSION_NOT_RAW",
            "Only a raw file can be downloaded or previewed. Open this version in a data "
            "Workspace instead.",
        )


async def _get_version(
    db: AsyncSession, project_id: UUID, dataset_id: UUID, version_id: UUID
) -> DatasetVersion:
    dataset = await _get_dataset(db, project_id, dataset_id)
    version = await db.scalar(
        select(DatasetVersion).where(
            DatasetVersion.id == version_id, DatasetVersion.dataset_id == dataset.id
        )
    )
    if version is None:
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    return version


@router.get(
    "/{dataset_id}/versions/{version_id}/preview",
    response_model=ApiResponse[DatasetPreview],
    summary="Preview the first rows of a dataset version",
    description=(
        "Up to `limit` rows (at most 500) from the start of the file, read from no more than "
        "1 MiB of it. Cells are strings in file order. When `data.pii` and `data.mask` are both "
        "on, personal data is replaced by `[REDACTED]` before it leaves the server: cells "
        "holding an email address or a phone number, and every cell of a column whose header "
        "names a person (`name`, `full_name`, ...) or a personal identifier (`ssn`, "
        "`passport`, `cccd`, `student_id`, ...). Other names or identifiers are not detected. "
        "Masking applies to previews only; a download is the file as uploaded, for those "
        "allowed to read raw data. Same access as a download."
    ),
    responses=READ_ERRORS_403,
)
async def preview_dataset_version(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    response: Response,
    limit: int = Query(default=100, ge=1, le=500),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[DatasetPreview]:
    await require_dataset_reader(db, principal, project_id)
    version = await _get_version(db, project_id, dataset_id, version_id)
    _require_raw(version)
    if version.storage == "local":
        raise dataset_is_local()
    data = await effective_section(db, project_id, "data")
    if not await store.exists(version.storage_key):
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="dataset_version",
        resource_id=version.id,
        project_id=project_id,
        details={"what": "dataset_preview", "dataset_id": str(dataset_id), "limit": limit},
    )
    await db.commit()
    columns, rows = await read_rows(store, version.storage_key, limit)
    masking = data["pii"] and data["mask"]
    masked = mask(columns, rows) if masking else None
    response.headers.update(NO_STORE)
    return ok(
        DatasetPreview(
            dataset_id=str(dataset_id),
            version_id=str(version_id),
            columns=columns,
            rows=masked.rows if masked else rows,
            truncated=len(rows) < version.row_count,
            masking_applied=masking,
            masked_cells=masked.masked_cells if masked else 0,
            detection_status="ready" if masking else "off",
        )
    )
