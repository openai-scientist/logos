import asyncio
import hashlib
import json
import logging
import re
import tempfile
import zipfile
from contextlib import aclosing
from os import path as os_path
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.background import BackgroundTask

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
from management.datasets.approval_state import settle_new_version
from management.datasets.dataset_ingest import (
    UploadOutcome,
    append_version,
    create_dataset_with_version,
    dataset_is_local,
    ensure_file_type_allowed,
    media_type_for,
    name_exists,
    name_taken,
    upload_target,
)
from management.datasets.models import Dataset, DatasetVersion, DatasetVersionResource
from management.datasets.package import (
    combine_report,
    descriptor_write,
    inspect_collection,
    package_resources,
    resource_bytes,
    resource_item,
    synchronize_relations,
    upload_package,
    workbook_rows,
)
from management.datasets.personal_columns import stored_overrides
from management.datasets.preview import mask, read_rows
from management.datasets.progress import registry_of
from management.datasets.relations import (
    cached_relations,
    relations_cache_envelope,
    suggest_resources,
)
from management.datasets.schemas import (
    BulkDatasetIds,
    BulkDeletedItem,
    BulkDeleteResult,
    BulkFailedItem,
    DatasetItem,
    DatasetPatch,
    DatasetPreview,
    DatasetUploadMeta,
    DatasetUploadResponse,
    DatasetVersionItem,
    DatasetVersionRun,
    DatasetVersionUsage,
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
    decider_names,
    receive_csv,
    require_dataset_reader,
)
from management.datasets.table_inspection import DATA_TYPES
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


async def _upload_response(
    db: AsyncSession,
    dataset: Dataset,
    version: DatasetVersion,
    outcome: UploadOutcome,
    message: str,
) -> DatasetUploadResponse:
    return DatasetUploadResponse(
        message=message,
        data=_dataset_item(dataset, version, await decider_names(db, [dataset])),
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
        "Each dataset comes with its newest version and its `approval`. Any project member can "
        "read, except a "
        "Reviewer while `access.reviewers_see_data` is off (403 DATASET_ACCESS_DENIED)."
    ),
    responses=READ_ERRORS_403,
)
async def list_datasets(
    project_id: UUID,
    q: SearchTerm = None,
    approval_status: Literal["pending", "approved", "rejected"] | None = Query(
        default=None,
        description="Only datasets with this approval status.",
    ),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[DatasetItem]]:
    await require_dataset_reader(db, principal, project_id)
    filters = [Dataset.project_id == project_id]
    if q:
        filters.append(matches(q, Dataset.name))
    if approval_status is not None:
        filters.append(Dataset.approval_status == approval_status)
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
    names = await decider_names(db, list(datasets))
    return paginated(
        [_dataset_item(dataset, latest.get(dataset.id), names) for dataset in datasets],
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
    name_edited: bool = Form(default=False),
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
    dataset.name_edited = dataset.name_edited or name_edited
    return await _upload_response(db, dataset, version, outcome, "Dataset uploaded")


class CollectionProgressStart(BaseModel):
    files: list[str] = Field(min_length=1, max_length=20)


@router.post("/package/progress", status_code=201, response_model=ApiResponse[dict])
async def start_collection_progress(
    project_id: UUID,
    body: CollectionProgressStart,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    if any(not name or len(name) > 255 for name in body.files):
        raise APIError(422, "INVALID_DATASET", "Invalid upload file name.")
    ident = registry_of(request.app.state).create(project_id, principal.user.id, body.files)
    return ok({"id": ident, "status": "waiting"})


@router.get("/package/progress/{progress_id}", response_model=ApiResponse[dict])
async def read_collection_progress(
    project_id: UUID,
    progress_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await require_project_access(db, principal, project_id)
    return ok(
        registry_of(request.app.state).get(progress_id, project_id, principal.user.id).snapshot()
    )


@router.post(
    "/package/inspect",
    response_model=ApiResponse[dict],
    summary="Inspect a collection before creation",
)
async def inspect_dataset_package(
    project_id: UUID,
    request: Request,
    files: list[UploadFile] = File(),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    data_settings = await effective_section(db, project_id, "data")
    limit = request.app.state.settings.dataset_package_max_upload_bytes
    inputs = []
    total = 0
    for file in files:
        content = await file.read(limit + 1)
        total += len(content)
        if total > limit:
            raise APIError(413, "DATASET_TOO_LARGE", "The package is too large")
        inputs.append((file.filename or "", content))
    result = await run_in_threadpool(inspect_collection, inputs, limit)
    for resource in result["resources"]:
        if resource["row_count"] is not None:
            ensure_file_type_allowed(data_settings, DATA_TYPES["." + resource["format"]])
    return ok(result, "Collection inspected; no data has been saved")


@router.post(
    "/package",
    response_model=DatasetUploadResponse,
    status_code=201,
    summary="Create a dataset collection",
    description=(
        "Upload one ZIP or several files as an uncombined collection. A same-name dataset "
        "follows the project's data.same_name policy. If the response is lost, check the "
        "dataset list and versions before retrying; this operation has no idempotency key."
    ),
    responses=UPLOAD_ERRORS,
)
async def create_dataset_package(
    project_id: UUID,
    request: Request,
    name: str = Form(),
    name_edited: bool = Form(default=False),
    files: list[UploadFile] = File(),
    description: str | None = Form(default=None),
    progress_id: UUID | None = Form(default=None),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> DatasetUploadResponse:
    try:
        name = _clean_name(name)
    except ValueError as exc:
        raise APIError(422, "VALIDATION_ERROR", str(exc)) from exc
    await require_project_access(db, principal, project_id, contribute=True)
    progress = None
    if progress_id is not None:
        progress = registry_of(request.app.state).get(progress_id, project_id, principal.user.id)
        progress.claim([file.filename or "" for file in files])
    try:
        await lock_project_scope(db, project_id)
        project, _ = await require_project_access(
            db, principal, project_id, contribute=True, lock=True
        )
        ensure_writable_project(project)
        _, dataset_id = await upload_target(db, project_id, name)
        dataset, version, outcome = await upload_package(
            db,
            store,
            project_id,
            dataset_id,
            principal,
            files,
            request.app.state.settings.dataset_package_max_upload_bytes,
            getattr(request.state, "request_id", None),
            create_name=name,
            create_description=description,
            progress=progress,
        )
    except BaseException as error:
        if progress is not None and progress.status != "unknown":
            progress.finish("cancelled" if isinstance(error, asyncio.CancelledError) else "failed")
        raise
    dataset.name_edited = dataset.name_edited or name_edited
    return await _upload_response(db, dataset, version, outcome, "Dataset collection uploaded")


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
    return await _upload_response(db, dataset, version, outcome, "Dataset imported")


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
    return ok(_dataset_item(dataset, latest.get(dataset.id), await decider_names(db, [dataset])))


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
    if "name" in body.model_fields_set:
        dataset.name_edited = True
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
    return ok(
        _dataset_item(dataset, latest.get(dataset.id), await decider_names(db, [dataset])),
        "Dataset updated",
    )


async def _remove_dataset(
    db: AsyncSession,
    *,
    project_id: UUID,
    principal: Principal,
    membership,
    dataset: Dataset,
    request: Request,
) -> list[str]:
    """Delete one dataset's rows and say which stored files to remove once the commit is done.

    Every refusal is raised before anything changes, so a refused dataset leaves the session
    as it was and a caller may go on with the next one.
    """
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
    storage_keys.extend(
        await db.scalars(
            select(DatasetVersionResource.storage_key).where(
                DatasetVersionResource.version_id.in_(version_ids)
            )
        )
    )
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
        resource_id=dataset.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"name": dataset.name, "versions": len(versions)},
    )
    return storage_keys


async def _remove_files(store: FileStore, keys: list[str]) -> None:
    # The rows are committed first: a row pointing at a missing file is worse than a file
    # nothing points at.
    for key in keys:
        try:
            await store.delete(key)
        except Exception:
            logger.warning("stored file was not removed", exc_info=True, extra={"key": key})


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
    storage_keys = await _remove_dataset(
        db,
        project_id=project_id,
        principal=principal,
        membership=membership,
        dataset=dataset,
        request=request,
    )
    await refresh_project_status(db, project)
    await db.commit()
    await _remove_files(store, storage_keys)
    return ok(None, "Dataset deleted")


@router.post(
    "/bulk-delete",
    response_model=ApiResponse[BulkDeleteResult],
    summary="Delete several datasets at once",
    description=(
        "Up to 50 datasets. Each one follows the rules of a single delete: only its uploader "
        "or a Project Manager (`DATASET_OWNER_ONLY`), and only a dataset no research run has "
        "used (`DATASET_IN_USE`). A dataset that is refused or missing does not stop the "
        "others: the answer lists `deleted` and `failed`, each failure with its code. "
        "The project being archived, or under a legal hold, refuses the whole request, as it "
        "does a single delete. Needs a recent sign-in, like a single delete."
    ),
    responses=DATASET_ERRORS,
)
async def bulk_delete_datasets(
    project_id: UUID,
    body: BulkDatasetIds,
    request: Request,
    principal: Principal = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[BulkDeleteResult]:
    await lock_project_scope(db, project_id)
    project, membership = await require_project_access(
        db, principal, project_id, contribute=True, lock=True
    )
    ensure_writable_project(project)
    await ensure_no_legal_hold(db, project_id)
    deleted: list[BulkDeletedItem] = []
    failed: list[BulkFailedItem] = []
    storage_keys: list[str] = []
    for dataset_id in body.dataset_ids:
        try:
            dataset = await _get_dataset(db, project_id, dataset_id)
        except APIError as error:
            failed.append(
                BulkFailedItem(
                    id=str(dataset_id), name=None, code=error.code, message=error.message
                )
            )
            continue
        name = dataset.name
        try:
            storage_keys.extend(
                await _remove_dataset(
                    db,
                    project_id=project_id,
                    principal=principal,
                    membership=membership,
                    dataset=dataset,
                    request=request,
                )
            )
        except APIError as error:
            failed.append(
                BulkFailedItem(
                    id=str(dataset_id), name=name, code=error.code, message=error.message
                )
            )
            continue
        deleted.append(BulkDeletedItem(id=str(dataset_id), name=name))
    if deleted:
        await refresh_project_status(db, project)
    await db.commit()
    await _remove_files(store, storage_keys)
    count = len(deleted)
    return ok(
        BulkDeleteResult(deleted=deleted, failed=failed),
        f"{count} dataset{'s' if count != 1 else ''} deleted",
    )


# One archive may hold this much: a download is read from the store and written to a temporary file.
BULK_DOWNLOAD_MAX_BYTES = 1024 * 1024 * 1024
_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def _archive_name(taken: set[str], dataset_name: str, filename: str) -> str:
    """`<dataset name><extension of the uploaded file>`, made safe and unique inside the zip."""
    extension = os_path.splitext(filename)[1]
    stem = _UNSAFE_NAME.sub("_", dataset_name).strip(" .") or "dataset"
    name, number = f"{stem}{extension}", 1
    while name.casefold() in taken:
        number += 1
        name = f"{stem} ({number}){extension}"
    taken.add(name.casefold())
    return name


def _read_chunks(spool, size: int = 1024 * 1024):
    spool.seek(0)
    while chunk := spool.read(size):
        yield chunk


@router.post(
    "/bulk-download",
    summary="Download several datasets as one zip",
    description=(
        "The latest version of each dataset, as uploaded, in one zip named after the "
        "datasets. Same access as a single download, and one `data.delivered` audit event "
        "per file. A dataset not in this project is `NOT_FOUND` (404) and nothing is sent. "
        "A dataset without a stored file is left out and named in `_not_included.txt` in "
        "the zip; when none has a file, `NOTHING_TO_DOWNLOAD` (409). The files may add up to "
        "1 GiB at most (`DOWNLOAD_TOO_LARGE`, 413)."
    ),
    response_class=StreamingResponse,
    responses={
        200: {"content": {"application/zip": {}}, "description": "The zip"},
        **READ_ERRORS_403,
        409: {"model": ErrorResponse, "description": "No dataset has a stored file"},
        413: {"model": ErrorResponse, "description": "The files are too large for one zip"},
    },
)
async def bulk_download_datasets(
    project_id: UUID,
    body: BulkDatasetIds,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> StreamingResponse:
    await require_dataset_reader(db, principal, project_id)
    datasets = []
    for dataset_id in body.dataset_ids:
        datasets.append(await _get_dataset(db, project_id, dataset_id))
    latest = await _latest_versions(db, [dataset.id for dataset in datasets])
    files: list[tuple[Dataset, DatasetVersion]] = []
    left_out: list[str] = []
    for dataset in datasets:
        version = latest.get(dataset.id)
        if (
            version is None
            or version.layout == "package"
            or version.storage == "local"
            or not await store.exists(version.storage_key)
        ):
            left_out.append(dataset.name)
        else:
            files.append((dataset, version))
    if not files:
        raise APIError(409, "NOTHING_TO_DOWNLOAD", "None of these datasets has a stored file.")
    if sum(version.size_bytes for _, version in files) > BULK_DOWNLOAD_MAX_BYTES:
        raise APIError(
            413, "DOWNLOAD_TOO_LARGE", "These files are too large for one zip. Select fewer."
        )
    for dataset, version in files:
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="data.delivered",
            resource_type="dataset_version",
            resource_id=version.id,
            project_id=project_id,
            details={"what": "dataset_file", "dataset_id": str(dataset.id)},
        )
    # End the transaction now so a slow download does not hold a database connection.
    await db.commit()

    spool = tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024)  # noqa: SIM115
    try:
        archive = zipfile.ZipFile(spool, "w", compression=zipfile.ZIP_DEFLATED)
        taken: set[str] = set()
        for dataset, version in files:
            entry = archive.open(
                _archive_name(taken, dataset.name, version.original_filename),
                "w",
                force_zip64=True,
            )
            async for chunk in store.open(version.storage_key):
                await asyncio.to_thread(entry.write, chunk)
            entry.close()
        if left_out:
            note = "These datasets have no stored file and are not in this zip:\n"
            archive.writestr("_not_included.txt", note + "\n".join(f"- {n}" for n in left_out))
        archive.close()
    except BaseException:
        spool.close()
        raise
    return StreamingResponse(
        _read_chunks(spool),
        media_type="application/zip",
        headers={
            **attachment_headers(f"datasets-{len(files)}.zip"),
            **NO_STORE,
        },
        background=BackgroundTask(spool.close),
    )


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


@router.get(
    "/{dataset_id}/versions/usage",
    response_model=ApiResponse[list[DatasetVersionUsage]],
    summary="Which research runs used each version of a dataset",
    description=(
        "Read-only. For every version of the dataset (newest first, at most 100): how many runs "
        "used it and the five most recent. Same access as listing the versions."
    ),
    responses=READ_ERRORS_403,
)
async def dataset_version_usage(
    project_id: UUID,
    dataset_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[DatasetVersionUsage]]:
    await require_dataset_reader(db, principal, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    version_ids = list(
        (
            await db.scalars(
                select(DatasetVersion.id)
                .where(DatasetVersion.dataset_id == dataset.id)
                .order_by(DatasetVersion.version_number.desc())
                .limit(100)
            )
        ).all()
    )
    runs = (
        await db.scalars(
            select(ResearchRun)
            .where(
                ResearchRun.project_id == project_id,
                or_(
                    ResearchRun.dataset_version_id.in_(version_ids),
                    ResearchRun.validation_dataset_version_id.in_(version_ids),
                ),
            )
            .order_by(ResearchRun.created_at.desc(), ResearchRun.id.desc())
        )
    ).all()
    usage: dict[UUID, list[DatasetVersionRun]] = {version_id: [] for version_id in version_ids}
    counts = dict.fromkeys(version_ids, 0)
    for run in runs:
        problem = (run.research_case or {}).get("problem")
        label = problem.get("text") if isinstance(problem, dict) else None
        for version_id, role in (
            (run.dataset_version_id, "analysis"),
            (run.validation_dataset_version_id, "validation"),
        ):
            if version_id not in counts:
                continue
            counts[version_id] += 1
            if len(usage[version_id]) < 5:
                usage[version_id].append(
                    DatasetVersionRun(
                        id=str(run.id),
                        status=run.status,
                        label=label if isinstance(label, str) else None,
                        role=role,
                        created_at=run.created_at,
                    )
                )
    return ok(
        [
            DatasetVersionUsage(
                version_id=str(version_id), run_count=counts[version_id], runs=usage[version_id]
            )
            for version_id in version_ids
        ]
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
    "/{dataset_id}/versions/package",
    status_code=201,
    summary="Upload a package version",
)
async def add_package_version(
    project_id: UUID,
    dataset_id: UUID,
    request: Request,
    files: list[UploadFile] = File(),
    progress_id: UUID | None = Form(default=None),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    await _get_dataset(db, project_id, dataset_id)
    progress = None
    if progress_id is not None:
        progress = registry_of(request.app.state).get(progress_id, project_id, principal.user.id)
        progress.claim([file.filename or "" for file in files])
    try:
        version, resources, suggestion, combine_summary = await upload_package(
            db,
            store,
            project_id,
            dataset_id,
            principal,
            files,
            request.app.state.settings.dataset_package_max_upload_bytes,
            getattr(request.state, "request_id", None),
            progress=progress,
        )
    except BaseException as error:
        if progress is not None and progress.status != "unknown":
            progress.finish("cancelled" if isinstance(error, asyncio.CancelledError) else "failed")
        raise
    return ok(
        {
            **_version_item(version).model_dump(mode="json"),
            "layout": "package",
            "descriptor": version.descriptor,
            "package_sha256": version.package_sha256,
            "resources": [resource_item(resource) for resource in resources],
            "combine": combine_summary,
            "relations": suggestion,
        },
        "Dataset package uploaded",
    )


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
    if version.layout == "package":
        raise APIError(
            409, "USE_PACKAGE_EXPORT", "Export the package instead of downloading a single file."
        )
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


async def _package_view(db, store, version, resources=None):
    item = _version_item(version).model_dump(mode="json")
    if version.layout != "package":
        return {**item, "layout": "file"}
    if resources is None:
        resources = await package_resources(db, version.id)
    combine_summary = version.combine_summary
    if (
        combine_summary is None
        and (version.descriptor or {}).get("logos:combination_confirmed") is False
    ):
        combine_summary = {"status": "unconfigured"}
    if combine_summary is None:
        combine_summary = await combine_report(store, resources)
        version.combine_summary = combine_summary
        await db.commit()
    return {
        **item,
        "layout": "package",
        "descriptor": version.descriptor,
        "package_sha256": version.package_sha256,
        "resources": [resource_item(resource) for resource in resources],
        "combine": combine_summary,
    }


@router.get("/{dataset_id}/versions/{version_id}", summary="Read a dataset version")
async def get_dataset_version(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    await require_dataset_reader(db, principal, project_id)
    version = await _get_version(db, project_id, dataset_id, version_id)
    return ok(await _package_view(db, store, version))


@router.get(
    "/{dataset_id}/versions/{version_id}/relations/suggest", summary="Suggest package relations"
)
async def suggest_dataset_relations(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    await require_dataset_reader(db, principal, project_id)
    version = await _get_version(db, project_id, dataset_id, version_id)
    if version.layout != "package":
        raise APIError(409, "NOT_A_PACKAGE", "This version is not a package")
    resources = await package_resources(db, version.id)
    cached = cached_relations(version, resources)
    if cached is not None:
        return ok(cached)
    suggestion = await suggest_resources(store, resources)
    version.relation_suggestions = relations_cache_envelope(version.id, resources, suggestion)
    await db.commit()
    return ok(suggestion)


@router.get("/{dataset_id}/versions/{version_id}/export", summary="Export a Data Package")
async def export_dataset_package(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    format: Literal["datapackage"] = Query(default="datapackage"),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    await require_dataset_reader(db, principal, project_id)
    version = await _get_version(db, project_id, dataset_id, version_id)
    if version.layout != "package" or not version.descriptor or not version.descriptor_key:
        raise APIError(409, "NOT_A_PACKAGE", "This version is not a package")
    canonical = json.dumps(
        version.descriptor, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != version.package_sha256:
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Descriptor checksum does not match")
    try:
        stored = b"".join([chunk async for chunk in store.open(version.descriptor_key)])
    except FileNotFoundError as exc:
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Descriptor is missing") from exc
    if hashlib.sha256(stored).hexdigest() != version.package_sha256:
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Stored descriptor checksum does not match")
    resources = await package_resources(db, version.id)
    entries = version.descriptor.get("resources", [])
    if len(entries) != len(resources) or any(
        entry.get("name") != resource.name
        or entry.get("path") != resource.path
        or entry.get("sha256") != resource.sha256
        or entry.get("md5") != resource.md5
        for entry, resource in zip(entries, resources, strict=True)
    ):
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Descriptor resources do not match")
    archive = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    try:
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
            output.writestr("datapackage.json", canonical)
            for resource in resources:
                content = await resource_bytes(store, resource)
                if (
                    len(content) != resource.bytes
                    or hashlib.md5(content, usedforsecurity=False).hexdigest() != resource.md5
                ):
                    raise APIError(
                        409, "PACKAGE_INTEGRITY_ERROR", "Resource checksum does not match"
                    )
                output.writestr(resource.path, content)
        archive.seek(0)
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="data.delivered",
            resource_type="dataset_version",
            resource_id=version.id,
            project_id=project_id,
            details={"what": "dataset_package", "dataset_id": str(dataset_id)},
        )
        await db.commit()
        return StreamingResponse(
            _read_chunks(archive),
            media_type="application/zip",
            headers={**attachment_headers("datapackage.zip"), **NO_STORE},
            background=BackgroundTask(archive.close),
        )
    except BaseException:
        archive.close()
        raise


@router.patch("/{dataset_id}/versions/{version_id}/package", summary="Edit an unused package")
async def patch_dataset_package(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    body: dict,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    version = await _get_version(db, project_id, dataset_id, version_id)
    if version.layout != "package":
        raise APIError(409, "NOT_A_PACKAGE", "This version is not a package")
    used_run = await db.scalar(
        select(ResearchRun.id)
        .where(
            or_(
                ResearchRun.dataset_version_id == version_id,
                ResearchRun.validation_dataset_version_id == version_id,
            )
        )
        .limit(1)
    )
    records = await db.scalars(
        select(StudyRecord.payload).where(StudyRecord.study_id == project_id)
    )

    def contains_version(value):
        if isinstance(value, dict):
            return any(contains_version(item) for item in value.values())
        if isinstance(value, list):
            return any(contains_version(item) for item in value)
        return value == str(version_id)

    if used_run or any(contains_version(record) for record in records):
        raise APIError(409, "PACKAGE_IN_USE", "This package has already been used")
    resources = await package_resources(db, version.id)
    before_combine = [(r.name, r.role, r.key, r.position) for r in resources]
    changes = body.get("resources", [])
    if not isinstance(changes, list) or any(not isinstance(change, dict) for change in changes):
        raise APIError(422, "INVALID_DATASET", "Invalid resource changes")
    by_name = {resource.name: resource for resource in resources}
    seen = set()
    positions = {}
    for change in changes:
        name = change.get("name")
        if (
            not isinstance(name, str)
            or name not in by_name
            or name in seen
            or change.get("role") not in ("primary", "stack", "lookup", "aside")
            or (
                "position" in change
                and (
                    type(change["position"]) is not int
                    or not 0 <= change["position"] < len(resources)
                )
            )
            or (
                change.get("key") is not None
                and (not isinstance(change.get("key"), str) or len(change["key"]) > 255)
            )
        ):
            raise APIError(422, "INVALID_DATASET", "Invalid or repeated resource")
        seen.add(name)
        resource = by_name[name]
        if change["role"] != "aside" and resource.row_count is None:
            raise APIError(422, "PACKAGE_NO_TABLE", "A combined resource must be a table")
        resource.role = change["role"]
        resource.key = change.get("key") if resource.role == "lookup" else None
        if "position" in change:
            positions[name] = change["position"]
    if len(set(positions.values())) != len(positions):
        raise APIError(422, "INVALID_DATASET", "Resource positions must be unique")
    resources.sort(
        key=lambda resource: (
            positions.get(resource.name, resource.position),
            resource.name not in positions,
        )
    )
    for position, resource in enumerate(resources):
        resource.position = position
    primary_count = sum(resource.role == "primary" for resource in resources)
    unconfigured = (version.descriptor or {}).get("logos:combination_confirmed") is False
    if primary_count != 1 and not (unconfigured and not changes and primary_count == 0):
        code = "PACKAGE_TWO_PRIMARY" if primary_count > 1 else "PACKAGE_NO_TABLE"
        raise APIError(422, code, "A package needs exactly one primary resource")
    metadata = body.get("metadata", {})
    allowed = {
        "name",
        "title",
        "description",
        "version",
        "licenses",
        "contributors",
        "keywords",
        "sources",
        "homepage",
        "doi",
        "logos:relations",
    }
    if not isinstance(metadata, dict) or set(metadata) - allowed:
        raise APIError(422, "INVALID_DATASET", "Invalid package metadata")
    descriptor = dict(version.descriptor or {})
    descriptor.update(metadata)
    if changes:
        descriptor["logos:combination_confirmed"] = True
    entries = {entry["name"]: dict(entry) for entry in descriptor["resources"]}
    for resource in resources:
        entry = entries[resource.name]
        entry["logos:role"] = resource.role
        entry["logos:key"] = resource.key
    primary = next((resource for resource in resources if resource.role == "primary"), None)
    descriptor["resources"] = [entries[resource.name] for resource in resources]
    if primary is not None and changes:
        synchronize_relations(descriptor, resources)
    key, digest, size = await descriptor_write(
        store, f"projects/{project_id}/datasets/{dataset_id}/{version_id}", descriptor
    )
    version.descriptor, version.descriptor_key, version.package_sha256 = descriptor, key, digest
    version.storage_key, version.sha256, version.size_bytes = key, digest, size
    if primary is not None:
        version.row_count, version.column_names = primary.row_count, primary.column_names
    after_combine = [(r.name, r.role, r.key, r.position) for r in resources]
    if primary is not None and (after_combine != before_combine or version.combine_summary is None):
        version.combine_summary = await combine_report(store, resources)
    await settle_new_version(db, dataset_id, principal.user.id)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="dataset.package_updated",
        resource_type="dataset_version",
        resource_id=version.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"sha256": digest},
    )
    await db.commit()
    return ok(await _package_view(db, store, version, resources), "Dataset package updated")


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
        "allowed to read raw data. Same access as a download. `reveal=true` skips the masking "
        "for this preview: whoever may download the file may see its values here, and the "
        "audit event says the preview was unmasked."
    ),
    responses=READ_ERRORS_403,
)
async def preview_dataset_version(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    response: Response,
    limit: int = Query(default=100, ge=1, le=500),
    reveal: bool = Query(default=False, description="Show the original values, unmasked."),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[DatasetPreview]:
    await require_dataset_reader(db, principal, project_id)
    version = await _get_version(db, project_id, dataset_id, version_id)
    _require_raw(version)
    if version.layout == "package":
        resources = await package_resources(db, version.id)
        primary = next((item for item in resources if item.role == "primary"), None)
        if primary is None:
            raise APIError(409, "PACKAGE_RESOURCE_REQUIRED", "Select a table from the collection.")
        result = await preview_package_resource(
            project_id,
            dataset_id,
            version_id,
            primary.name,
            response,
            limit,
            reveal,
            principal,
            db,
            store,
        )
        result.data.resource = primary.name
        return result
    if version.storage == "local":
        raise dataset_is_local()
    data = await effective_section(db, project_id, "data")
    if not await store.exists(version.storage_key):
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    available = bool(data["pii"] and data["mask"])
    # A reveal changes nothing when the project does not mask: the preview is raw anyway.
    masking = available and not reveal
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="dataset_version",
        resource_id=version.id,
        project_id=project_id,
        details={
            "what": "dataset_preview",
            "dataset_id": str(dataset_id),
            "limit": limit,
            **({"unmasked": True} if available and reveal else {}),
        },
    )
    await db.commit()
    columns, rows = await read_rows(store, version.storage_key, limit)
    decided = await stored_overrides(db, dataset_id)
    masked = mask(columns, rows, decided) if masking else None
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
            masking_available=available,
            detection_status="ready" if masking else "off",
            classification_stored=bool(decided),
        )
    )


async def _column_profile(db, store, principal, project_id, dataset_id, version_id, resource_name):
    from management.datasets.column_profile import MAX_BYTES, summarize
    from management.datasets.holdings import Holding, holdings

    await require_dataset_reader(db, principal, project_id)
    version = await _get_version(db, project_id, dataset_id, version_id)
    _require_raw(version)
    settings = await effective_section(db, project_id, "data")
    masking = bool(settings["pii"] and settings["mask"])
    held = (await holdings(db, project_id)).get(str(version.id), Holding())
    if held.sealed or held.outcomes:
        raise APIError(
            409,
            "PROFILE_SEAL_RESTRICTED",
            "Column profiles are unavailable for data with a seal or declared outcome.",
        )
    if version.layout == "package":
        if not resource_name:
            raise APIError(409, "PACKAGE_RESOURCE_REQUIRED", "Select a table from the collection.")
        resource = next(
            (r for r in await package_resources(db, version.id) if r.name == resource_name), None
        )
        if resource is None or resource.row_count is None:
            raise APIError(404, "NOT_FOUND", "Table resource was not found")
        key, fmt, rows, digest = (
            resource.storage_key,
            resource.format,
            resource.row_count,
            resource.sha256,
        )
    else:
        if resource_name:
            raise APIError(
                422, "INVALID_DATASET", "A resource can only be selected from a package."
            )
        if version.storage != "platform" or not version.storage_key:
            raise APIError(
                422,
                "PLATFORM_STORAGE_REQUIRED",
                "Only a version stored on the platform can be profiled.",
            )
        key, fmt, rows, digest = (
            version.storage_key,
            version.original_filename.rsplit(".", 1)[-1].lower(),
            version.row_count,
            version.sha256,
        )
    if fmt not in ("csv", "tsv"):
        raise APIError(
            422, "PROFILE_FORMAT_UNSUPPORTED", "Column profiles support CSV and TSV files."
        )
    if not await store.exists(key):
        raise APIError(409, "DATASET_FILE_MISSING", "The dataset file is no longer in storage.")
    content = bytearray()
    async with aclosing(store.open(key)) as chunks:
        async for chunk in chunks:
            remaining = MAX_BYTES + 1 - len(content)
            content.extend(chunk[:remaining])
            if len(content) > MAX_BYTES:
                break
    truncated = len(content) > MAX_BYTES
    profile = await run_in_threadpool(
        summarize,
        bytes(content[:MAX_BYTES]),
        truncated=truncated,
        delimiter="\t" if fmt == "tsv" else ",",
        total_rows=rows,
        masking=masking,
        decided=await stored_overrides(db, dataset_id) if masking else None,
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="dataset_version",
        resource_id=version.id,
        project_id=project_id,
        details={
            "what": "column_profile",
            "dataset_id": str(dataset_id),
            "resource": resource_name,
        },
    )
    await db.commit()
    return {
        "dataset_version_id": str(version.id),
        "resource_name": resource_name,
        "sha256": digest,
        "integrity_verified": False,
        **profile,
    }


@router.get("/{dataset_id}/versions/{version_id}/profile", response_model=ApiResponse[dict])
async def profile_dataset_version(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    response: Response,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    result = await _column_profile(db, store, principal, project_id, dataset_id, version_id, None)
    response.headers.update(NO_STORE)
    return ok(result)


@router.get(
    "/{dataset_id}/versions/{version_id}/resources/{name}/profile", response_model=ApiResponse[dict]
)
async def profile_dataset_resource(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    name: str,
    response: Response,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    result = await _column_profile(db, store, principal, project_id, dataset_id, version_id, name)
    response.headers.update(NO_STORE)
    return ok(result)


@router.get("/{dataset_id}/versions/{version_id}/resources/{name}/preview")
async def preview_package_resource(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    name: str,
    response: Response,
    limit: int = Query(default=100, ge=1, le=500),
    reveal: bool = Query(default=False),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
):
    await require_dataset_reader(db, principal, project_id)
    version = await _get_version(db, project_id, dataset_id, version_id)
    resources = await package_resources(db, version.id)
    resource = next((item for item in resources if item.name == name), None)
    if version.layout != "package" or resource is None or resource.row_count is None:
        raise APIError(404, "NOT_FOUND", "Table resource was not found")
    if not await store.exists(resource.storage_key):
        raise APIError(409, "DATASET_FILE_MISSING", "The package resource is no longer in storage.")
    data = await effective_section(db, project_id, "data")
    available = bool(data["pii"] and data["mask"])
    masking = available and not reveal
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="dataset_version",
        resource_id=version.id,
        project_id=project_id,
        details={
            "what": "dataset_preview",
            "dataset_id": str(dataset_id),
            "resource": name,
            "limit": limit,
            **({"unmasked": True} if available and reveal else {}),
        },
    )
    await db.commit()
    if resource.format == "xlsx":
        from fastapi.concurrency import run_in_threadpool

        columns, rows = await run_in_threadpool(
            workbook_rows, await resource_bytes(store, resource), limit
        )
    else:
        columns, rows = await read_rows(store, resource.storage_key, limit)
    decided = await stored_overrides(db, dataset_id)
    masked = mask(columns, rows, decided) if masking else None
    response.headers.update(NO_STORE)
    return ok(
        DatasetPreview(
            dataset_id=str(dataset_id),
            version_id=str(version_id),
            columns=columns,
            rows=masked.rows if masked else rows,
            truncated=len(rows) < resource.row_count,
            masking_applied=masking,
            masked_cells=masked.masked_cells if masked else 0,
            masking_available=available,
            detection_status="ready" if masking else "off",
            classification_stored=bool(decided),
        )
    )
