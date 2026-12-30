import dataclasses
from datetime import UTC, datetime
from typing import IO, Any
from uuid import UUID, uuid4

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.connections.connectors import ConnectorFactory
from management.connections.connectors.base import (
    ConnectorError,
    QuerySource,
    Source,
    TimeSeriesSource,
)
from management.connections.connectors.csv_export import (
    CellTooLarge,
    EmptyResult,
    ResultTooLarge,
    export_csv,
)
from management.connections.connectors.gate import ConnectionGate
from management.connections.connectors.google_drive import NOT_XLSX, XlsxBook, open_workbook
from management.connections.service import (
    SavedConnection,
    reading,
    require_supported_source,
    source_audit_details,
)
from management.core.errors import APIError
from management.core.sessions import Principal
from management.datasets.csv_inspection import (
    DuplicateColumns,
    InvalidCsv,
    check_header,
    inspect_csv,
    named_header,
)
from management.datasets.dataset_ingest import (
    StoredCsv,
    content_hash_of,
    ensure_file_type_allowed,
    storage_key,
    store_csv,
    store_file,
)
from management.datasets.models import SEALED_POSITIONS, Dataset, DatasetVersion
from management.datasets.preview import PERSONAL_SCAN_ROWS, personal_values, read_rows
from management.datasets.schemas import (
    ApprovalPerson,
    DatasetApproval,
    DatasetItem,
    DatasetVersionItem,
    ImportVersion,
)
from management.datasets.table_inspection import (
    DATA_TYPES,
    ZipMemberTooLarge,
    extension_of,
    inspect_by_extension,
    inspect_zip,
)
from management.identity.models import User
from management.infra.file_store import (
    FileStore,
    safe_filename,
)
from management.projects.service import ProjectAccess, project_access

# Uploaded file extensions the Platform reads, by the name `data.types` gives them.
FILE_TYPES = DATA_TYPES
ACCEPTED_EXTENSIONS = [*DATA_TYPES, ".zip"]


async def require_dataset_reader(
    db: AsyncSession, principal: Principal, project_id: UUID
) -> ProjectAccess:
    """Any member, except a Reviewer of before the role was retired (403)."""
    rights = await project_access(db, principal, project_id)
    if not rights.can_read_raw_data:
        raise APIError(
            403,
            "DATASET_ACCESS_DENIED",
            "Reviewers can't see this project's data. Ask a Project Manager for access.",
        )
    return rights


def _data_bytes(version: DatasetVersion) -> int:
    """A file's size, or a package's resource files summed."""
    if version.layout != "package":
        return version.size_bytes
    resources = (version.descriptor or {}).get("resources", [])
    sizes = [entry.get("bytes") for entry in resources if isinstance(entry, dict)]
    return sum(size for size in sizes if isinstance(size, int)) or version.size_bytes


def _table_columns(version: DatasetVersion) -> int:
    """The columns of the table studies read: a package's combined table when it combines."""
    combined = (version.combine_summary or {}).get("columns")
    if version.layout == "package" and isinstance(combined, list) and combined:
        return len(combined)
    return len(version.column_names or [])


def _source_shown(details: dict[str, Any]) -> dict[str, Any]:
    """Without the texts an Intake names for the checks, which are cells of the data, and without
    which rows are kept aside, which only code reads."""
    shown = {k: v for k, v in details.items() if k != "unreadable_texts"}
    if part := shown.get("seal_part"):
        shown["seal_part"] = {k: v for k, v in part.items() if k != SEALED_POSITIONS}
    return shown


def _version_item(version: DatasetVersion) -> DatasetVersionItem:
    return DatasetVersionItem(
        id=str(version.id),
        dataset_id=str(version.dataset_id),
        version_number=version.version_number,
        layout=version.layout or "file",
        resource_count=len((version.descriptor or {}).get("resources", []))
        if version.layout == "package"
        else 1,
        original_filename=version.original_filename,
        size_bytes=version.size_bytes,
        sha256=version.sha256,
        row_count=version.row_count,
        column_names=version.column_names,
        data_bytes=_data_bytes(version),
        table_columns=_table_columns(version),
        source_type=version.source_type,
        source=version.source_details and _source_shown(version.source_details),
        sheet=version.sheet or "",
        exceptions=version.exceptions or {},
        created_by_user_id=str(version.created_by_user_id),
        created_at=version.created_at,
        kind=version.kind,
        parent_version_id=str(version.parent_version_id) if version.parent_version_id else None,
        status=version.status,
        status_reason=version.status_reason,
        recipe_sha256=version.recipe_sha256,
        output_sha256=version.output_sha256,
        checks_version=version.checks_version,
        quality_label=version.quality_label,
        name_suggestion=version.name_suggestion,
    )


def version_item(version: DatasetVersion) -> DatasetVersionItem:
    """A version as the API returns it."""
    return _version_item(version)


async def decider_names(db: AsyncSession, datasets: list[Dataset]) -> dict[UUID, str]:
    """Display names of the people who decided these datasets' approval."""
    ids = {d.approval_decided_by_user_id for d in datasets if d.approval_decided_by_user_id}
    if not ids:
        return {}
    rows = await db.execute(select(User.id, User.display_name, User.email).where(User.id.in_(ids)))
    return {uid: name or email for uid, name, email in rows.all()}


def _approval(dataset: Dataset, names: dict[UUID, str]) -> DatasetApproval:
    decider = dataset.approval_decided_by_user_id
    return DatasetApproval(
        status=dataset.approval_status,
        decided_by=(
            ApprovalPerson(user_id=str(decider), display_name=names.get(decider, "Former member"))
            if decider
            else None
        ),
        decided_at=dataset.approval_decided_at,
        note=dataset.approval_note,
    )


def dataset_display_name(dataset: Dataset, raw: DatasetVersion | None) -> str:
    suggestion = raw.name_suggestion if raw else None
    suggested = (
        suggestion.get("name")
        if suggestion
        and suggestion.get("status") == "suggested"
        and suggestion.get("sha256") == raw.sha256
        else None
    )
    return dataset.name if dataset.name_edited else (suggested or dataset.name)


def _dataset_item(
    dataset: Dataset, latest: DatasetVersion | None, names: dict[UUID, str]
) -> DatasetItem:
    return DatasetItem(
        id=str(dataset.id),
        project_id=str(dataset.project_id),
        name=dataset.name,
        display_name=dataset_display_name(dataset, latest),
        name_edited=bool(dataset.name_edited),
        description=dataset.description,
        created_by_user_id=str(dataset.created_by_user_id),
        created_at=dataset.created_at,
        updated_at=dataset.updated_at,
        approval=_approval(dataset, names),
        latest_version=_version_item(latest) if latest else None,
    )


async def _get_dataset(db: AsyncSession, project_id: UUID, dataset_id: UUID) -> Dataset:
    dataset = await db.scalar(
        select(Dataset).where(Dataset.id == dataset_id, Dataset.project_id == project_id)
    )
    if dataset is None:
        raise APIError(404, "NOT_FOUND", "Dataset was not found")
    return dataset


async def _latest_versions(db: AsyncSession, dataset_ids: list[UUID]) -> dict[UUID, DatasetVersion]:
    if not dataset_ids:
        return {}
    newest = (
        select(DatasetVersion.dataset_id, func.max(DatasetVersion.version_number).label("number"))
        .where(DatasetVersion.dataset_id.in_(dataset_ids), DatasetVersion.kind == "original")
        .group_by(DatasetVersion.dataset_id)
        .subquery()
    )
    rows = await db.scalars(
        select(DatasetVersion).join(
            newest,
            (DatasetVersion.dataset_id == newest.c.dataset_id)
            & (DatasetVersion.version_number == newest.c.number)
            & (DatasetVersion.kind == "original"),
        )
    )
    return {version.dataset_id: version for version in rows}


async def _workbook_csv(file: IO[bytes], max_bytes: int) -> IO[bytes]:
    """The first sheet of an uploaded Excel workbook, as a temporary CSV file.

    Its first row names the columns, the way a tab read through a connection is a table.
    """
    try:
        workbook = await run_in_threadpool(open_workbook, file, max_bytes)
        try:
            book = XlsxBook(workbook, run_in_threadpool)
            sheets = await book.tables()
            if not sheets:
                raise ConnectorError("source_malformed", NOT_XLSX)
            stream = await book.read(sheets[0], max_rows=None)
            named_header([column.name for column in stream.columns])
            return await export_csv(stream, max_bytes=max_bytes)
        finally:
            await run_in_threadpool(workbook.close)
    except ResultTooLarge:
        raise APIError(
            413, "DATASET_TOO_LARGE", f"The first sheet takes more than {max_bytes} bytes as CSV"
        ) from None
    except CellTooLarge as exc:
        raise APIError(422, "INVALID_DATASET", str(exc)) from None
    except EmptyResult:
        raise APIError(
            422, "INVALID_DATASET", "The first sheet needs a header row and at least one data row"
        ) from None
    except InvalidCsv as exc:
        raise APIError(422, "INVALID_DATASET", str(exc)) from exc
    except ConnectorError as exc:
        if exc.reason == "source_too_large":
            raise APIError(413, "DATASET_TOO_LARGE", exc.message) from None
        raise APIError(422, "INVALID_DATASET", exc.message) from None


def require_accepted_extension(filename: str) -> str:
    """The lowercase extension of `filename`; 415 unless the Platform reads that kind of file."""
    extension = extension_of(filename)
    if extension != ".zip" and extension not in FILE_TYPES:
        raise APIError(
            415,
            "UNSUPPORTED_FILE_TYPE",
            "Only " + ", ".join(ACCEPTED_EXTENSIONS) + " files are accepted",
        )
    return extension


async def receive_csv(
    upload_name: str | None,
    file: IO[bytes],
    store: FileStore,
    version_id: UUID,
    project_id: UUID,
    dataset_id: UUID,
    max_bytes: int,
    data: dict[str, Any],
) -> StoredCsv:
    """``_receive``, then the columns whose first rows hold a value that reads as personal (an
    email, a phone number), found before any agent reads the data."""
    stored = await _receive(
        upload_name, file, store, version_id, project_id, dataset_id, max_bytes, data
    )
    try:
        columns, rows = await read_rows(store, stored.storage_key, PERSONAL_SCAN_ROWS)
    except APIError:
        return stored  # a file the preview cannot read is not scanned
    found = personal_values(columns, rows)
    return dataclasses.replace(stored, personal_values=found) if found else stored


async def _receive(
    upload_name: str | None,
    file: IO[bytes],
    store: FileStore,
    version_id: UUID,
    project_id: UUID,
    dataset_id: UUID,
    max_bytes: int,
    data: dict[str, Any],
) -> StoredCsv:
    """Validate the uploaded file and store it.

    Every file is stored as uploaded, an Excel workbook whole: the original is never
    replaced by a copy of one of its parts. The extension picks the parser and the parser must
    read the file, so a renamed file fails as INVALID_DATASET. Nothing is stored when the file
    is rejected.
    """
    filename = safe_filename(upload_name, "dataset.csv")
    extension = require_accepted_extension(filename)
    if extension == ".xlsx":
        ensure_file_type_allowed(data, FILE_TYPES[extension])
        # read through once to refuse a workbook its first sheet cannot be read from
        with await _workbook_csv(file, max_bytes) as handle:
            summary = await run_in_threadpool(inspect_csv, handle)
        key = storage_key(project_id, dataset_id, version_id, extension)
        stored = await store_file(file, store, key)
        digest = await content_hash_of(file, filename)
        return StoredCsv(
            version_id, key, filename, summary, stored, file_type="Excel", content_sha256=digest
        )
    key = storage_key(project_id, dataset_id, version_id, extension)
    which = None
    try:
        if extension == ".zip":
            summary, inner, which = await run_in_threadpool(inspect_zip, file, max_bytes)
            file_type = FILE_TYPES[inner]
        else:
            summary = await run_in_threadpool(inspect_by_extension, file, extension)
            file_type = FILE_TYPES[extension]
    except ZipMemberTooLarge as exc:
        raise APIError(413, "DATASET_TOO_LARGE", str(exc)) from exc
    except InvalidCsv as exc:
        raise APIError(422, "INVALID_DATASET", str(exc)) from exc
    # Checked before storing so a refused file is never stored; again under the lock.
    ensure_file_type_allowed(data, file_type)
    stored = await store_file(file, store, key)
    digest = await content_hash_of(file, filename)
    return StoredCsv(
        version_id,
        key,
        filename,
        summary,
        stored,
        file_type=file_type,
        source_details=which,
        content_sha256=digest,
    )


def _import_filename(source: Source) -> str:
    if isinstance(source, QuerySource):
        return "query.csv"
    # A table or a metric, by its name. Room is left for the extension: the name can be
    # longer than a file name may be.
    return safe_filename(source.name, "table")[:196] + ".csv"


async def _fetch_csv(
    request: Request,
    db: AsyncSession,
    gate: ConnectionGate,
    factory: ConnectorFactory,
    project_id: UUID,
    principal: Principal,
    connection_id: UUID,
    saved: SavedConnection,
    source: Source,
) -> IO[bytes]:
    """Read a source through a saved connection into a temporary CSV file.

    Holds a slot and no database session while the rows arrive. Whatever the reason it stops
    early, nothing has been stored yet.
    """
    settings = request.app.state.settings
    require_supported_source(saved.kind, source)
    # A form has no SELECT statement to narrow it with.
    series = isinstance(source, TimeSeriesSource)
    # Committed before the query runs, so one that fails or never returns is on record too.
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="connection.import_started",
        resource_type="data_connection",
        resource_id=connection_id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details=source_audit_details(source),
    )
    handle: IO[bytes] | None = None
    try:
        async with (
            reading(
                request,
                db,
                gate,
                factory,
                project_id,
                principal.user.id,
                saved,
                deadline=settings.connection_import_timeout_seconds,
            ) as connector,
            connector.open_rows(source, max_rows=None) as stream,
        ):
            # Before the first row is read: a bad header is not worth fetching a table for.
            check_header([column.name for column in stream.columns])
            handle = await export_csv(stream, max_bytes=settings.dataset_max_upload_bytes)
    except DuplicateColumns:
        raise APIError(
            422,
            "INVALID_DATASET",
            "Two columns of the result share a name. Give each one its own name with AS "
            "in a SELECT statement.",
        ) from None
    except InvalidCsv as exc:
        raise APIError(422, "INVALID_DATASET", str(exc)) from exc
    except EmptyResult:
        raise APIError(
            422, "INVALID_DATASET", "The source has no rows, and a dataset needs at least one"
        ) from None
    except ResultTooLarge:
        raise APIError(
            413,
            "DATASET_TOO_LARGE",
            f"The rows take more than {settings.dataset_max_upload_bytes} bytes as CSV. "
            + (
                "Choose a larger bucket, a shorter span or fewer tags."
                if series
                else "Import fewer rows or columns with a SELECT statement."
            ),
        ) from None
    except CellTooLarge as exc:
        raise APIError(
            422,
            "SOURCE_INVALID",
            f"A value in column {exc.column!r} is longer than {exc.limit} characters. "
            + (
                "Leave the column out."
                if series
                else "Leave the column out or shorten it in a SELECT statement."
            ),
            reason="cell_too_large",
        ) from None
    except BaseException:
        # The rows were all read, and closing the connection then failed or ran out of time.
        if handle is not None:
            handle.close()
        raise
    return handle


def _import_source(
    connection_id: UUID, saved: SavedConnection, source: Source, fetched_at: datetime
) -> tuple[dict[str, Any], dict[str, Any]]:
    """What a version keeps about the connection it was read from, and what its audit says."""
    details = {
        "connection_id": str(connection_id),
        "connection_name": saved.name,
        "connection_kind": saved.kind,
        # As JSON: the times of a time series are stored as text.
        "source": source.model_dump(mode="json", by_alias=True),
        "fetched_at": fetched_at.isoformat().replace("+00:00", "Z"),
    }
    audit = {"connection_id": str(connection_id)}
    if isinstance(source, QuerySource):
        audit["sql_sha256"] = source_audit_details(source)["sql_sha256"]
    return details, audit


async def _import_csv(
    request: Request,
    db: AsyncSession,
    store: FileStore,
    gate: ConnectionGate,
    factory: ConnectorFactory,
    project_id: UUID,
    dataset_id: UUID,
    principal: Principal,
    body: ImportVersion,
    saved: SavedConnection,
) -> StoredCsv:
    """Read the source and store the result as a file no record refers to yet."""
    version_id = uuid4()
    key = storage_key(project_id, dataset_id, version_id)
    fetched_at = datetime.now(UTC)
    filename = _import_filename(body.source)
    handle = await _fetch_csv(
        request, db, gate, factory, project_id, principal, body.connection_id, saved, body.source
    )
    with handle:
        summary, stored = await store_csv(handle, store, key)
        digest = await content_hash_of(handle, filename)
    details, audit = _import_source(body.connection_id, saved, body.source, fetched_at)
    return StoredCsv(
        version_id,
        key,
        filename,
        summary,
        stored,
        source_type="connection",
        source_details=details,
        audit_details=audit,
        content_sha256=digest,
    )
