"""Turn a CSV file into a dataset version, whether it was uploaded or read from a connection."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import IO, Any, Literal
from uuid import UUID, uuid4

from fastapi.concurrency import run_in_threadpool
from logos_connectors.registry import KINDS
from logos_contract import LocalDatasetRegistration
from logos_contract.data_content import content_sha256_of_stream
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    get_project,
    lock_project_scope,
    require_project_access,
)
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.sessions import Principal
from management.datasets.csv_inspection import CsvSummary, InvalidCsv, inspect_csv
from management.datasets.models import Dataset, DatasetVersion
from management.infra.file_store import FileStore, StoredFile, iter_file, safe_filename
from management.integrations.dataset_supersession import warn_active_runs
from management.projects.project_status import refresh_project_status
from management.projects.settings_service import effective_section

logger = logging.getLogger("management.datasets")


@dataclass(frozen=True, slots=True)
class StoredCsv:
    """A file already in the store, waiting for the version record that will own it."""

    version_id: UUID
    # None for a local version: its file stays on the runner's machine.
    storage_key: str | None
    filename: str
    summary: CsvSummary
    stored: StoredFile
    source_type: str = "upload"
    # The kind of file uploaded, as `data.types` names it; None for rows read from a connection.
    file_type: str | None = None
    source_details: dict[str, Any] | None = None
    # What the audit event says about the source, beyond its type.
    audit_details: dict[str, Any] = field(default_factory=dict)
    # Set for a local version: the runner that holds the file and how much of its summary
    # may leave it.
    runner_id: UUID | None = None
    disclosure: str = "standard"
    # The normalised content hash of a delimited text file (`logos_contract.data_content`); None
    # for any other format and for a local file, whose bytes the Platform does not read.
    content_sha256: str | None = None


def storage_key(
    project_id: UUID, dataset_id: UUID, version_id: UUID, extension: str = ".csv"
) -> str:
    return f"projects/{project_id}/datasets/{dataset_id}/{version_id}/original{extension}"


def dataset_download_path(engine_key: str, version_id: UUID) -> str:
    """Where an engine downloads the stored file of a dataset version, without the API prefix."""
    return f"/internal/engines/{engine_key}/datasets/{version_id}"


MEDIA_TYPES = {
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".sav": "application/x-spss-sav",
    ".zsav": "application/x-spss-sav",
    ".dta": "application/x-stata-dta",
    ".zip": "application/zip",
}


def dataset_is_local() -> APIError:
    return APIError(
        409,
        "DATASET_IS_LOCAL",
        "This dataset's file stays on the researcher's own machine, so the Platform has no "
        "copy. Open the file there, or upload a copy as a new dataset version.",
    )


def media_type_for(filename: str) -> str:
    return MEDIA_TYPES.get(PurePosixPath(filename).suffix.lower(), "application/octet-stream")


async def name_taken(
    db: AsyncSession, project_id: UUID, name: str, *, except_id: UUID | None = None
) -> bool:
    query = select(Dataset.id).where(
        Dataset.project_id == project_id, func.lower(Dataset.name) == name.lower()
    )
    if except_id is not None:
        query = query.where(Dataset.id != except_id)
    return await db.scalar(query) is not None


def name_exists() -> APIError:
    return APIError(409, "DATASET_NAME_EXISTS", "The project already has a dataset by that name")


# What an upload under an existing name did, by the project's `data.same_name` setting.
UploadOutcome = Literal["created_dataset", "created_version", "created_copy"]
MAX_NAME_LENGTH = 160


def ensure_file_type_allowed(data: dict[str, Any], file_type: str | None) -> None:
    """The project's `data.types` decides which uploaded files it takes."""
    if file_type is not None and file_type not in data["types"]:
        raise APIError(
            422,
            "DATASET_FILE_TYPE_NOT_ALLOWED",
            f"This project doesn't accept {file_type} files. Upload "
            + " or ".join(data["types"])
            + ", or ask a Project Manager to change the data settings.",
        )


async def dataset_by_name(db: AsyncSession, project_id: UUID, name: str) -> Dataset | None:
    return await db.scalar(
        select(Dataset).where(
            Dataset.project_id == project_id, func.lower(Dataset.name) == name.lower()
        )
    )


async def _copy_name(db: AsyncSession, project_id: UUID, name: str) -> str:
    """`name (2)`, `name (3)`, ...: the first one free, the name cut to fit the length limit."""
    taken = set(
        (
            await db.scalars(
                select(func.lower(Dataset.name)).where(Dataset.project_id == project_id)
            )
        ).all()
    )
    number = 2
    while True:
        suffix = f" ({number})"
        candidate = name[: MAX_NAME_LENGTH - len(suffix)].rstrip() + suffix
        if candidate.lower() not in taken:
            return candidate
        number += 1


async def upload_target(db: AsyncSession, project_id: UUID, name: str) -> tuple[dict, UUID]:
    """The project's data settings, and the dataset id the new file is stored under.

    That is the dataset of the same name when `same_name` is `version`; the final answer is
    given under the project lock, where this is checked again.
    """
    data = await effective_section(db, project_id, "data")
    existing = await dataset_by_name(db, project_id, name)
    if existing is not None and data["same_name"] == "version":
        return data, existing.id
    return data, uuid4()


async def _locked_writable_project(
    db: AsyncSession, principal: Principal, project_id: UUID, csv: StoredCsv
):
    """Lock the project, check access again and the file type under the settings as they are now."""
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    data = await effective_section(db, project_id, "data")
    ensure_file_type_allowed(data, csv.file_type)
    return project, data


async def store_csv(handle: IO[bytes], store: FileStore, key: str) -> tuple[CsvSummary, StoredFile]:
    """Check the CSV and store it under a key nothing uses yet. Nothing is stored when it raises."""
    try:
        summary = await run_in_threadpool(inspect_csv, handle)
    except InvalidCsv as exc:
        raise APIError(422, "INVALID_DATASET", str(exc)) from exc
    return summary, await store_file(handle, store, key)


async def content_hash_of(handle: IO[bytes], filename: str) -> str | None:
    """The content hash of a file that was already checked; None when its format has none."""
    handle.seek(0)
    return await run_in_threadpool(content_sha256_of_stream, handle, filename)


async def store_file(handle: IO[bytes], store: FileStore, key: str) -> StoredFile:
    """Store a file that was already checked, byte for byte. Nothing is stored when it raises."""
    handle.seek(0)
    try:
        stored = await store.put(key, iter_file(handle))
    except BaseException:
        # Also when cancelled, which can arrive after the file is in place.
        await asyncio.shield(_discard(store, key))
        raise
    return stored


async def _discard(store: FileStore, key: str) -> None:
    """Remove a file no record refers to. A failure here must not hide the error being raised."""
    try:
        await store.delete(key)
    except Exception:
        logger.exception("could not remove the unused file %s", key)


async def _commit(db: AsyncSession, store: FileStore, csv: StoredCsv) -> None:
    """Commit the version's record; when that fails, remove the file unless the record exists.

    A commit can raise after the database applied it: the connection drops before the answer,
    or the request is cancelled while waiting for it. Removing the file then would leave a
    version that can never be read, which is worse than a file nobody refers to.
    """
    try:
        await db.commit()
    except BaseException:
        await asyncio.shield(_discard_unless_recorded(db, store, csv))
        raise


async def _discard_unless_recorded(db: AsyncSession, store: FileStore, csv: StoredCsv) -> None:
    try:
        await db.rollback()
        recorded = await db.scalar(
            select(DatasetVersion.id).where(DatasetVersion.id == csv.version_id)
        )
    except Exception:
        logger.exception(
            "could not tell whether version %s was recorded; its file %s is kept",
            csv.version_id,
            csv.storage_key,
        )
        return
    if recorded is None:
        await _discard(store, csv.storage_key)


def _version(dataset_id: UUID, number: int, csv: StoredCsv, user_id: UUID) -> DatasetVersion:
    return DatasetVersion(
        id=csv.version_id,
        dataset_id=dataset_id,
        version_number=number,
        storage="local" if csv.runner_id is not None else "platform",
        runner_id=csv.runner_id,
        disclosure=csv.disclosure,
        storage_key=csv.storage_key,
        original_filename=csv.filename,
        size_bytes=csv.stored.size_bytes,
        sha256=csv.stored.sha256,
        content_sha256=csv.content_sha256,
        row_count=csv.summary.row_count,
        column_names=csv.summary.column_names,
        source_type=csv.source_type,
        source_details=csv.source_details,
        created_by_user_id=user_id,
    )


def _audit_source(csv: StoredCsv) -> dict[str, Any]:
    return {
        "sha256": csv.stored.sha256,
        "size_bytes": csv.stored.size_bytes,
        "source_type": csv.source_type,
        **csv.audit_details,
    }


async def create_dataset_with_version(
    db: AsyncSession,
    store: FileStore,
    *,
    project_id: UUID,
    principal: Principal,
    dataset_id: UUID,
    name: str,
    description: str | None,
    csv: StoredCsv,
    request_id: str | None,
    attach: Callable[[Dataset, DatasetVersion], Awaitable[None]] | None = None,
) -> tuple[Dataset, DatasetVersion, UploadOutcome]:
    """Record the stored file under `name`, and commit.

    `attach` runs under the project lock just before the commit, so what it changes commits
    with the version or not at all.

    When the project already has a dataset by that name, `data.same_name` decides:
    `version` adds the file as that dataset's next version, `copy` makes a new dataset
    named `name (2)`, `name (3)`, ... The file was stored without any lock held, so access,
    the file type and the name are checked here, under the project lock.
    When this raises, for any reason, the file is removed unless its record was committed.
    """
    try:
        project, data = await _locked_writable_project(db, principal, project_id, csv)
        existing = await dataset_by_name(db, project_id, name)
        outcome: UploadOutcome = "created_dataset"
        if existing is not None and data["same_name"] == "version":
            version = await _add_version(
                db,
                project_id=project_id,
                user_id=principal.user.id,
                dataset_id=existing.id,
                csv=csv,
                request_id=request_id,
            )
            dataset, outcome = existing, "created_version"
        else:
            if existing is not None:
                name, outcome = await _copy_name(db, project_id, name), "created_copy"
            if await db.get(Dataset, dataset_id) is not None:
                # The file was stored for a same-name version and the setting changed since.
                dataset_id = uuid4()
            dataset, version = await _add_dataset(
                db,
                project_id=project_id,
                user_id=principal.user.id,
                dataset_id=dataset_id,
                name=name,
                description=description,
                csv=csv,
                request_id=request_id,
            )
        await refresh_project_status(db, project)
        if attach is not None:
            await attach(dataset, version)
    except BaseException:
        # Not only Exception: a cancelled request must not leave the file behind either.
        await asyncio.shield(_discard(store, csv.storage_key))
        raise
    await _commit(db, store, csv)
    return dataset, version, outcome


async def _add_dataset(
    db: AsyncSession,
    *,
    project_id: UUID,
    user_id: UUID,
    dataset_id: UUID,
    name: str,
    description: str | None,
    csv: StoredCsv,
    request_id: str | None,
) -> tuple[Dataset, DatasetVersion]:
    dataset = Dataset(
        id=dataset_id,
        project_id=project_id,
        name=name,
        description=description,
        created_by_user_id=user_id,
    )
    db.add(dataset)
    await db.flush()
    version = _version(dataset_id, 1, csv, user_id)
    db.add(version)
    record_audit(
        db,
        actor_user_id=user_id,
        action="dataset.created",
        resource_type="dataset",
        resource_id=dataset_id,
        project_id=project_id,
        request_id=request_id,
        details={"name": name, **_audit_source(csv)},
    )
    return dataset, version


async def append_version(
    db: AsyncSession,
    store: FileStore,
    *,
    project_id: UUID,
    principal: Principal,
    dataset_id: UUID,
    csv: StoredCsv,
    request_id: str | None,
) -> DatasetVersion:
    """Record the stored file as the dataset's next version, and commit.

    The number is given out under the project lock, so versions added together never share one.
    When this raises, for any reason, the file is removed unless its record was committed.
    """
    try:
        project, _ = await _locked_writable_project(db, principal, project_id, csv)
        version = await _add_version(
            db,
            project_id=project_id,
            user_id=principal.user.id,
            dataset_id=dataset_id,
            csv=csv,
            request_id=request_id,
        )
        await refresh_project_status(db, project)
    except BaseException:
        # Not only Exception: a cancelled request must not leave the file behind either.
        await asyncio.shield(_discard(store, csv.storage_key))
        raise
    await _commit(db, store, csv)
    return version


async def _add_version(
    db: AsyncSession,
    *,
    project_id: UUID,
    user_id: UUID,
    dataset_id: UUID,
    csv: StoredCsv,
    request_id: str | None,
) -> DatasetVersion:
    """The next version number is given out under the project lock the caller holds."""
    newest = await db.scalar(
        select(func.max(DatasetVersion.version_number)).where(
            DatasetVersion.dataset_id == dataset_id
        )
    )
    version = _version(dataset_id, int(newest or 0) + 1, csv, user_id)
    db.add(version)
    record_audit(
        db,
        actor_user_id=user_id,
        action="dataset.version_added",
        resource_type="dataset_version",
        resource_id=csv.version_id,
        project_id=project_id,
        request_id=request_id,
        details={
            "dataset_id": str(dataset_id),
            "version_number": version.version_number,
            **_audit_source(csv),
        },
    )
    # Flush observers before commit so their stream invalidations reach commit subscribers.
    await db.flush()
    await warn_active_runs(db, version)
    return version


async def register_local_version(
    db: AsyncSession,
    *,
    project_id: UUID,
    user_id: UUID,
    runner_id: UUID,
    registration: LocalDatasetRegistration,
    request_id: str | None,
) -> tuple[Dataset, DatasetVersion]:
    """Record a file that stays on a runner's machine as a new dataset or a new version, and commit.

    Only what the runner reported is stored: the name, size, digest, row count, column names and,
    when sent, the column dictionary and snapshot manifest (kept in ``source_details``). A dataset
    of another project is as unknown as one that does not exist.
    """
    dictionary = registration.dictionary
    manifest = registration.manifest
    if manifest is not None:
        expected_hash = f"sha256:{registration.sha256}"
        if any(resource.hash != expected_hash for resource in manifest.resources):
            raise APIError(
                422,
                "MANIFEST_HASH_MISMATCH",
                "Every manifest resource must match the registered snapshot digest.",
            )
        kind = KINDS.get(manifest.source_kind)
        if not (
            (kind is not None and kind.runs_on in ("node", "both"))
            or manifest.source_kind in {"public_https", "osf"}
        ):
            raise APIError(
                422,
                "MANIFEST_SOURCE_UNSUPPORTED",
                "The manifest source kind cannot be used by a Local Node.",
            )
    if dictionary is not None and len(dictionary.columns) != len(registration.column_names):
        raise APIError(
            422,
            "VALIDATION_ERROR",
            "The column dictionary needs one entry per column, in the same order.",
        )
    await lock_project_scope(db, project_id)
    project = await get_project(db, project_id, lock=True)
    ensure_writable_project(project)
    csv = StoredCsv(
        version_id=uuid4(),
        storage_key=None,
        filename=safe_filename(registration.original_filename, "dataset.csv"),
        summary=CsvSummary(registration.row_count, registration.column_names),
        stored=StoredFile(registration.size_bytes, registration.sha256),
        runner_id=runner_id,
        disclosure=registration.disclosure,
    )
    if registration.dataset_id is not None:
        try:
            dataset_id = UUID(registration.dataset_id)
        except ValueError:
            raise APIError(404, "NOT_FOUND", "Dataset was not found") from None
        dataset = await db.scalar(
            select(Dataset).where(Dataset.id == dataset_id, Dataset.project_id == project_id)
        )
        if dataset is None:
            raise APIError(404, "NOT_FOUND", "Dataset was not found")
        version = await _add_version(
            db,
            project_id=project_id,
            user_id=user_id,
            dataset_id=dataset_id,
            csv=csv,
            request_id=request_id,
        )
    else:
        name = registration.name.strip()
        if not 2 <= len(name) <= MAX_NAME_LENGTH:
            raise APIError(
                422,
                "VALIDATION_ERROR",
                f"The name needs 2 to {MAX_NAME_LENGTH} characters. Choose another name.",
            )
        if await name_taken(db, project_id, name):
            raise APIError(
                409,
                "DATASET_NAME_EXISTS",
                "The project already has a dataset by that name. Pass its dataset id to add a "
                "version, or choose another name.",
            )
        dataset, version = await _add_dataset(
            db,
            project_id=project_id,
            user_id=user_id,
            dataset_id=uuid4(),
            name=name,
            description=None,
            csv=csv,
            request_id=request_id,
        )
    source_details: dict[str, Any] = {}
    if dictionary is not None:
        source_details["dictionary"] = dictionary.model_dump(mode="json")
    if manifest is not None:
        source_details["manifest"] = manifest.model_dump(mode="json", by_alias=True)
    if source_details:
        version.source_details = source_details
    await refresh_project_status(db, project)
    await db.commit()
    return dataset, version
