"""The dataset a Run of a data Workspace is started on (``kinds.RunFilesOf``): checked before the
Run opens, then the Workspace opened on it and its checks queued."""

from __future__ import annotations

from hashlib import sha256
from typing import Any
from uuid import UUID

from logos_dataset.rebuild import table_from_bytes
from logos_dataset.seal import SealError, confirmation_mask, seed_of
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.sessions import Principal
from management.datasets.models import Dataset, DatasetVersion
from management.workspace import runs
from management.workspace.data import lifecycle
from management.workspace.data.lifecycle_routes import open_version
from management.workspace.data.routes import checked, submit_checks
from management.workspace.data.tables import ParentUnreadable, collection_table, parent_table
from management.workspace.kinds import Chosen
from management.workspace.models import Workspace
from management.workspace.record import Actor


async def choose(
    app_state, db: AsyncSession, project_id: UUID, workspace: Workspace, body, primary
) -> Chosen:
    """The version ``body`` (``runs_routes.RunStart``) names, checked; ``primary``: the one the
    line studies. The Run keeps what it was when it was chosen: its layout and its hashes."""
    if primary is None:
        return Chosen()
    if body.aim is None:
        raise APIError(422, "AIM_REQUIRED", "Say how the data will be used to open the Workspace")
    entry = await runs.describe_version(db, primary.dataset_version_id, "primary")
    if entry is None or not await _in_project(db, project_id, entry):
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    version = await db.get(DatasetVersion, primary.dataset_version_id)
    if version.layout != "package" and version.kind not in lifecycle.OPENABLE:
        raise APIError(
            409, "VERSION_NOT_OPENABLE", "Choose an intake, published version or collection"
        )
    if primary.package_sha256 is not None and (
        version.layout != "package" or primary.package_sha256 != version.package_sha256
    ):
        raise APIError(409, "DATASET_CHANGED", "The collection changed; preview again")
    if version.layout == "package":
        table, report = await collection_table(db, app_state.file_store, version)
    else:
        try:
            table = await parent_table(db, app_state.file_store, version)
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
        report = {}
    frame = table_from_bytes(table)
    if body.split:
        _check_split(body, frame, table)
    kept = {"layout": version.layout, "package_sha256": version.package_sha256, "rows": len(frame)}
    return Chosen(primary, None, [{**entry, **kept}], [], {**report, **kept})


def _check_split(body, frame, table: bytes) -> None:
    """The rows the researcher sets apart can be set apart in this table."""
    split = body.split
    if body.aim != "predict_or_test" or body.defer_checks:
        raise APIError(422, "INVALID_SPLIT", "Choose Predict & seal with initial checks.")
    if not body.outcome or body.outcome not in frame.columns:
        raise APIError(422, "INVALID_SPLIT", "Choose a target column from this dataset.")
    column = split.column
    if (split.method in ("by_group", "by_time")) != bool(column):
        raise APIError(422, "INVALID_SPLIT", "Only group and time splits require a column.")
    if column and (column == body.outcome or column not in frame.columns):
        raise APIError(422, "INVALID_SPLIT", "Choose a dataset column other than the target.")
    try:
        confirmation_mask(
            frame, split.method, split.fraction, seed_of(sha256(table).hexdigest()),
            [column] if column else [],
        )  # fmt: skip
    except SealError as error:
        raise APIError(422, "INVALID_SPLIT", str(error)) from error


async def begin(
    app_state, db: AsyncSession, principal: Principal, workspace: Workspace, chosen: Chosen, body
) -> dict[str, Any]:
    """Open the Run's line on the chosen version and queue its check suite: what was started, as
    the Run's answer gives it."""
    revision, _, warnings = await open_version(
        app_state, db, principal, workspace, chosen.primary.dataset_version_id,
        body.aim, body.outcome,
    )  # fmt: skip
    work: dict[str, Any] = {"opened": True, "warnings": warnings}
    if not body.defer_checks and not await checked(app_state, db, workspace.id):
        work["checks_job_id"] = await submit_checks(
            app_state, db, Actor("platform", principal.user.id), workspace,
            revision.opened_from_version_id, outcome=body.outcome if body.split else None,
            split=body.split.spec() if body.split else None, by_run=True,
        )  # fmt: skip
    return work


async def _in_project(db: AsyncSession, project_id: UUID, described: dict[str, Any]) -> bool:
    dataset = await db.get(Dataset, UUID(described["dataset_id"]))
    return dataset is not None and dataset.project_id == project_id
