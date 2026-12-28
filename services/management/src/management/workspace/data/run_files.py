"""The dataset files a Run of a data Workspace is started on (``kinds.RunFilesOf``): checked and
their combination measured before the Run opens, then the Workspace opened on them and its checks
queued."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from logos_dataset.combine import CombineRefused
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.sessions import Principal
from management.datasets.models import Dataset, DatasetVersion
from management.workspace import runs
from management.workspace.data import lifecycle
from management.workspace.data.lifecycle_routes import open_version
from management.workspace.data.routes import checked, submit_checks
from management.workspace.data.tables import ParentUnreadable, label_of, measure_line
from management.workspace.kinds import Chosen
from management.workspace.models import Workspace
from management.workspace.record import Actor


async def choose(
    app_state, db: AsyncSession, project_id: UUID, workspace: Workspace, body, primary
) -> Chosen:
    """The files ``body`` (``runs_routes.RunStart``) names, checked; ``primary``: the one the line
    studies, None when it names none."""
    others = [i for i in body.inputs if i.role != "primary"]
    ids = [i.dataset_version_id for i in body.inputs]
    if len(set(ids)) != len(ids):
        raise APIError(422, "INPUT_TWICE", "Each dataset version is chosen once")
    if any(i.role == "lookup" and not (i.key or "").strip() for i in others):
        raise APIError(422, "KEY_REQUIRED", "A lookup names the column both tables share")
    opened = await lifecycle.latest_revision(db, workspace)
    if opened is None and primary is not None and body.aim is None:
        raise APIError(422, "AIM_REQUIRED", "Say how the data will be used to open the Workspace")
    if opened is None and primary is None and body.until:
        raise APIError(422, "INPUT_REQUIRED", "Choose the data the Workspace opens on")
    if opened is not None and primary is not None:
        if primary.dataset_version_id != opened.opened_from_version_id:
            raise APIError(
                409, "INPUT_NOT_IN_WORKSPACE",
                "This research line studies the version it was opened on; other data is another "
                "Workspace",
            )  # fmt: skip
        declared = sorted((s["version_id"], s["role"], s.get("key")) for s in opened.inputs)
        asked = sorted((str(i.dataset_version_id), i.role, i.key) for i in others)
        if others and asked != declared:
            raise APIError(
                409, "INPUTS_FIXED",
                "The files of a research line are fixed when it opens: the checks, the seal and "
                "the steps read the table they make. Other files are another Workspace",
            )  # fmt: skip
    if opened is not None or primary is None:
        return Chosen(primary, opened, [], [], None)
    described, specs, versions = [], [], {}
    for chosen in [primary, *others]:
        entry = await runs.describe_version(
            db, chosen.dataset_version_id, chosen.role,
            **({"key": chosen.key.strip()} if chosen.key else {}),
        )  # fmt: skip
        if entry is None or not await _in_project(db, project_id, entry):
            raise APIError(404, "NOT_FOUND", "Dataset version was not found")
        if entry["kind"] not in lifecycle.OPENABLE:
            raise APIError(409, "VERSION_NOT_OPENABLE", "Choose an intake or a published version")
        version = await db.get(DatasetVersion, chosen.dataset_version_id)
        versions[chosen.dataset_version_id] = version
        described.append(entry)
        if chosen.role != "primary":
            spec = {
                "version_id": entry["version_id"],
                "dataset_id": entry["dataset_id"],
                "role": chosen.role,
                "label": label_of(await db.get(Dataset, version.dataset_id), version),
                "output_sha256": entry["output_sha256"],
            }
            if chosen.key:
                spec["key"] = chosen.key.strip()
            specs.append(spec)
    report = None
    if specs:
        try:
            report = await measure_line(app_state, db, versions[primary.dataset_version_id], specs)
        except CombineRefused as error:
            raise APIError(422, "INPUTS_DO_NOT_COMBINE", str(error), reason=error.reason) from error
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
    return Chosen(primary, None, described, specs, report)


async def begin(
    app_state, db: AsyncSession, principal: Principal, workspace: Workspace, chosen: Chosen, body
) -> dict[str, Any]:
    """Open the Workspace on the chosen files if it was not opened, and queue the check suite if it
    never ran: what was started, as the Run's answer gives it."""
    work: dict[str, Any] = {}
    if chosen.opened is None:
        revision, _, warnings = await open_version(
            app_state, db, principal, workspace, chosen.primary.dataset_version_id,
            body.aim, body.outcome, chosen.specs,
        )  # fmt: skip
        work |= {"opened": True, "warnings": warnings}
    else:
        revision = chosen.opened
    if not await checked(app_state, db, workspace.id):
        work["checks_job_id"] = await submit_checks(
            app_state, db, Actor("platform", principal.user.id), workspace,
            revision.opened_from_version_id, by_run=True,
        )  # fmt: skip
    return work


async def _in_project(db: AsyncSession, project_id: UUID, described: dict[str, Any]) -> bool:
    dataset = await db.get(Dataset, UUID(described["dataset_id"]))
    return dataset is not None and dataset.project_id == project_id
