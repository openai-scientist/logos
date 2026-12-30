"""At the seal: say in the Study Record when the outcome was already seen in the upload profile.

See ``management.datasets.profile_views``. The seal itself is unchanged; the note is written
before its job runs, so the record shows it ahead of the looks the seal allows."""

from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import DatasetVersion
from management.datasets.profile_views import PRE_SEAL_VIEW, pre_seal_note, views_of
from management.workspace.data.store import SOURCE_PREFIX
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_writes

logger = logging.getLogger(__name__)

DATA_VERSION = "data.datasetversion"


async def platform_version_of(db: AsyncSession, workspace: Workspace) -> DatasetVersion | None:
    """The platform version the Workspace's newest data version was read from, if any."""
    row = await db.scalar(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace.id, StudyRecord.object_kind == DATA_VERSION)
        .order_by(StudyRecord.seq.desc())
        .limit(1)
    )
    source = str(((row.payload or {}).get("data") or {}).get("source") or "") if row else ""
    if not source.startswith(SOURCE_PREFIX):
        return None
    try:
        return await db.get(DatasetVersion, UUID(source.removeprefix(SOURCE_PREFIX).split("#")[0]))
    except ValueError:
        return None


async def note_pre_seal_view(
    app_state, db: AsyncSession, workspace: Workspace, outcome: str, user_id: UUID
) -> bool:
    """Write ``data.pre_seal_view`` when ``outcome`` was seen in the upload profile of the
    dataset the Workspace reads; whether it was. A note that cannot be written never blocks the
    seal."""
    try:
        version = await platform_version_of(db, workspace)
        if version is None:
            return False
        seen = await views_of(db, version.dataset_id, outcome)
        if seen is None:
            return False
        async with study_writes(app_state, workspace.id) as writes:
            await append_record(
                writes,
                workspace.id,
                kind=PRE_SEAL_VIEW,
                payload=pre_seal_note(outcome, seen),
                actor_kind="platform",
                actor_user_id=user_id,
                actor_label="upload profile",
            )
        return True
    except Exception:
        logger.warning("could not note a pre-seal view", exc_info=True)
        return False
