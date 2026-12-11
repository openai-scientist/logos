"""Who may use a dataset: its classification, and data-use grants for the sensitive ones.

A dataset classified `confidential` or `restricted` is read by a run only under a data-use grant
in force for that project and dataset; the check is made at admission (`ensure_data_use`).
"""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.authority.models import ApprovalRequest
from management.authority.service import approved
from management.core.errors import APIError
from management.datasets.models import (
    CLASSIFICATIONS,
    DatasetClassification,
    DatasetVersion,
    DataUseGrant,
)

DEFAULT_LEVEL = "internal"
NEEDS_GRANT = ("confidential", "restricted")


def rank(level: str) -> int:
    return CLASSIFICATIONS.index(level)


async def _approved(db: AsyncSession, request_id: UUID | None) -> bool:
    if request_id is None:
        return True
    return await approved(db, request_id)


async def classification(
    db: AsyncSession, dataset_id: UUID
) -> tuple[str, DatasetClassification | None]:
    """The level in force and the pending lowering, if any."""
    rows = list(
        await db.scalars(
            select(DatasetClassification)
            .where(DatasetClassification.dataset_id == dataset_id)
            .order_by(DatasetClassification.created_at.desc())
        )
    )
    pending = None
    for row in rows:
        if await _approved(db, row.approval_request_id):
            return row.level, pending
        if pending is None:
            request = await db.get(ApprovalRequest, row.approval_request_id)
            if request is not None and request.state in ("requested", "in_review"):
                pending = row
    return DEFAULT_LEVEL, pending


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


async def grant_state(db: AsyncSession, grant: DataUseGrant) -> str:
    if grant.revoked_at is not None:
        return "revoked"
    if not await approved(db, grant.approval_request_id):
        request = await db.get(ApprovalRequest, grant.approval_request_id)
        if request is None:
            return "rejected"
        if request.state in ("requested", "in_review"):
            return "requested"
        # Approved without a receipt that proves it: not in force, and said so.
        return "unverified" if request.state == "approved" else request.state
    return "expired" if _aware(grant.expires_at) <= datetime.now(UTC) else "active"


async def may_use(db: AsyncSession, project_id: UUID, dataset_id: UUID) -> bool:
    """The dataset needs no grant, or the project holds one in force for it."""
    level, _ = await classification(db, dataset_id)
    if level not in NEEDS_GRANT:
        return True
    grants = await db.scalars(
        select(DataUseGrant).where(
            DataUseGrant.project_id == project_id, DataUseGrant.dataset_id == dataset_id
        )
    )
    for grant in grants:
        if await grant_state(db, grant) == "active":
            return True
    return False


async def versions_allowed(db: AsyncSession, project_id: UUID, version_ids) -> bool:
    """Every dataset behind these versions may be used by the project now."""
    ids = [v for v in version_ids if v]
    if not ids:
        return True
    datasets = await db.scalars(select(DatasetVersion.dataset_id).where(DatasetVersion.id.in_(ids)))
    for dataset_id in set(datasets):
        if not await may_use(db, project_id, dataset_id):
            return False
    return True


async def ensure_data_use(db: AsyncSession, project_id: UUID, dataset_id: UUID) -> None:
    """403 DATA_USE_DENIED when the dataset needs a grant and none is in force (fails closed)."""
    if await may_use(db, project_id, dataset_id):
        return
    level, _ = await classification(db, dataset_id)
    raise APIError(
        403,
        "DATA_USE_DENIED",
        f"This dataset is {level}: a run may use it only under an approved data-use grant.",
        reason="M04.NO_ACTIVE_GRANT",
    )


async def ensure_versions_allowed(db: AsyncSession, project_id: UUID, version_ids) -> None:
    """403 DATA_USE_DENIED when any dataset behind these versions may not be used now."""
    if await versions_allowed(db, project_id, version_ids):
        return
    raise APIError(
        403,
        "DATA_USE_DENIED",
        "The data behind these results may no longer be used: its data-use grant is not in force.",
        reason="M04.NO_ACTIVE_GRANT",
    )


async def ensure_publication_use(
    db: AsyncSession, project_id: UUID, publication: DatasetVersion
) -> None:
    """Authorize each source dataset used by a publication, including combined ancestors."""
    pending = [publication]
    seen: set[UUID] = set()
    datasets: set[UUID] = set()
    while pending:
        version = pending.pop()
        if version.id in seen:
            continue
        seen.add(version.id)
        datasets.add(version.dataset_id)
        sources = {
            UUID(str(item["version_id"]))
            for item in (version.source_details or {}).get("inputs", [])
        }
        if version.parent_version_id is not None:
            sources.add(version.parent_version_id)
        for source in sources - seen:
            upstream = await db.get(DatasetVersion, source)
            if upstream is None:
                raise APIError(409, "INPUT_DATA_MISMATCH", "A publication source is unavailable")
            pending.append(upstream)
    for dataset_id in datasets:
        await ensure_data_use(db, project_id, dataset_id)
