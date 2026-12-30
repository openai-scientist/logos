"""Whether a data version may be used: the one place that says it, for every Workspace
(``usable`` for a publication work rests on: there, not withdrawn, its bytes unchanged, and the
project still has the right to use it).

``in_use``: the current one. ``superseded``: Data published another in its place; it is whole and
unchanged, so work on it goes on, and is told that a newer one exists. ``withdrawn``: nobody works
on it any more, and what rested on it must move."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.governance import ensure_publication_use
from management.datasets.models import DatasetVersion

Use = Literal["in_use", "superseded", "withdrawn"]
#: ``use_of`` is ``in_use``, for a query
IN_USE = DatasetVersion.status == "active"
#: how each Workspace moves off a withdrawn version
MOVE = {
    "design": "To go on, use the newest data for this plan (refresh). When Data has published "
    "none since, publish a version there first",
    "question": "To go on, have the Data Workspace publish a version, then accept its new link "
    "here: a new Run starts on it",
}


def use_of(version: DatasetVersion | None) -> Use:
    """A version that is no longer there reads as withdrawn."""
    if version is None or version.status == "withdrawn":
        return "withdrawn"
    return "in_use" if version.status == "active" else "superseded"


def withdrawn_text(version: DatasetVersion | None, kind: str) -> str:
    why = f" ({version.status_reason})" if version is not None and version.status_reason else ""
    return f"The data version this work reads was withdrawn{why}. {MOVE[kind]}."


def require_usable(version: DatasetVersion | None, kind: str) -> DatasetVersion:
    if version is None or use_of(version) == "withdrawn":
        raise APIError(409, "HANDOFF_STALE", withdrawn_text(version, kind))
    return version


async def usable(
    db: AsyncSession, project_id: UUID, version_id: UUID | str, kind: str,
    sha256: str | None = None, *, lock: bool = False,
) -> DatasetVersion:  # fmt: skip
    """The publication ``version_id``, or an APIError with why work may not rest on it now.
    ``sha256``: the bytes the work was made on. ``lock``: nobody changes it until the commit."""
    version = require_usable(
        await db.get(
            DatasetVersion,
            UUID(str(version_id)),
            with_for_update=lock or None,
            populate_existing=lock,
        ),
        kind,
    )
    if version.kind != "published" or (sha256 is not None and version.sha256 != sha256):
        raise APIError(
            409,
            "PRODUCT_INTEGRITY",
            f"The data version this work reads no longer matches its hash. {MOVE[kind]}.",
        )
    await ensure_publication_use(db, project_id, version)
    return version
