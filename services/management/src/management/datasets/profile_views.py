"""Who saw a column's distribution in the upload profile, and what a later seal makes of it.

The upload profile shows what every column holds, before any Data Workspace has chosen an outcome
or sealed rows. When a Workspace seals on a column whose distribution someone already saw there,
that look happened before the seal and on every row: it is not a look the core counted
(``logos_data.objects.Look`` is a read of the outcome on sealed rows), so the Workspace's Study
Record says so in its own words (``data.pre_seal_view``), for the agent, the Critic and whoever
reviews the handoff. Nothing is refused: the record makes the order of events visible."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import DatasetProfileView, DatasetVersion

if TYPE_CHECKING:
    from management.datasets.profiling import CombinedTable

PRE_SEAL_VIEW = "data.pre_seal_view"
MAX_COLUMNS = 500


async def record_views(
    db: AsyncSession,
    version: DatasetVersion | CombinedTable,
    user_id: UUID,
    columns: Iterable[str],
) -> int:
    """Keep the first time ``user_id`` saw each of ``columns`` of ``version``; how many are new."""
    wanted = {c for c in columns if c in set(version.column_names or [])}
    if not wanted:
        return 0
    seen = set(
        await db.scalars(
            select(DatasetProfileView.column).where(
                DatasetProfileView.version_id == version.id,
                DatasetProfileView.user_id == user_id,
                DatasetProfileView.column.in_(wanted),
            )
        )
    )
    new = sorted(wanted - seen)
    for column in new:
        db.add(
            DatasetProfileView(
                dataset_id=version.dataset_id, version_id=version.id, column=column, user_id=user_id
            )
        )
    return len(new)


async def views_of(db: AsyncSession, dataset_id: UUID, column: str) -> dict[str, Any] | None:
    """How many people saw ``column`` of any version of the dataset, and when first; ``None``
    when nobody did."""
    people, first = (
        await db.execute(
            select(
                func.count(func.distinct(DatasetProfileView.user_id)),
                func.min(DatasetProfileView.first_viewed_at),
            ).where(
                DatasetProfileView.dataset_id == dataset_id, DatasetProfileView.column == column
            )
        )
    ).one()
    if not people:
        return None
    return {"people": int(people), "first_viewed_at": first}


def pre_seal_note(column: str, seen: dict[str, Any]) -> dict[str, Any]:
    """The Study Record payload for a seal on a column already seen in the upload profile."""
    first: datetime | None = seen.get("first_viewed_at")
    people = seen["people"]
    who = "1 person" if people == 1 else f"{people} people"
    return {
        "summary": (
            f"The distribution of {column} was shown to {who} in the dataset's upload profile "
            "before this seal, over every row: expectations about it stated since are not blind to "
            "its distribution."
        ),
        "column": column,
        "people": people,
        "first_viewed_at": first.isoformat() if first else None,
        "scope": "all rows, one column at a time",
    }
