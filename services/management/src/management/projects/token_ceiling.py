"""The most tokens a project may use in a month, set by a Platform Admin.

One default for every project, and a project may have its own. A Project Manager sets the
project's limit below it and cannot switch the limit off."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration import store
from management.core.errors import APIError
from management.projects.models import Project

#: The highest a ceiling or a limit can be.
MOST_TOKENS = 1_000_000_000
#: The ceiling of a project until an administrator sets another.
DEFAULT_CEILING = 300_000_000
#: Its name among the Platform settings (``research/platform_settings.py``).
SETTING = "project_token_ceiling"


async def default_ceiling(db: AsyncSession) -> int:
    row = await store.head(db, "platform", "platform")
    saved = row.values.get(SETTING) if row else None
    return saved if isinstance(saved, int) and saved > 0 else DEFAULT_CEILING


async def ceiling_of(db: AsyncSession, project_id: UUID) -> int:
    own = await db.scalar(select(Project.token_ceiling).where(Project.id == project_id))
    return own or await default_ceiling(db)


async def ensure_under_ceiling(db: AsyncSession, project_id: UUID, token_limit: int) -> None:
    ceiling = await ceiling_of(db, project_id)
    if token_limit > ceiling:
        raise APIError(
            422,
            "ABOVE_TOKEN_CEILING",
            f"The limit can be at most {ceiling:,} tokens a month. Only an administrator can "
            "raise that.",
        )
