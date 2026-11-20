"""The one writer of configuration: publish the next version of a scope, read the one in force."""

import hashlib
import json
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration.models import ConfigSnapshot, ConfigVersion
from management.core.errors import APIError


def digest_of(values: Any) -> str:
    text = json.dumps(values, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


async def head(db: AsyncSession, scope_type: str, scope_id: str) -> ConfigVersion | None:
    """The version in force: the newest published one, or None while the scope is all defaults."""
    return await db.scalar(
        select(ConfigVersion)
        .where(ConfigVersion.scope_type == scope_type, ConfigVersion.scope_id == scope_id)
        .order_by(ConfigVersion.version.desc())
        .limit(1)
    )


async def at(
    db: AsyncSession, scope_type: str, scope_id: str, version: int
) -> ConfigVersion | None:
    return await db.scalar(
        select(ConfigVersion).where(
            ConfigVersion.scope_type == scope_type,
            ConfigVersion.scope_id == scope_id,
            ConfigVersion.version == version,
        )
    )


async def history(db: AsyncSession, scope_type: str, scope_id: str) -> list[ConfigVersion]:
    """Every published version of a scope, newest first."""
    return list(
        await db.scalars(
            select(ConfigVersion)
            .where(ConfigVersion.scope_type == scope_type, ConfigVersion.scope_id == scope_id)
            .order_by(ConfigVersion.version.desc())
        )
    )


async def publish(
    db: AsyncSession,
    scope_type: str,
    scope_id: str,
    values: dict[str, Any],
    *,
    parent_version: int,
    user_id: UUID | None,
) -> ConfigVersion:
    """Publish `values` as the version after `parent_version`. Two publishers from the same
    parent: the second gets 409 CONFLICT and nothing is written (one version per number)."""
    current = await head(db, scope_type, scope_id)
    if (current.version if current else 0) != parent_version:
        raise APIError(409, "CONFLICT", "The settings changed since you read them. Reload them.")
    row = ConfigVersion(
        scope_type=scope_type,
        scope_id=scope_id,
        version=parent_version + 1,
        values=values,
        digest=digest_of(values),
        published_by_user_id=user_id,
    )
    try:
        async with db.begin_nested():
            db.add(row)
    except IntegrityError:
        raise APIError(
            409, "CONFLICT", "The settings changed since you read them. Reload them."
        ) from None
    return row


async def snapshot_of(db: AsyncSession, run_id: UUID) -> ConfigSnapshot | None:
    return await db.scalar(select(ConfigSnapshot).where(ConfigSnapshot.run_id == run_id))
