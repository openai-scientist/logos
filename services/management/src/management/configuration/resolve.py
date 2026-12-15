"""What each scope chose, and the values in force where they meet.

A scope stores only what someone chose there (``CHOSEN``, sparse), beside what else its version
holds, so "not set here" and "set to the default" stay apart. The nearest scope that chose a value
wins; with none, the catalogue's default.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration import store
from management.configuration.catalogue import (
    CATALOGUE,
    PLATFORM,
    PROJECT,
    WORKSPACE,
    Refused,
    checked,
)
from management.configuration.models import ConfigVersion

logger = logging.getLogger(__name__)
#: Where a scope's version keeps what was chosen for the catalogue's settings.
CHOSEN = "settings"
DEFAULT = "default"


@dataclass(frozen=True)
class Effective:
    """The values in force: ``origin`` says which scope each came from (or ``default``), and
    ``versions`` the version of each scope read (0: nothing was ever set there)."""

    values: Mapping[str, Any]
    origin: Mapping[str, str]
    versions: Mapping[str, int]

    def __getitem__(self, key: str) -> Any:
        return self.values[key]


def chosen(row: ConfigVersion | None) -> dict[str, Any]:
    """What one version chose. A key or a value the catalogue no longer takes is left out, and
    said in the log: the next scope decides, as if it was never set."""
    kept = {}
    for key, value in ((row.values if row else {}).get(CHOSEN) or {}).items():
        setting = CATALOGUE.get(key)
        try:
            if setting is not None and row is not None and row.scope_type in setting.scopes:
                kept[key] = setting.read(value)
                continue
        except ValidationError:
            pass
        logger.warning("a stored setting is no longer taken: %s", key)
    return kept


def scope_ids(project_id: UUID | None, workspace_id: UUID | None) -> list[tuple[str, str]]:
    ids = [(PLATFORM, PLATFORM)]
    if project_id is not None:
        ids.append((PROJECT, str(project_id)))
    if workspace_id is not None:
        ids.append((WORKSPACE, str(workspace_id)))
    return ids


async def effective(
    db: AsyncSession, project_id: UUID | None = None, workspace_id: UUID | None = None
) -> Effective:
    """The values in force for a Workspace, a project or the Platform, as the scopes stand now."""
    values = {key: setting.default for key, setting in CATALOGUE.items()}
    origin = dict.fromkeys(CATALOGUE, DEFAULT)
    versions = {}
    for scope, scope_id in scope_ids(project_id, workspace_id):
        row = await store.head(db, scope, scope_id)
        versions[scope] = row.version if row else 0
        for key, value in chosen(row).items():
            values[key], origin[key] = value, scope
    return Effective(values, origin, versions)


async def publish(
    db: AsyncSession,
    scope: str,
    scope_id: str,
    *,
    parent_version: int,
    set_: Mapping[str, Any],
    unset: list[str],
    user_id: UUID | None,
) -> tuple[ConfigVersion | None, dict[str, dict[str, Any]]]:
    """Publish the scope's next version with ``set_`` chosen and ``unset`` given back to the wider
    scope; what else the version holds is kept. Returns the version in force and each change
    (``from`` and ``to``; None: not set here). Nothing changed: no version is published."""
    for key in unset:
        if key not in CATALOGUE:
            raise Refused(key, "there is no such setting")
    current = await store.head(db, scope, scope_id)
    before = chosen(current)
    after = {k: v for k, v in before.items() if k not in unset}
    after |= {key: checked(scope, key, value) for key, value in set_.items()}
    changes = {
        key: {"from": before.get(key), "to": after.get(key)}
        for key in sorted(before.keys() | after.keys())
        if (key in before, before.get(key)) != (key in after, after.get(key))
    }
    if not changes and (current.version if current else 0) == parent_version:
        return current, {}
    row = await store.publish(
        db,
        scope,
        scope_id,
        {**(current.values if current else {}), CHOSEN: after},
        parent_version=parent_version,
        user_id=user_id,
    )
    return row, changes
