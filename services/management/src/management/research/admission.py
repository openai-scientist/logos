"""The configuration a run is admitted with: resolved once, kept as a snapshot, read by the run.

The Platform's settings are ceilings over the project's: where a project asks for more than the
Platform allows, the Platform's value is in force and the snapshot says so (`capped`). A run
reads its limits from its snapshot, so a later settings change does not change a run under way.
"""

from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration import store
from management.configuration.models import ConfigSnapshot
from management.projects.settings_service import get_snapshot
from management.research.platform_settings import (
    PlatformSettings,
    load_platform_settings,
    platform_version,
)

# (project section, field, Platform ceiling field): the project's value may not exceed it.
CEILINGS = (
    ("runs", "token_budget", "run_max_token_budget"),
    ("spending", "token_limit", "platform_monthly_token_limit"),
)


def resolve(platform: PlatformSettings, sections: dict[str, dict[str, Any]]):
    """The project's sections with every Platform ceiling applied, and what each ceiling cut."""
    resolved = {name: dict(values) for name, values in sections.items()}
    capped: dict[str, Any] = {}
    for section, field, ceiling_field in CEILINGS:
        ceiling = getattr(platform, ceiling_field)
        asked = resolved[section][field]
        if asked > ceiling:
            resolved[section][field] = ceiling
            capped[f"{section}.{field}"] = {"set": asked, "ceiling": ceiling}
    return resolved, capped


async def admit(db: AsyncSession, run) -> ConfigSnapshot:
    """Take the run's snapshot. Called once, in the transaction that creates the run."""
    platform = await load_platform_settings(db)
    project = await get_snapshot(db, run.project_id)
    sections, capped = resolve(platform, project.sections)
    values = {"platform": platform.model_dump(mode="json"), "project": sections}
    snapshot = ConfigSnapshot(
        run_id=run.id,
        project_id=run.project_id,
        versions={"platform": await platform_version(db), "project": project.version},
        values=values,
        capped=capped,
        digest=store.digest_of(values),
    )
    db.add(snapshot)
    return snapshot


async def run_settings(db: AsyncSession, run_id: UUID, project_id: UUID):
    """The Platform settings and project sections a run was admitted with. A run admitted
    before snapshots existed reads the settings in force, as it always did."""
    snapshot = await store.snapshot_of(db, run_id)
    if snapshot is None:
        platform = await load_platform_settings(db)
        sections, _ = resolve(platform, (await get_snapshot(db, project_id)).sections)
        return platform, sections
    platform = PlatformSettings.model_validate(
        {k: v for k, v in snapshot.values["platform"].items() if k in PlatformSettings.model_fields}
    )
    return platform, snapshot.values["project"]
