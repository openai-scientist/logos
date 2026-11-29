"""The configuration a run is admitted with: resolved once, kept as a snapshot, read by the run.

The Platform's settings are ceilings over the project's: where a project asks for more than the
Platform allows, the Platform's value is in force and the snapshot says so (`capped`). A run
reads its limits from its snapshot, so a later settings change does not change a run under way.
"""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from logos_contract.language import DEFAULT_LANGUAGE, detect_language
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration import store
from management.configuration.models import ConfigSnapshot, ConfigVersion
from management.projects.settings_service import get_snapshot
from management.research.models import ResearchRun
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


async def _engine_heads(db: AsyncSession) -> dict[str, ConfigVersion]:
    """Each engine's overrides in force; an engine with none runs on its own defaults."""
    heads: dict[str, ConfigVersion] = {}
    for row in await db.scalars(select(ConfigVersion).where(ConfigVersion.scope_type == "engine")):
        if row.scope_id not in heads or row.version > heads[row.scope_id].version:
            heads[row.scope_id] = row
    return heads


async def admit(db: AsyncSession, run) -> ConfigSnapshot:
    """Take the run's snapshot. Called once, in the transaction that creates the run."""
    platform = await load_platform_settings(db)
    project = await get_snapshot(db, run.project_id)
    sections, capped = resolve(platform, project.sections)
    stored = await store.head(db, "project", str(run.project_id))
    if "general" not in (stored.values if stored else {}):
        # The project never chose a language: the run reads in the one its problem is written in.
        case = run.research_case or {}
        for field in ("problem", "intent"):
            detected = detect_language(((case.get(field) or {}).get("text")) or "")
            if detected:
                sections["general"]["language"] = detected
                break
    engines = await _engine_heads(db)
    values = {
        "platform": platform.model_dump(mode="json"),
        "project": sections,
        "engines": {key: dict(row.values) for key, row in engines.items()},
    }
    snapshot = ConfigSnapshot(
        run_id=run.id,
        project_id=run.project_id,
        versions={
            "platform": await platform_version(db),
            "project": project.version,
            **{f"engine:{key}": row.version for key, row in engines.items()},
        },
        values=values,
        capped=capped,
        digest=store.digest_of(values),
    )
    db.add(snapshot)
    # The session does not autoflush: the first stage of the run reads this row in the same
    # transaction, so it must be written before admission returns.
    await db.flush()
    return snapshot


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


async def _admitted_snapshot(db: AsyncSession, run_id: UUID) -> ConfigSnapshot | None:
    """The snapshot the run was admitted with; None only for a run created before the first
    snapshot of this database was taken (the run predates snapshots). Any later run has one, so
    its absence is an error and never a silent fall back to the settings in force."""
    snapshot = await store.snapshot_of(db, run_id)
    if snapshot is not None:
        return snapshot
    run = await db.get(ResearchRun, run_id)
    first = await db.scalar(select(func.min(ConfigSnapshot.created_at)))
    if run is None or run.created_at is None or first is None:
        return None
    if _utc(run.created_at) < _utc(first):
        return None
    raise RuntimeError(f"run {run_id} was admitted without a configuration snapshot")


async def run_settings(db: AsyncSession, run_id: UUID, project_id: UUID):
    """The Platform settings and project sections a run was admitted with. A run created before
    snapshots existed reads the settings in force, as it always did."""
    snapshot = await _admitted_snapshot(db, run_id)
    if snapshot is None:
        platform = await load_platform_settings(db)
        sections, _ = resolve(platform, (await get_snapshot(db, project_id)).sections)
        return platform, sections
    platform = PlatformSettings.model_validate(
        {k: v for k, v in snapshot.values["platform"].items() if k in PlatformSettings.model_fields}
    )
    return platform, snapshot.values["project"]


def loops_exhausted(run, admitted) -> bool:
    """Whether the run used all its loops: a send-back that starts no evidence round (a stage done
    again, a revision) counts the iterations less the rounds, which only max_rounds holds."""
    return run.iteration - (run.round - 1) >= admitted.max_iterations


async def run_language(db: AsyncSession, run) -> str:
    """The language the researcher reads, as the run was admitted with it."""
    _, sections = await run_settings(db, run.id, run.project_id)
    return (sections.get("general") or {}).get("language", DEFAULT_LANGUAGE)


async def engine_overrides_of_run(db: AsyncSession, run_id: UUID, engine_key: str):
    """The admin's overrides for ``engine_key`` the run was admitted with; None for a run admitted
    before engine settings were part of the snapshot (it reads the overrides in force)."""
    snapshot = await _admitted_snapshot(db, run_id)
    if snapshot is None or "engines" not in snapshot.values:
        return None
    return snapshot.values["engines"].get(engine_key, {})
