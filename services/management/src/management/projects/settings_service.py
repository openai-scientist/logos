"""Reads and publishes project settings. Fields missing from a version use the defaults.

Each save publishes the project's next configuration version; the newest is in force."""

from typing import Any
from uuid import UUID

from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.authority.service import apply_policy
from management.configuration import store
from management.configuration.models import ConfigVersion
from management.core.config import Settings
from management.core.errors import APIError
from management.projects.schemas.settings import (
    SECTIONS,
    Capability,
    ProjectSettingsData,
)

# Settings the Platform applies today. Every other stored field is kept for the web app
# but changes nothing yet, and says so in `capabilities`.
SUPPORTED_FIELDS = frozenset(
    {
        "general.language",
        "general.timezone",  # the month of the spending report
        "runs.token_budget",  # a new run's budget when it names none
        "runs.stage_limit",  # a stage that works longer is asked to finish
        "access.inviters",
        "access.default_role",
        "access.expiry_days",
        "access.domains",
        "access.reviewers_see_data",
        "data.types",
        "data.same_name",
        "data.approval",
        "data.pii",
        "data.mask",
        "spending.capped",
        "spending.token_limit",
        "spending.warn_at",
        "spending.at_limit",
        "notifications.review",
        "notifications.finished",
        "notifications.comments",
        "notifications.members",
        "notifications.budget",
        "notifications.integrations",
        "review.before_lock",
    }
)

# File types the Platform can read. The form offers more; those cannot be saved yet.
READABLE_FILE_TYPES = frozenset({"CSV", "Excel", "SPSS", "Stata"})

# Free-text fields: the audit log records that they changed, never their values.
PRIVATE_FIELDS = frozenset({"domains", "billing_email", "languages", "exclude", "fields"})


def _section_values(stored: dict[str, Any], section: str) -> dict[str, Any]:
    """Stored values over the defaults. A stored field no longer valid falls back to default."""
    model = SECTIONS[section]
    defaults = model().model_dump()
    merged = {**defaults, **{k: v for k, v in stored.get(section, {}).items() if k in defaults}}
    try:
        return model.model_validate(merged).model_dump()
    except ValidationError:
        return defaults


def capabilities() -> dict[str, Capability]:
    return {
        f"{section}.{field}": (
            Capability(supported=True)
            if f"{section}.{field}" in SUPPORTED_FIELDS
            else Capability(supported=False, reason_code="NOT_ENFORCED_YET")
        )
        for section, model in SECTIONS.items()
        for field in model.model_fields
    }


async def _row(db: AsyncSession, project_id: UUID) -> ConfigVersion | None:
    return await store.head(db, "project", str(project_id))


def _snapshot(row: ConfigVersion | None) -> ProjectSettingsData:
    stored = row.values if row else {}
    return ProjectSettingsData(
        version=row.version if row else 0,
        updated_at=row.created_at if row else None,
        updated_by_user_id=(
            str(row.published_by_user_id) if row and row.published_by_user_id else None
        ),
        sections={section: _section_values(stored, section) for section in SECTIONS},
        capabilities=capabilities(),
    )


async def get_snapshot(db: AsyncSession, project_id: UUID) -> ProjectSettingsData:
    return _snapshot(await _row(db, project_id))


async def patch_section(
    db: AsyncSession,
    *,
    project_id: UUID,
    section: str,
    version: int,
    values: dict[str, Any],
    actor_user_id: UUID,
    request_id: str | None,
) -> ProjectSettingsData:
    """Save part of one section. The caller holds the project lock (`_manage_project`)."""
    model = SECTIONS.get(section)
    if model is None:
        raise APIError(404, "SETTINGS_SECTION_NOT_FOUND", "This settings section does not exist")
    if not values:
        raise APIError(422, "EMPTY_UPDATE", "Provide at least one setting to change")
    if section == "general" and values.get("visibility") == "organization":
        raise APIError(
            422,
            "SETTING_UNSUPPORTED",
            "Organization-wide visibility is not available yet. Keep the project to members.",
        )
    if section == "spending" and values.get("at_limit") == "pause":
        raise APIError(
            422,
            "SETTING_UNSUPPORTED",
            "Pausing runs at the limit is not available yet. Choose stop or notify.",
        )
    if section == "data" and isinstance(values.get("types"), list):
        unreadable = sorted({str(t) for t in values["types"]} - READABLE_FILE_TYPES)
        if unreadable:
            raise APIError(
                422,
                "SETTING_UNSUPPORTED",
                f"{', '.join(unreadable)} files can't be read yet. "
                "Allow CSV, Excel, SPSS or Stata.",
            )

    row = await _row(db, project_id)
    current_version = row.version if row else 0
    if version != current_version:
        raise APIError(
            409,
            "SETTINGS_VERSION_CONFLICT",
            "Someone else saved these settings. Reload the page to see their changes.",
        )

    stored = row.values if row else {}
    before = _section_values(stored, section)
    try:
        # Objects merge field by field; a list in `values` replaces the stored list.
        after = model.model_validate({**before, **values}).model_dump()
    except ValidationError as exc:
        raise RequestValidationError(
            [{**error, "loc": ("body", "values", *error["loc"])} for error in exc.errors()]
        ) from exc

    changed = sorted(field for field in after if after[field] != before[field])
    if not changed and section in stored:
        # Saving the same form again keeps the version, so other open tabs stay current. A first
        # save of a section is kept even at its defaults: the project then chose them, and a run
        # does not fall back to guessing (the language of its problem).
        return _snapshot(row)
    row = await store.publish(
        db,
        "project",
        str(project_id),
        {**stored, section: after},
        parent_version=current_version,
        user_id=actor_user_id,
    )
    record_audit(
        db,
        actor_user_id=actor_user_id,
        action="project.settings_updated",
        resource_type="project",
        resource_id=project_id,
        project_id=project_id,
        request_id=request_id,
        details={
            "section": section,
            "changed_fields": changed,
            "values": {
                field: {"from": before[field], "to": after[field]}
                for field in changed
                if field not in PRIVATE_FIELDS
            },
        },
    )
    await _push_policy(db, project_id, stored, row, actor_user_id)
    await db.flush()
    return _snapshot(row)


async def _push_policy(
    db: AsyncSession, project_id: UUID, before: dict, row: ConfigVersion, actor_user_id: UUID
) -> None:
    """The approval policy is the configuration's; the authority module holds a copy of each
    version that changes it."""
    asks = _section_values(row.values, "review")["before_lock"]
    if asks != _section_values(before, "review")["before_lock"]:
        await apply_policy(
            db,
            project_id=project_id,
            config_version_id=row.id,
            version=row.version,
            rules={"review_before_lock": asks},
            actor_user_id=actor_user_id,
        )


async def _version_values(db: AsyncSession, project_id: UUID, version: int) -> dict[str, Any]:
    """The stored values of one published version; version 0 is the defaults."""
    if version == 0:
        return {}
    row = await store.at(db, "project", str(project_id), version)
    if row is None:
        raise APIError(404, "NOT_FOUND", "This settings version does not exist")
    return row.values


async def list_versions(db: AsyncSession, project_id: UUID) -> list[ConfigVersion]:
    return await store.history(db, "project", str(project_id))


async def version_snapshot(db: AsyncSession, project_id: UUID, version: int) -> ProjectSettingsData:
    """One past version as it applied then, defaults filled in; every version stays readable."""
    if version == 0:
        return _snapshot(None)
    row = await store.at(db, "project", str(project_id), version)
    if row is None:
        raise APIError(404, "NOT_FOUND", "This settings version does not exist")
    return _snapshot(row)


def _differences(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    """Each field whose effective value differs; private free-text fields name no values."""
    changes = []
    for section in SECTIONS:
        old, new = _section_values(before, section), _section_values(after, section)
        for field in old:
            if old[field] != new[field]:
                private = field in PRIVATE_FIELDS
                changes.append(
                    {
                        "section": section,
                        "field": field,
                        "from": None if private else old[field],
                        "to": None if private else new[field],
                    }
                )
    return changes


async def compare_versions(
    db: AsyncSession, project_id: UUID, from_version: int, to_version: int
) -> list[dict[str, Any]]:
    return _differences(
        await _version_values(db, project_id, from_version),
        await _version_values(db, project_id, to_version),
    )


async def rollback(
    db: AsyncSession,
    *,
    project_id: UUID,
    to_version: int,
    version: int,
    actor_user_id: UUID,
    request_id: str | None,
) -> ProjectSettingsData:
    """Publish the values of an earlier version as the next version; nothing is rewritten, so
    every version stays readable. The caller holds the project lock (`_manage_project`)."""
    row = await _row(db, project_id)
    current_version = row.version if row else 0
    if version != current_version:
        raise APIError(
            409,
            "SETTINGS_VERSION_CONFLICT",
            "Someone else saved these settings. Reload the page to see their changes.",
        )
    stored = row.values if row else {}
    target = await _version_values(db, project_id, to_version)
    changes = _differences(stored, target)
    if not changes:
        return _snapshot(row)
    row = await store.publish(
        db,
        "project",
        str(project_id),
        target,
        parent_version=current_version,
        user_id=actor_user_id,
    )
    record_audit(
        db,
        actor_user_id=actor_user_id,
        action="project.settings_rolled_back",
        resource_type="project",
        resource_id=project_id,
        project_id=project_id,
        request_id=request_id,
        details={"from_version": current_version, "to_values_of": to_version, "changes": changes},
    )
    await _push_policy(db, project_id, stored, row, actor_user_id)
    await db.flush()
    return _snapshot(row)


async def effective_section(db: AsyncSession, project_id: UUID, section: str) -> dict[str, Any]:
    """One section as the Platform applies it now: stored values over the defaults."""
    row = await _row(db, project_id)
    return _section_values(row.values if row else {}, section)


def invite_ttl_hours(access: dict[str, Any], settings: Settings) -> int:
    """Invitation lifetime: the project's choice, never above the Platform ceiling."""
    return min(int(access["expiry_days"]) * 24, settings.project_invite_ttl_hours)


def email_domain_allowed(email: str, domains: list[str]) -> bool:
    """An empty list allows every domain; otherwise the domain must match one exactly.

    `example.com` does not allow `sub.example.com` or `evil-example.com`.
    """
    if not domains:
        return True
    return email.strip().rsplit("@", 1)[-1].lower() in domains
