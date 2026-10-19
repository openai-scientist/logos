"""Platform behaviour settings the admin tunes (`platform_settings`), and engine setting merge.

Infrastructure (database URL, keys, URLs, ports) stays in the environment: `core/config.py`.
"""

import logging
from decimal import Decimal
from typing import Any, Self

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.research.models import EngineSettingsRow, PlatformSettingsRow

logger = logging.getLogger(__name__)
CACHE_KEY = "platform_settings"


class PlatformSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Ask the PI Critic for a stage_review at each stage end. Off: the PI decides the outcome alone.
    pi_critic_enabled: bool = False
    max_auto_revisions: int = Field(2, ge=0)
    max_iterations: int = Field(3, ge=1)
    run_default_budget_usd: Decimal = Field(Decimal("5"), gt=0)
    run_max_budget_usd: Decimal = Field(Decimal("20"), gt=0)
    # Off: runs never stop on USD cost, and engines get a nominal cap of 100x the maximum budget.
    run_budget_enforced: bool = False
    # Sent to the PI service with each consultation.
    oversight_llm_timeout_seconds: float = Field(180, gt=0)
    # Sent to OpenAlex as `mailto` by the PI literature search.
    oversight_contact_email: str | None = None

    @model_validator(mode="after")
    def validate_budgets(self) -> Self:
        if self.run_default_budget_usd > self.run_max_budget_usd:
            raise ValueError("run_default_budget_usd must not exceed run_max_budget_usd")
        return self


async def load_platform_settings(db: AsyncSession) -> PlatformSettings:
    """The saved settings over the defaults. Read once per session, so once per request."""
    cached = db.info.get(CACHE_KEY)
    if cached is None:
        row = await db.get(PlatformSettingsRow, 1)
        try:
            saved = row.values if row else {}
            # Keys a past release saved and this one dropped do not invalidate the row.
            cached = PlatformSettings.model_validate(
                {k: v for k, v in saved.items() if k in PlatformSettings.model_fields}
            )
        except ValidationError:
            # A row an older release wrote: fall back to the defaults rather than stop every run.
            logger.error("saved platform_settings are invalid; using the defaults")
            cached = PlatformSettings()
        db.info[CACHE_KEY] = cached
    return cached


async def save_platform_settings(db: AsyncSession, values: PlatformSettings, user_id) -> None:
    row = await db.get(PlatformSettingsRow, 1)
    if row is None:
        row = PlatformSettingsRow(id=1)
        db.add(row)
    row.values = values.model_dump(mode="json")
    row.updated_by_user_id = user_id
    await db.flush()
    db.info[CACHE_KEY] = values


def schema_defaults(schema: dict[str, Any]) -> dict[str, Any]:
    """The default of each top-level property of an engine's settings schema."""
    return {
        name: prop["default"]
        for name, prop in schema.get("properties", {}).items()
        if "default" in prop
    }


def validate_overrides(schema: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Raise 422 INVALID_SETTINGS when the overrides do not fit the engine's schema.

    The Platform does not know what a key means: unknown keys and bad values both fail here.
    """
    properties = schema.get("properties", {})
    unknown = sorted(set(overrides) - set(properties))
    errors = [f"unknown setting {name!r}" for name in unknown]
    checked = {k: v for k, v in overrides.items() if k in properties}
    validator = Draft202012Validator({**schema, "required": []})
    for error in validator.iter_errors(checked):
        where = ".".join(str(p) for p in error.absolute_path) or "settings"
        errors.append(f"{where}: {error.message}")
    if errors:
        raise APIError(422, "INVALID_SETTINGS", "; ".join(errors))


async def engine_overrides(db: AsyncSession, engine_key: str) -> dict[str, Any]:
    row = await db.get(EngineSettingsRow, engine_key)
    return dict(row.values) if row else {}


async def effective_engine_settings(
    db: AsyncSession, engine_key: str, schema: dict[str, Any]
) -> dict[str, Any]:
    """Defaults of the engine's schema, then the admin's overrides on top.

    An override the engine no longer declares is dropped, so it cannot fail the run."""
    known = schema.get("properties", {})
    saved = {k: v for k, v in (await engine_overrides(db, engine_key)).items() if k in known}
    return {**schema_defaults(schema), **saved}
