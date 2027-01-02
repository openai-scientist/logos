"""Platform behaviour settings the admin tunes (`platform_settings`).

Infrastructure (database URL, keys, URLs, ports) stays in the environment: `core/config.py`.
"""

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from management.billing.settings import BillingSettings
from management.configuration import store
from management.configuration.resolve import CHOSEN
from management.projects.token_ceiling import DEFAULT_CEILING, MOST_TOKENS

logger = logging.getLogger(__name__)
CACHE_KEY = "platform_settings"
FALLBACK_KEY = "platform_settings_fallback"
#: Settings a past release had and this one removed: a client that sends them back is accepted and
#: they are ignored. Any other unknown key is still refused.
REMOVED_KEYS = frozenset(
    {
        "signal_routes",
        "loop_no_change_rounds",
        "max_auto_revisions",
        "max_iterations",
        "max_rounds",
        "run_default_token_budget",
        "run_max_token_budget",
        "max_active_runs_per_user",
        "max_active_runs_total",
        "user_monthly_token_limit",
        "platform_monthly_token_limit",
        "release_share_max_days",
        "oversight_llm_timeout_seconds",
        "oversight_contact_email",
        "oversight_evalue_alpha",
        "oversight_pi_steps_by_kind",
        "oversight_pi_proposal_steps",
        "project_brief_chars",
        "project_lesson_min_runs",
        "max_active_runs_per_engine",
        "engine_run_retention_days",
        "sweep_engine_concurrency",
        "sweep_pass_seconds",
        "stage_finish_grace_seconds",
    }
)


class PlatformSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def ignore_removed(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in REMOVED_KEYS}
        return data

    # Who may sign up: an address on none of these domains gets no account and no code. Empty
    # means any domain. An existing user signs in whatever the list says.
    allowed_signup_domains: list[str] = []
    # The most tokens a project may use in a month, unless an administrator gave it its own
    # ceiling (``projects/token_ceiling.py`` reads this one).
    project_token_ceiling: int = Field(DEFAULT_CEILING, gt=0, le=MOST_TOKENS)
    # What a million tokens cost on average, in US dollars; 0 while nobody entered it. Only to
    # estimate the cost on the administrators' screens: it stops nothing.
    usd_per_million_tokens: float = Field(0, ge=0, le=1000)
    # The rate card: credits a million tokens (input + output) cost. Its version is the
    # Platform settings version in force when usage is recorded.
    credits_per_million_tokens: int = Field(1_000_000, ge=0)
    # What the plans give and cost (``billing/settings.py`` reads this one).
    billing: BillingSettings = BillingSettings()


async def load_platform_settings(db: AsyncSession) -> PlatformSettings:
    """The saved settings over the defaults. Read once per session, so once per request."""
    cached = db.info.get(CACHE_KEY)
    if cached is None:
        row = await store.head(db, "platform", "platform")
        try:
            saved = row.values if row else {}
            # Keys a past release saved and this one dropped do not invalidate the row.
            cached = PlatformSettings.model_validate(
                {k: v for k, v in saved.items() if k in PlatformSettings.model_fields}
            )
        except ValidationError:
            # A row an older release wrote: fall back to the defaults rather than stop all work.
            logger.error("saved platform_settings are invalid; using the defaults")
            cached = PlatformSettings()
            db.info[FALLBACK_KEY] = True
        db.info[CACHE_KEY] = cached
    return cached


async def platform_version(db: AsyncSession) -> int:
    """The published version in force; 0 while the Platform runs on the defaults."""
    row = await store.head(db, "platform", "platform")
    return row.version if row else 0


async def rate_card_version(db: AsyncSession) -> int:
    """The version a cost is valued under: that of the settings in force, or 0 when the saved
    row could not be read and the defaults (the rate of version 0) were used instead."""
    await load_platform_settings(db)
    return 0 if db.info.get(FALLBACK_KEY) else await platform_version(db)


async def save_platform_settings(db: AsyncSession, values: PlatformSettings, user_id) -> None:
    """Publish the next version. The admin's save is the whole object, so it builds on the
    version in force, and keeps what was chosen for the catalogue's settings; the admin
    route takes the Platform lock first."""
    row = await store.head(db, "platform", "platform")
    kept = {CHOSEN: row.values[CHOSEN]} if row and CHOSEN in row.values else {}
    await store.publish(
        db,
        "platform",
        "platform",
        {**values.model_dump(mode="json"), **kept},
        parent_version=row.version if row else 0,
        user_id=user_id,
    )
    await db.flush()
    db.info[CACHE_KEY] = values
    db.info.pop(FALLBACK_KEY, None)
