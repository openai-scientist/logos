"""Platform behaviour settings the admin tunes (`platform_settings`), and engine setting merge.

Infrastructure (database URL, keys, URLs, ports) stays in the environment: `core/config.py`.
"""

import logging
from typing import Annotated, Any, Self

from jsonschema import Draft202012Validator
from logos_contract import PI_STEPS_BY_KIND, ConsultationKind
from logos_contract.artifacts import SignalKind
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration import store
from management.core.errors import APIError

logger = logging.getLogger(__name__)
CACHE_KEY = "platform_settings"
FALLBACK_KEY = "platform_settings_fallback"


#: A route target that keeps the loop inside the stage that found the signal.
STAY = "stay"


class SignalRoute(BaseModel):
    """Where an open signal of one kind goes when its stage finishes, and what bounds the loop."""

    model_config = ConfigDict(extra="forbid")

    # The stage key the loop returns to, or `stay` for a loop inside the stage that found it. The
    # Platform sends a stage back only when the target is the stage that found the signal; any
    # other target is recorded here and left to the stage's own loop.
    stage: str
    # What the researcher may do about the signal in this loop (words shown with the signal).
    actions: list[str]
    # Send-backs this loop may make; the loop then ends and the gap is recorded.
    max_rounds: int = Field(3, ge=1)
    # Tokens the loop's own stage runs may spend; past it the loop ends and the gap is recorded.
    token_cap: int = Field(2_000_000, gt=0)


def default_signal_routes() -> dict[str, SignalRoute]:
    """The routing table: a dataset that does not fit returns to the dataset stage. Every other
    kind has one owner inside its stage, so it needs no route; a stored route for one changes
    nothing, because the stage that finds it is not the stage it names."""
    return {
        SignalKind.dataset_fitness.value: SignalRoute(
            stage="dataset",
            actions=["drop the column", "change the outcome", "accept with a reason"],
            token_cap=1_000_000,
        )
    }


class PlatformSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_auto_revisions: int = Field(2, ge=0)
    max_iterations: int = Field(3, ge=1)
    # Evidence rounds a run may use: a send-back out of a stage that published records starts one.
    max_rounds: int = Field(3, ge=1)
    # Tokens (input + output) a run may spend: the default for a new run and the most it may have.
    run_default_token_budget: int = Field(30_000_000, gt=0)
    run_max_token_budget: int = Field(60_000_000, gt=0)
    # Who may sign up: an address on none of these domains gets no account and no code. Empty
    # means any domain. An existing user signs in whatever the list says.
    allowed_signup_domains: list[str] = []
    # Runs in progress (not finished or stopped) one user may have, and the Platform may have.
    max_active_runs_per_user: int = Field(2, ge=1)
    max_active_runs_total: int = Field(10, ge=1)
    # Tokens (input + output) the ledger may hold in a calendar month (UTC) for one user's runs
    # and for the whole Platform. Four default runs per user.
    user_monthly_token_limit: int = Field(120_000_000, gt=0)
    platform_monthly_token_limit: int = Field(1_000_000_000, gt=0)
    # The rate card: credits a million tokens (input + output) cost. Its version is the
    # Platform settings version in force when usage is recorded.
    credits_per_million_tokens: int = Field(1_000_000, ge=0)
    # Days a share of an approved release may last at most: a share outlives no project forever.
    release_share_max_days: int = Field(90, ge=1, le=3650)
    # Sent to the PI service with each consultation.
    oversight_llm_timeout_seconds: float = Field(180, gt=0)
    # Sent to OpenAlex as `mailto` by the PI literature search.
    oversight_contact_email: str | None = None
    # The level of the PI's e-value ledger: a claim is promoted when its product reaches 1 / alpha.
    oversight_evalue_alpha: float = Field(0.05, gt=0, lt=1)
    # Model calls the PI may make per consultation kind; a kind left out takes its default. A
    # stage outcome only accepts, so it answers in one call.
    oversight_pi_steps_by_kind: dict[ConsultationKind, Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: dict(PI_STEPS_BY_KIND)
    )
    # Model calls of a stage outcome that must first propose the next step (a choice the PI owns).
    oversight_pi_proposal_steps: int = Field(24, ge=2)
    # Characters of the project brief a stage reads; code cuts the oldest detail first and says so.
    project_brief_chars: int = Field(6000, ge=500)
    # Stage runs in which a review finding kind recurs before the brief lists it as a lesson.
    project_lesson_min_runs: int = Field(3, ge=2)
    # Stages of one engine that run at once; a stage past this stays PENDING until a slot opens.
    # A stage at a researcher gate holds no slot.
    max_active_runs_per_engine: int = Field(3, ge=1)
    # Days after a research run ends before its engines delete their copy of each stage run
    # (inputs, step outputs, logs). The Platform keeps the record and the published artifacts.
    engine_run_retention_days: int = Field(90, ge=1)
    # The watchdog sweep asks at most this many stage runs of one engine at a time, and ends a
    # pass after this many seconds; what it did not reach waits for the next pass.
    sweep_engine_concurrency: int = Field(5, ge=1)
    sweep_pass_seconds: int = Field(60, ge=1)
    # Seconds a stage over its time limit has to end on its best output after the engine is asked;
    # past that the Platform fails it with STAGE_TIME_LIMIT and cancels the engine run.
    stage_finish_grace_seconds: int = Field(300, ge=1)
    # Where each kind of open signal goes when its stage finishes (see `SignalRoute`). Keyed by
    # signal kind. The caps are starting values until calibration.
    signal_routes: dict[str, SignalRoute] = Field(default_factory=default_signal_routes)
    # A signal loop ends when this many rounds in a row leave the open signals unchanged. A starting
    # value until calibration.
    loop_no_change_rounds: int = Field(2, ge=1)

    @model_validator(mode="after")
    def validate_budgets(self) -> Self:
        if self.run_default_token_budget > self.run_max_token_budget:
            raise ValueError("run_default_token_budget must not exceed run_max_token_budget")
        return self

    @model_validator(mode="after")
    def validate_signal_routes(self) -> Self:
        unknown = sorted(set(self.signal_routes) - {kind.value for kind in SignalKind})
        if unknown:
            raise ValueError(f"signal_routes names no signal kind: {', '.join(unknown)}")
        return self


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
            # A row an older release wrote: fall back to the defaults rather than stop every run.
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
    version in force; the admin route takes the Platform lock first."""
    await store.publish(
        db,
        "platform",
        "platform",
        values.model_dump(mode="json"),
        parent_version=await platform_version(db),
        user_id=user_id,
    )
    await db.flush()
    db.info[CACHE_KEY] = values
    db.info.pop(FALLBACK_KEY, None)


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
    row = await store.head(db, "engine", engine_key)
    return dict(row.values) if row else {}


async def save_engine_overrides(
    db: AsyncSession, engine_key: str, overrides: dict[str, Any], user_id
) -> None:
    """Publish the engine's overrides as its next version; an empty dict resets it."""
    row = await store.head(db, "engine", engine_key)
    await store.publish(
        db,
        "engine",
        engine_key,
        overrides,
        parent_version=row.version if row else 0,
        user_id=user_id,
    )
    await db.flush()


def drop_stale_overrides(
    engine_key: str, overrides: dict[str, Any], schema: dict[str, Any]
) -> dict[str, Any]:
    """The overrides the engine's schema still declares. A key a past release saved and the
    engine no longer declares is dropped with a log line, so it cannot fail a run or show up."""
    known = schema.get("properties", {})
    stale = sorted(set(overrides) - set(known))
    if stale:
        logger.warning(
            "dropping stale %s settings the engine no longer declares: %s", engine_key, stale
        )
    return {k: v for k, v in overrides.items() if k in known}


async def effective_engine_settings(
    db: AsyncSession,
    engine_key: str,
    schema: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Defaults of the engine's schema, then the admin's overrides on top: ``overrides`` when
    given (a run's admission snapshot), else those in force.

    An override the engine no longer declares is dropped, so it cannot fail the run."""
    if overrides is None:
        overrides = await engine_overrides(db, engine_key)
    saved = drop_stale_overrides(engine_key, overrides, schema)
    return {**schema_defaults(schema), **saved}
