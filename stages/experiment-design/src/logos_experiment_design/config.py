"""Run configuration: provider settings, science limits and the engine settings model."""

from logos_engine import TokenBudget, UsageMeter
from pydantic import BaseModel, ConfigDict, Field

from logos_experiment_design.contracts import Record

DEFAULT_STAGE_TOKENS = 2_000_000  # a RunConfig built outside an engine run


class RunConfig(Record):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, arbitrary_types_allowed=True)

    jev_max_calls: int = Field(default=24, gt=0)
    # The engine owns the stage budget (``ctx.budget``) and the usage meter; never part of the
    # config snapshot.
    budget: TokenBudget = Field(
        default_factory=lambda: TokenBudget(DEFAULT_STAGE_TOKENS, name="stage"), exclude=True
    )
    usage: UsageMeter = Field(default_factory=UsageMeter, exclude=True)
    max_refinements: int = Field(default=2, ge=0)
    task_max_turns: int = Field(default=12, gt=0)
    task_max_tokens: int = Field(default=120_000, gt=0)


class ExperimentDesignSettings(BaseModel):
    """Science settings the Platform sends with each run (admin API). The token cap is the
    engine's own ``stage_max_tokens``; per-model settings come from ``ModelConfig.extra``."""

    jev_max_calls: int = Field(default=RunConfig.model_fields["jev_max_calls"].default, gt=0)
    task_max_turns: int = Field(default=RunConfig.model_fields["task_max_turns"].default, gt=0)
    task_max_tokens: int = Field(default=RunConfig.model_fields["task_max_tokens"].default, gt=0)
    jev_model: str | None = None
    # An analysis plan is tried on a synthetic copy of the data before the plan is sealed; the
    # runner gets this many seconds.
    dry_run: bool = True
    dry_run_timeout_seconds: int = Field(default=600, gt=0)
    # A run with a data card ends with suggestions of public datasets (replication, a missing
    # construct, a larger sample); they never change the plan.
    suggest: bool = True
    suggest_per_source: int = Field(default=5, ge=1)  # hits asked of each repository
    suggest_max_shown: int = Field(default=5, ge=1)  # candidates kept in the search
    # largest public file a suggestion may offer
    suggest_max_bytes: int = Field(default=200_000_000, ge=1)
    # Measured reviewers: a critic (methodologist, skeptic, final_check) whose precision on the
    # seeded-flaw bench (``reviewer_precision``, copied from its report) is below its entry in
    # ``reviewer_min_precision`` has its MAJOR findings written as MINOR. Empty minimum = off.
    reviewer_min_precision: dict[str, float] = Field(default_factory=dict)
    reviewer_precision: dict[str, float] = Field(default_factory=dict)
