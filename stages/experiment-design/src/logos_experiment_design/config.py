"""Run configuration: provider settings, science limits and the engine settings model."""

from logos_engine import LLMConfig, TokenBudget, UsageMeter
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
    # When a specialist's projected prompt passes this many tokens, tool results older than its
    # last two turns leave the prompt (the agent can recall them by id). 0: never.
    context_clear_over: int = Field(default=0, ge=0)


class ExperimentDesignSettings(BaseModel):
    """Science settings the Platform sends with each run (admin API). The token cap is the
    engine's own ``stage_max_tokens``; per-model settings come from ``ModelConfig.extra``."""

    jev_max_calls: int = Field(default=RunConfig.model_fields["jev_max_calls"].default, gt=0)
    task_max_turns: int = Field(default=RunConfig.model_fields["task_max_turns"].default, gt=0)
    task_max_tokens: int = Field(default=RunConfig.model_fields["task_max_tokens"].default, gt=0)
    jev_model: str | None = None
    retry_base_delay: float = Field(
        default=LLMConfig.model_fields["retry_base_delay"].default, ge=0
    )
    # Off: the resource survey is one query-plan call and a fixed Hub search per query. On: a
    # tool-calling scout reads Hub and GitHub cards and refines its queries; a stop by limit or
    # error falls back to the survey chain.
    resource_scout: bool = False
    resource_scout_max: int = Field(default=25, gt=0)  # candidates the scout may return
    context_clear_over: int = Field(
        default=RunConfig.model_fields["context_clear_over"].default, ge=0
    )
    # An analysis plan is tried on a synthetic copy of the data before the plan is sealed; the
    # runner gets this many seconds.
    dry_run: bool = True
    dry_run_timeout_seconds: int = Field(default=600, gt=0)
