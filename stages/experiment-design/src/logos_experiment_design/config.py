"""Run configuration: provider settings, science limits and the engine settings model."""

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from logos_experiment_design.budget import Budget
from logos_experiment_design.contracts import Record

if TYPE_CHECKING:
    from logos_contract import ModelConfig


class LLMConfig(Record):
    base_url: str
    model: str
    timeout_sec: float = Field(default=120, gt=0)
    max_retries: int = Field(default=4, ge=0)
    retry_base_delay: float = Field(default=2.0, ge=0)
    temperature: float = 0.2
    max_tokens: int = Field(default=4096, gt=0)


class RunConfig(Record):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, arbitrary_types_allowed=True)

    jev_max_calls: int = Field(default=24, gt=0)
    # The engine owns the count and the cap; never part of the config snapshot.
    budget: Budget = Field(default_factory=Budget, exclude=True)
    max_refinements: int = Field(default=2, ge=0)
    task_max_turns: int = Field(default=12, gt=0)
    task_max_tokens: int = Field(default=120_000, gt=0)


class ConfigError(ValueError):
    pass


class ExperimentDesignSettings(BaseModel):
    """Science settings the Platform sends with each run (admin API). The token cap is the
    engine's own ``llm_token_cap``; per-model settings come from ``ModelConfig.extra``."""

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


_MODEL_OVERRIDES = ("timeout_sec", "max_retries", "temperature", "max_tokens")


def llm_config_from(model: "ModelConfig", base: LLMConfig) -> LLMConfig:
    """Provider settings from a run request; the API key stays out of the returned config."""
    if model.provider != "openai_compatible" or not model.base_url:
        raise ConfigError("unsupported model provider")
    values = base.model_dump() | {"base_url": model.base_url, "model": model.model}
    values |= {name: model.extra[name] for name in _MODEL_OVERRIDES if name in model.extra}
    try:
        return LLMConfig.model_validate(values)
    except ValidationError as exc:
        fields = ", ".join(str(error["loc"][0]) for error in exc.errors())
        raise ConfigError(f"invalid model settings: {fields}") from None
