from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class UsageCoverage(BaseModel):
    status: Literal["complete", "partial", "unavailable"] = Field(
        description="complete: every token used from `from` to `as_of` is counted"
    )
    from_: datetime | None = Field(alias="from", serialization_alias="from")
    reason_code: Literal["PARTIAL_USAGE_COVERAGE", "USAGE_NOT_AVAILABLE"] | None

    model_config = {"populate_by_name": True}


class UsageTotals(BaseModel):
    tokens: int | None = Field(description="Input plus output tokens. Null when unavailable")
    run_count: int | None
    average_tokens_per_run: int | None = Field(description="Null when no run used anything")
    input_tokens: int | None
    output_tokens: int | None


class UsageBudget(BaseModel):
    capped: bool
    token_limit: int | None
    remaining: int | None
    used_percent: float | None = Field(description="Not clamped at 100")
    warning_percent: int
    status: Literal["within_budget", "warning", "exceeded", "uncapped", "unknown"]
    at_limit: Literal["stop", "pause", "notify"]
    enforced: bool
    reason_code: str | None


class ModelUsage(BaseModel):
    provider: str | None
    model_id: str = Field(description="`unknown` when the engine did not say which model ran")
    display_name: str
    run_count: int
    input_tokens: int
    output_tokens: int
    tokens: int


class SpendingUsage(BaseModel):
    project_id: str
    month: str
    timezone: str
    unit: Literal["tokens"] = "tokens"
    start_at: datetime
    end_at: datetime
    as_of: datetime
    coverage: UsageCoverage
    totals: UsageTotals
    budget: UsageBudget | None = Field(description="Only for the current month")
    by_model: list[ModelUsage]
