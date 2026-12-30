from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(default="", max_length=300, description="Why more is needed")


class TokenRequestItem(BaseModel):
    id: str
    status: Literal["open", "approved", "rejected"]
    requested_by_user_id: str
    requested_by: str = Field(description="The member's name, or their email without one")
    message: str | None
    created_at: datetime
    asked_at: datetime = Field(description="When it was last sent")
    decided_by_user_id: str | None
    decided_by: str | None
    decided_at: datetime | None
    reason: str | None = Field(description="Why it was turned down")
    token_limit: int | None = Field(
        description="The limit an approval set; null when the project now goes on past its limit"
    )


class TokenRequestDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: Literal["approve", "reject"]
    token_limit: int | None = Field(
        default=None, gt=0, le=1_000_000_000, description="With an approval: the new monthly limit"
    )
    reason: str = Field(default="", max_length=1000, description="Required to turn it down")


class UsageCoverage(BaseModel):
    status: Literal["complete", "partial", "unavailable"] = Field(
        description="complete: every token used from `from` to `as_of` is counted"
    )
    from_: datetime | None = Field(alias="from", serialization_alias="from")
    reason_code: Literal["PARTIAL_USAGE_COVERAGE", "USAGE_NOT_AVAILABLE"] | None

    model_config = {"populate_by_name": True}


class UsageTotals(BaseModel):
    tokens: int | None = Field(description="Input plus output tokens. Null when unavailable")
    input_tokens: int | None
    output_tokens: int | None


class UsageBudget(BaseModel):
    token_limit: int = Field(description="The project's limit, never above the ceiling")
    token_ceiling: int = Field(
        description="The most the limit can be; only a Platform Admin changes it"
    )
    remaining: int | None
    used_percent: float | None = Field(description="Not clamped at 100")
    warning_percent: int
    status: Literal["within_budget", "warning", "exceeded", "unknown"]
    at_limit: Literal["stop", "pause", "notify"]
    enforced: bool = Field(
        description="Whether the agents stop at the limit. With `notify` they go on past it, "
        "up to the ceiling"
    )
    reason_code: str | None


class ModelUsage(BaseModel):
    provider: str | None
    model_id: str = Field(description="`unknown` when the report did not say which model ran")
    display_name: str
    input_tokens: int
    output_tokens: int
    tokens: int


class MemberUsage(BaseModel):
    user_id: str | None = Field(
        description="Null for the tokens used before it was kept who used them"
    )
    display_name: str = Field(description="`Unknown` without a user")
    avatar_url: str | None
    input_tokens: int
    output_tokens: int
    tokens: int


class TokenAllowance(BaseModel):
    """The month's tokens against the project's limit, for every member."""

    month: str
    resets_at: datetime = Field(description="When the next month starts for the project")
    tokens_used: int | None = Field(description="Null when the month is not counted")
    token_limit: int
    token_ceiling: int = Field(
        description="The most the limit can be; only a Platform Admin changes it"
    )
    remaining: int | None
    used_percent: float | None = Field(description="Not clamped at 100")
    status: Literal["within_budget", "warning", "exceeded", "unknown"]
    stops: bool = Field(description="Whether the agents stop at the limit")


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
    by_member: list[MemberUsage] = Field(description="Who used the most comes first")
