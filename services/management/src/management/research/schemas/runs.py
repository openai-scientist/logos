from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from logos_contract import InteractionMode
from pydantic import BaseModel, ConfigDict, Field

from management.core.responses import ErrorResponse

RunStatus = Literal[
    "queued",
    "running",
    "paused",
    "awaiting_review",
    "completed",
    "budget_exceeded",
    "failed",
    "stopped",
]


RUN_ERRORS = {
    403: {"model": ErrorResponse, "description": "Project Manager or Researcher role is required"},
    404: {"model": ErrorResponse, "description": "The project or run was not found"},
    409: {"model": ErrorResponse, "description": "The project is archived or already has a run"},
    502: {"model": ErrorResponse, "description": "The engine could not be reached"},
    503: {"model": ErrorResponse, "description": "No research engine is configured on this server"},
}


class RunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str | None = Field(
        default=None,
        min_length=12,
        max_length=2000,
        description=(
            "Core research question or topic. Required without a dataset; with one it is "
            "optional and becomes the run's objective."
        ),
    )
    dataset_version_id: UUID | None = Field(
        default=None,
        description="A dataset version of this project. The run then uses the dataset pipeline.",
    )
    domains: list[str] = Field(
        default_factory=list,
        description="List of academic/scientific domains",
    )
    review_mode: Literal["light", "auto"] = Field(
        default="light",
        description="light requires the researcher at gates; auto proceeds autonomously",
    )
    interaction_mode: InteractionMode | None = Field(
        default=None,
        description="Pipeline interaction mode; overrides review_mode when engines are configured",
    )
    token_budget: int | None = Field(
        default=None,
        gt=0,
        description="Tokens (input + output) the run may spend. Defaults to the server's standard.",
    )


class CurrentStage(BaseModel):
    stage_run_id: str
    stage_key: str
    engine_key: str
    status: str
    phase: str | None = None
    step_key: str | None = None
    waiting_input: bool = False
    open_gate: dict[str, Any] | None = None
    tokens_used: int = 0


class Recovery(BaseModel):
    """Whether the Platform repairs the run by itself, or needs the researcher to act."""

    state: Literal["healing", "needs_you", "none"]
    reason: str
    attempt: int | None = None
    max_attempts: int | None = None
    next_try_at: datetime | None = None
    action: (
        Literal[
            "wait",
            "rerun",
            "raise_budget",
            "accept",
            "answer_gate",
            "redo",
            "endorse_charter",
            "answer_pi",
        ]
        | None
    ) = None
    advice: str | None = Field(
        default=None,
        description="One line on how a revised stage stands (display only); null if none applies.",
    )


class RunItem(BaseModel):
    id: str
    project_id: str
    label: str
    topic: str | None = None
    domains: list[str] = Field(default_factory=list)
    review_mode: str | None = None
    pipeline_key: str | None = None
    iteration: int = 1
    interaction_mode: str | None = None
    current_stage: CurrentStage | None = None
    last_seq: int = 0
    last_source_seq: int = 0
    dataset_id: str | None = None
    dataset_version_id: str | None = None
    dataset_version_number: int | None = None
    research_context_id: str | None = None
    research_context_version: int | None = None
    created_by_user_id: str
    status: RunStatus
    auto_review: bool
    token_budget: int
    tokens_used: int
    failure_message: str | None
    recovery: Recovery | None = None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    updated_at: datetime


class RunEventItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    seq: int
    run_id: str
    ts: datetime
    type: str
    stage_key: str | None = None
    stage_run_id: str | None = None
    step_key: str | None = None
    iteration: int = 1
    phase: str | None = None
    event_class: Literal["lifecycle", "activity", "platform"] = Field(
        default="lifecycle", alias="class"
    )
    summary: str | None = None
    refs: list[str] = Field(default_factory=list)
    actor: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class GateAnswer(BaseModel):
    option_id: str = Field(min_length=1, max_length=64)
    dropped: list[str] = Field(default_factory=list)
    # Held-back hypotheses the reviewer keeps despite their objection (hypotheses gate only).
    kept: list[str] = Field(default_factory=list)
    note: str | None = Field(default=None, max_length=2000)
