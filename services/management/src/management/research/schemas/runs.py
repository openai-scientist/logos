from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from logos_contract import IntentKind, InteractionMode, ResearchCase
from pydantic import BaseModel, ConfigDict, Field, field_validator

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


class IntentIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    kind: IntentKind = Field(
        description=(
            "test: check a claim you hold; compare: compare methods or groups; explain: find "
            "what explains an outcome; explore_dataset: find which questions a dataset can answer."
        )
    )
    text: str = Field(
        min_length=12,
        max_length=2000,
        description="What you will do with the result.",
    )


class ReferenceIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    citation: str = Field(
        min_length=3, max_length=500, description="A DOI, a URL or the title of a paper."
    )
    note: str = Field(default="", max_length=500, description="Why it matters to this run.")


class RunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    problem: str | None = Field(
        default=None,
        min_length=12,
        max_length=2000,
        description=(
            "The research problem. Required unless the intent is explore_dataset, where the "
            "dataset stage proposes it."
        ),
    )
    intent: IntentIn | None = Field(
        default=None,
        description="What the run is for. Required, except for a pipeline that starts from "
        "sample results, whose case comes with them.",
    )
    context: str = Field(
        default="", max_length=4000, description="Background the stages should know."
    )
    constraints: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Limits the stages must respect (each 1..500 characters).",
    )
    references: list[ReferenceIn] = Field(
        default_factory=list, max_length=30, description="Papers the researcher already knows."
    )
    dataset_version_id: UUID | None = Field(
        default=None,
        description="A dataset version of this project. The run then uses the dataset pipeline.",
    )
    validation_dataset_version_id: UUID | None = Field(
        default=None,
        description=(
            "A second dataset version of this project, another file than dataset_version_id. "
            "The dataset stage gets it as a validation source, so a candidate can be replicated "
            "on it. Needs dataset_version_id."
        ),
    )
    documentation_file_ids: list[UUID] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "PDF, Word (.docx), or UTF-8 text (.txt, .md, .rst, .tex, .json, .yaml) files of "
            "this project (POST /projects/{id}/files) that document the dataset, such as a "
            "codebook. The dataset stage reads them. Needs dataset_version_id."
        ),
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
    pipeline: str | None = Field(
        default=None,
        pattern=r"^[a-z][a-z0-9_]*$",
        description="The pipeline to run, by key. Unset: the dataset pipeline with a dataset, "
        "else the default one. A pipeline that starts from an experiment's results "
        "(writing_outline) takes the sample results where the server allows it.",
    )

    @field_validator("problem", mode="before")
    @classmethod
    def blank_problem_is_none(cls, value: Any) -> Any:
        """A form that leaves the problem empty sends "": that means no problem."""
        return None if isinstance(value, str) and not value.strip() else value


class Quality(BaseModel):
    """How much is still open on the accepted results of a run, or on one stage run. A count is
    null when a review it needs cannot be read: unknown is never reported as zero."""

    blocking: int | None = Field(description="Open blocking findings of the latest review.")
    major: int | None = Field(description="Open major findings of the latest review.")
    minor: int | None = Field(description="Open minor findings of the latest review.")
    obligations_open: int = Field(
        description="Obligations whose status is not controlled (open or unresolved)."
    )


class ConfigSnapshotItem(BaseModel):
    """The effective configuration a run was admitted with; it never changes afterwards."""

    id: str
    run_id: str
    versions: dict[str, int] = Field(
        description="Configuration version in force per scope (`platform`, `project`, and "
        "`engine:<key>` for each engine an administrator configured); 0 means the defaults."
    )
    values: dict[str, Any] = Field(
        description="`platform`: the Platform settings; `project`: the project's settings "
        "sections with the Platform ceilings applied; `engines`: each engine's administrator "
        "overrides, which the run's stages use."
    )
    capped: dict[str, Any] = Field(
        description="Project fields the Platform ceiling lowered, keyed `<section>.<field>`: "
        "`{set, ceiling}`."
    )
    digest: str = Field(description="sha256 of `values`.")
    created_at: datetime


class PiAdvice(BaseModel):
    """What the PI advises about a completed stage. It informs the researcher's accept; nothing
    waits for it and it selects nothing."""

    state: Literal["pending", "ready", "degraded"]
    text: str | None = Field(
        default=None,
        description="`Advice from the PI: ...` when ready; `PI advice not available (degraded)` "
        "when the PI failed or did not answer in time; null while pending.",
    )
    consultation_id: str | None = None
    action: Literal["accept", "send_back", "explore"] | None = Field(
        default=None, description="What the PI would do. The researcher decides."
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
    case_version: int | None = Field(
        default=None,
        description="The version of the research case this stage run started on; null while it "
        "has not started (it waits for the charter or for its scheduled time).",
    )
    pi_advice: PiAdvice | None = Field(
        default=None,
        description="The PI's advice on a completed stage, when the run has a PI. The "
        "researcher's accept is the only accept.",
    )


class Recovery(BaseModel):
    """Whether the Platform repairs the run by itself, or needs the researcher to act."""

    state: Literal["healing", "needs_you", "needs_intervention", "none"]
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


class RunOutcome(BaseModel):
    """What a run that ended without a result package still tells the researcher, in the run's
    language."""

    learned: list[str] = Field(
        description="What the finished stages produced: the question, the hypotheses, what the "
        "plan would compare and adjust for. No computed number of a result."
    )
    stopped: str = Field(description="Where and why the run stopped.")
    next_step: str = Field(description="What the researcher can do now.")


class RunItem(BaseModel):
    id: str
    project_id: str
    label: str
    title: str = Field(description="The research problem, or Explore dataset <name>.")
    case: ResearchCase = Field(description="The run's research case.")
    case_gaps: list[str] = Field(
        default_factory=list,
        description="Optional parts of the case left empty (context, constraints, references, "
        "domains). A hint only; it never blocks the run.",
    )
    quality: Quality | None = Field(
        default=None,
        description="Open findings and obligations of the accepted stages. Sent on single-run "
        "reads; null in the run list (it reads review files).",
    )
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
    outcome: RunOutcome | None = Field(
        default=None,
        description="Set on single-run reads of a run that failed, stopped, used up its budget "
        "or completed on a stage gap, with no result package; null otherwise and in the run list.",
    )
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
