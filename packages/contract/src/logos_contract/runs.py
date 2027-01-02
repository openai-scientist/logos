from datetime import datetime
from typing import Any, Literal, Self

from pydantic import ConfigDict, Field, SecretStr, field_validator, model_validator

from .actions import PermissionPolicy
from .base import (
    ContractModel,
    GateKind,
    InteractionMode,
    PauseReason,
    Phase,
    is_compatible,
    parse_schema_id,
)
from .disclosure import DEFAULT_MIN_CELL
from .language import DEFAULT_LANGUAGE, Language
from .review import Finding, GateSelection, PipelineFeedback, ResearchProfile
from .tree import ChosenFinding


class ModelConfig(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    provider: Literal["openai_compatible"]
    base_url: str | None = None
    model: str = Field(min_length=1)
    api_key: SecretStr | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def identity(self) -> tuple[str, str]:
        return self.provider, self.model


class Models(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    stage: ModelConfig
    review: ModelConfig
    vision: ModelConfig | None = None

    @model_validator(mode="after")
    def validate_models(self) -> Self:
        if self.stage.identity == self.review.identity:
            raise ValueError("review model must differ from stage model")
        return self


class ArtifactRef(ContractModel):
    artifact_id: str
    schema_id: str = Field(alias="schema")
    version: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    download_url: str
    primary: bool = False

    @field_validator("schema_id")
    @classmethod
    def validate_schema(cls, value: str) -> str:
        parse_schema_id(value)
        return value


class Decisions(ContractModel):
    selection: dict[str, list[str]] = Field(default_factory=dict)
    note: str | None = None
    actor: Literal["user", "system"]
    decided_by: str | None = None


class PriorUnseal(ContractModel):
    """Earlier runs on the same data that already unsealed a result for a claim: the owner's own
    runs (listed by id) and the runs of other owners (a count only). Never an estimate, a verdict
    or an interval. An empty ``claim_key`` counts runs whose locked plan could not be read."""

    claim_key: str
    claim_scope: str
    # The ids of the owner's own runs. Runs of other owners never appear here.
    run_ids: list[str] = Field(default_factory=list)
    # Every earlier unsealing run, the owner's own and other owners' together.
    count: int = Field(ge=1)
    # How many of ``count`` belong to other owners: a count, never an id, an owner or a result.
    other_owner_count: int = Field(0, ge=0)
    # The content hash (`logos_contract.data_content`) of the current run's dataset file, when it
    # has one: earlier runs match by file sha256 or by this hash, so a file saved again with the
    # same data still counts. Left out when the format has no content hash.
    content_sha256: str | None = None


class EarlierResult(ContractModel):
    """One claim an earlier run of the same owner tested on the same data, with what its unsealed
    result found, for the stage that chooses what to study next. Only a run whose envelope was
    unsealed is told, and only a run of the viewing run's owner: other owners' runs stay counts
    in ``prior_unseals``. The numbers are the earlier run's computed result, copied; the
    verdict fields are None when no report of that run holds a result."""

    run_id: str
    hypothesis_id: str
    claim_key: str
    exposure: list[str] = Field(default_factory=list)
    outcome: list[str] = Field(default_factory=list)
    claim_scope: str = ""
    #: The row filters of the locked program: who the claim spoke for.
    population: list[dict[str, Any]] = Field(default_factory=list)
    statement: str | None = None
    #: The statistical verdict and the claim assessment, as the execution report gave them.
    verdict: str | None = None
    assessment: str | None = None
    #: Why the claim was assessed as it was: the codes and the reason the report gave. An
    #: assessment of ``invalid`` or ``inconclusive`` withholds the claim.
    assessment_codes: list[str] = Field(default_factory=list)
    assessment_reason: str | None = None
    #: The covariates of the main design the estimate was computed with (empty: unadjusted).
    covariates: list[str] = Field(default_factory=list)
    metric: str | None = None
    estimate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    #: The headline the report gave: what the result shows, then the strongest reason to
    #: distrust it.
    headline: str | None = None
    #: The next step the result named (``NextStepKind``) and its note.
    next_step: str | None = None
    next_step_note: str | None = None
    #: True when its confirmation rows are the rows the viewing run's split holds (the same split
    #: digest), False when they differ, None when either split is unknown.
    same_rows: bool | None = None
    unsealed_at: datetime | None = None


class ExplorationNoteInput(ContractModel):
    """One answered question a researcher asked of the exploration rows of the run, for the stage
    that chooses what to study. Every number in it is exploratory: ``split_digest`` names the split
    whose exploration rows the explorer read."""

    question: str
    code: str | None = None
    columns: list[str] = Field(default_factory=list)
    #: At most 20 rows of the answer.
    rows: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    split_digest: str


class OpenRequestInput(ContractModel):
    """One request or risk the researcher's earlier stage left open for the stage that starts: its
    full text (never cut) and its identity. ``params.guidance`` carries only a pointer to it."""

    request_id: str = Field(min_length=1)
    source_stage_key: str
    target_stage_key: str
    finding_id: str | None = None
    text: str = Field(min_length=1)
    status: Literal["open", "unresolved"] = "open"


#: What an engine accepts of ``params.guidance``: at most this many lines of at most this many
#: characters. A longer text travels in ``Inputs.open_requests``.
GUIDANCE_MAX_LINES, GUIDANCE_MAX_CHARS = 20, 500


def validate_guidance(lines: list[str]) -> list[str]:
    """The guidance lines when they fit what an engine reads, else a ``ValueError``: the Platform
    calls it before it sends the inputs, so a bad shape fails there, never inside a stage."""
    if len(lines) > GUIDANCE_MAX_LINES or any(
        not isinstance(line, str) or len(line) > GUIDANCE_MAX_CHARS for line in lines
    ):
        raise ValueError(
            f"params.guidance must be at most {GUIDANCE_MAX_LINES} strings of at most "
            f"{GUIDANCE_MAX_CHARS} characters"
        )
    return lines


class StageModelUse(ContractModel):
    """The model one role of one stage ran on. Provider and model id only: never a key, a gateway
    address or any other setting."""

    stage_key: str = Field(min_length=1)
    role: str = Field(min_length=1)
    provider: str
    model: str = Field(min_length=1)


class Inputs(ContractModel):
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    decisions: Decisions | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    feedback: list[PipelineFeedback] = Field(default_factory=list)
    prior_engine_run_id: str | None = None
    history: list[ArtifactRef] = Field(default_factory=list)
    # True: revise the accepted artifact of ``prior_engine_run_id`` with ``feedback``; the engine
    # reruns only its revise entry step and the steps after it.
    revision: bool = False
    # Absent or empty on a first run. A label only: no stage refuses, grades or judges by it.
    prior_unseals: list[PriorUnseal] = Field(default_factory=list)
    # The models of the run's stages, filled for the execution stage so its package names them.
    stage_models: list[StageModelUse] = Field(default_factory=list)
    # Filled for the hypothesis stage: the claims the owner's earlier unsealed runs on the same
    # data tested, with their results. Absent or empty on a first run.
    earlier_results: list[EarlierResult] = Field(default_factory=list)
    # Filled for the hypothesis stage: the answered exploration notes of the run. Empty when the
    # researcher asked none.
    exploration_notes: list[ExplorationNoteInput] = Field(default_factory=list)
    # Filled for every stage the research lead is active at: the requests and risks an earlier
    # stage left open for this one, each with its full text. Empty on a first stage.
    open_requests: list[OpenRequestInput] = Field(default_factory=list)
    # Filled for the stage that follows an exploration round: the nodes the search chose, to be
    # locked and tested on rows no try has touched. Empty otherwise.
    chosen_findings: list[ChosenFinding] = Field(default_factory=list)

    def earlier_runs(self, claim_key: str) -> PriorUnseal | None:
        """The earlier unsealing runs of one claim key, over every scope; None when there is none.
        The key ``""`` selects the runs whose claim could not be read."""
        found = [p for p in self.prior_unseals if p.claim_key == claim_key]
        if not found:
            return None
        run_ids = sorted({run_id for p in found for run_id in p.run_ids})
        # A run of another owner has no id here, so its scopes cannot be merged exactly: the
        # largest count of one scope is the least that is certain.
        others = max(p.other_owner_count for p in found)
        return PriorUnseal(
            claim_key=claim_key,
            claim_scope="",
            run_ids=run_ids,
            count=len(run_ids) + others,
            other_owner_count=others,
        )


class ReviewPolicy(ContractModel):
    max_auto_revisions: int = Field(2, ge=0)


class RunCreateRequest(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    contract_version: str
    platform_run_id: str
    stage_run_id: str
    stage_key: str
    iteration: int = Field(1, ge=1)
    #: The evidence round; a send-back from a stage that published evidence starts a new one.
    round: int = Field(1, ge=1)
    interaction_mode: InteractionMode
    profile: ResearchProfile = Field(default_factory=ResearchProfile)
    review_policy: ReviewPolicy = Field(default_factory=ReviewPolicy)
    inputs: Inputs = Field(default_factory=Inputs)
    models: Models
    integrations: dict[str, SecretStr] = Field(default_factory=dict)
    #: Tokens the run still has when this stage run starts (input + output).
    token_budget: int = Field(gt=0)
    callback_url: str
    settings: dict[str, Any] = Field(default_factory=dict)
    #: The one smallest number of rows a released count or a statistic may rest on. The engine
    #: applies it to every stage that reads the table, whatever the stage settings hold.
    min_cell: int = Field(DEFAULT_MIN_CELL, ge=1)
    #: Absent: the engine derives the permission levels from ``interaction_mode``.
    permission_policy: PermissionPolicy | None = None
    #: The language the researcher reads and writes (the project's ``general.language``). What the
    #: code reads back (tool arguments, record fields, search terms) stays English in every case.
    language: Language = DEFAULT_LANGUAGE

    @field_validator("contract_version")
    @classmethod
    def validate_version(cls, value: str) -> str:
        if not is_compatible(value):
            raise ValueError("incompatible contract_version")
        return value

    def to_wire(self) -> dict[str, Any]:
        """Reveal credentials only for an outgoing engine HTTP request."""
        data = self.model_dump(mode="json", by_alias=True)
        for role in ("stage", "review", "vision"):
            config = getattr(self.models, role)
            if config is not None:
                key = config.api_key
                data["models"][role]["api_key"] = key.get_secret_value() if key else None
        data["integrations"] = {
            name: key.get_secret_value() for name, key in self.integrations.items()
        }
        return data


class RunResumeRequest(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    models: Models | None = None
    integrations: dict[str, SecretStr] | None = None
    #: A raised budget: the tokens the run still has now. Absent keeps the earlier limit.
    token_budget: int | None = Field(None, gt=0)

    def to_wire(self) -> dict[str, Any]:
        """Reveal credentials only for an outgoing engine HTTP request."""
        data = self.model_dump(mode="json", by_alias=True, exclude_none=True)
        if self.models is not None:
            for role in ("stage", "review", "vision"):
                config = getattr(self.models, role)
                if config is not None:
                    key = config.api_key
                    data["models"][role]["api_key"] = key.get_secret_value() if key else None
        if self.integrations is not None:
            data["integrations"] = {
                name: key.get_secret_value() for name, key in self.integrations.items()
            }
        return data


class RunFinishRequest(ContractModel):
    """Ask a running stage to end on the best output it has. ``gap`` is the text the Platform
    wants recorded in the gaps of the published output."""

    model_config = ConfigDict(extra="forbid")
    gap: str = Field(min_length=1)


class RunCreateResponse(ContractModel):
    engine_run_id: str
    phase: Phase
    created: bool


class OptionFact(ContractModel):
    """One code-computed fact about a gate option, with the source it comes from."""

    name: str
    value: str | float | int | None = None
    unit: str = ""
    ref: str = ""  # a card, a column or a record the value comes from


class GateOption(ContractModel):
    option_id: str
    label: str
    description: str = ""  # what happens if the researcher picks this option
    facts: list[OptionFact] = Field(default_factory=list)  # computed by code, never by a model
    source_refs: list[str] = Field(default_factory=list)
    strategy: str = ""  # how the option was built, when options come from different strategies


class Gate(ContractModel):
    gate_id: str
    kind: GateKind
    step_key: str | None
    header: str = ""  # a short topic label for the question, at most 12 characters
    prompt: str
    options: list[GateOption] = Field(default_factory=list)
    default_option_id: str | None = None
    artifact_ids: list[str] = Field(default_factory=list)
    selection: GateSelection | None = None
    opened_at: datetime
    #: What the question carries as data beside its words, for a client to read without parsing
    #: the prompt: at the lock of a plan, ``{"records": [...]}``, one decision record per entry
    #: (id, kind, subject, value, by, status, reason), so a reply can name a record by its id.
    data: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A stable name for what the question decides (for example ``lock_claims``), set by an engine
    #: for a decision that belongs to the researcher; a client or the Platform may read it instead
    #: of matching words. Absent when the engine names none.
    action: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_gate(self) -> Self:
        if self.kind == GateKind.question:
            ids = [option.option_id for option in self.options]
            if not 2 <= len(ids) <= 4 or self.default_option_id not in ids:
                raise ValueError("question requires 2–4 options and a default in those options")
        elif self.options or not self.artifact_ids:
            raise ValueError("artifact_review requires artifact_ids and no options")
        return self


class GateAnswer(ContractModel):
    action: Literal["answer", "approve", "comment"]
    option_id: str | None = None
    text: str | None = None
    findings: list[Finding] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    actor: Literal["user", "system"]
    decided_by: str | None = None

    @model_validator(mode="after")
    def validate_answer(self) -> Self:
        if self.action == "answer":
            if not self.option_id or self.findings:
                raise ValueError("answer requires option_id and no findings")
        elif self.action == "approve":
            if self.option_id is not None or self.findings:
                raise ValueError("approve forbids option_id and findings")
        elif (
            self.option_id is not None
            or self.params
            or not (self.findings or (self.text and self.text.strip()))
            or any(f.author != "researcher" for f in self.findings)
        ):
            raise ValueError(
                "comment requires researcher findings or text and forbids option_id/params"
            )
        return self


class FailureInfo(ContractModel):
    code: str
    message: str


class RunState(ContractModel):
    engine_run_id: str
    stage_run_id: str
    phase: Phase
    step_key: str | None
    waiting_input: bool
    open_gate: Gate | None
    last_source_seq: int = Field(0, ge=0)
    failure: FailureInfo | None = None
    pause_reason: PauseReason | None = None

    @model_validator(mode="after")
    def validate_failure(self) -> Self:
        if (self.phase == Phase.failed) != (self.failure is not None):
            raise ValueError("failure is required exactly when phase is failed")
        return self
