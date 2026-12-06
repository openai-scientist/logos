"""Wire models between the Platform and the PI service (the AI Principal Investigator)."""

import re
from collections.abc import Iterable
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from .artifacts.evidence import Grade
from .base import ContractModel, InteractionMode, is_compatible
from .case import Charter, ResearchCase
from .events import TokenUsage
from .handoff import NextStepKind
from .review import Finding, ResearchProfile
from .runs import ArtifactRef, FailureInfo, Gate, ModelConfig

PI_CHARTER = "pi.charter/v1"
PI_REPORT = "pi.report/v1"

#: A note is at most this many characters, tokens included.
NOTE_MAX_CHARS = 600
_NOTE_TOKEN = re.compile(r"\{\{(record|claim):([^}]*)\}\}")
_DIGIT = re.compile(r"\d")


def note_refusal(text: str, records: Iterable[str], claims: Iterable[str]) -> str | None:
    """Why a model's note is refused, or None. A note is not empty, is at most ``NOTE_MAX_CHARS``
    characters, holds no digit outside a ``{{record:<id>}}`` or ``{{claim:<claim key>}}`` token,
    and every token names a known record id or claim key."""
    if not text.strip():
        return "the note is empty"
    if len(text) > NOTE_MAX_CHARS:
        return f"the note has {len(text)} characters; the most is {NOTE_MAX_CHARS}"
    if _DIGIT.search(_NOTE_TOKEN.sub(" ", text)):
        return "the note holds a digit outside a reference: numbers come from code, not from a note"
    known = {"record": set(records), "claim": set(claims)}
    unresolved = sorted(
        {f"{kind}:{name}" for kind, name in _NOTE_TOKEN.findall(text) if name not in known[kind]}
    )
    if unresolved:
        return "the note refers to records or claims that do not exist: " + ", ".join(unresolved)
    return None


class ConsultationKind(StrEnum):
    charter = "charter"
    stage_outcome = "stage_outcome"
    failure = "failure"
    close = "close"


#: The default of `OversightSettings.pi_steps_by_kind`. The charter writes the charter, a failure
#: chooses between a rerun and a stop, and the close ranks the next research list: each owns a
#: choice and keeps its loop. A stage outcome answers in one call from a briefing that holds
#: what it needs.
PI_STEPS_BY_KIND: dict[ConsultationKind, int] = {
    ConsultationKind.charter: 24,
    ConsultationKind.stage_outcome: 1,
    ConsultationKind.failure: 24,
    ConsultationKind.close: 24,
}


class Authority(StrEnum):
    """`decide`: the Platform applies the PI decision. `advise`: a researcher decides."""

    decide = "decide"
    advise = "advise"


class EscalationReason(StrEnum):
    integrity = "integrity"
    charter_conflict = "charter_conflict"
    low_confidence = "low_confidence"
    out_of_scope = "out_of_scope"
    cannot_decide = "cannot_decide"


class PIAction(StrEnum):
    charter = "charter"
    answer = "answer"
    approve = "approve"
    comment = "comment"
    accept = "accept"
    send_back = "send_back"
    stop = "stop"
    rerun = "rerun"
    report = "report"
    #: Ask the explorer a question about the exploration rows, then be asked again.
    explore = "explore"


class PipelineStageView(ContractModel):
    stage_key: str
    engine: str
    status: str | None = None
    #: The research case version the stage's latest run started on; None when it has not run.
    case_version: int | None = None
    loop_back_to: list[str] = Field(default_factory=list)


class BudgetView(ContractModel):
    limit_tokens: int = Field(ge=0)
    spent_tokens: int = Field(0, ge=0)


class Situation(ContractModel):
    stage_key: str | None = None
    stage_run_id: str | None = None
    iteration: int = Field(1, ge=1)
    max_iterations: int = Field(ge=1)
    pipeline: list[PipelineStageView] = Field(min_length=1)
    budget: BudgetView
    #: For kind `failure`: why the stage run failed.
    failure: FailureInfo | None = None


class AllowedAction(ContractModel):
    """One action the PI may take. Constraints apply only to the action they name."""

    action: PIAction
    option_ids: list[str] = Field(default_factory=list)
    selection_key: str | None = None
    targets: list[str] = Field(default_factory=list)


class ConsultArtifact(ArtifactRef):
    role: Literal["primary", "review", "recommendation", "input", "history", "other"]
    stage_key: str | None = None
    #: The stage run that produced it; compare with ``Situation.stage_run_id`` to tell the
    #: current attempt from earlier ones.
    stage_run_id: str | None = None
    size_bytes: int | None = Field(None, ge=0)


class ExplorationDigest(ContractModel):
    """One exploration note of the run: a question over the exploration rows and its answer.
    Confirmation and reserve rows never appear in it."""

    question: str
    status: Literal["ok", "error"]
    columns: list[str] = Field(default_factory=list)
    row_count: int | None = Field(None, ge=0)
    #: The first rows of the answer, at most ``EXPLORATION_DIGEST_ROWS``.
    rows: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None


#: Rows of an exploration answer the PI request carries.
EXPLORATION_DIGEST_ROWS = 20


class NotebookEntry(ContractModel):
    kind: Literal[
        "decision",
        "lesson",
        "risk",
        "observation",
        "question",
        "directive",
        "override",
        "brief",
        "critique",
    ]
    text: str = Field(min_length=1)
    actor: Literal["pi", "user"]
    stage_key: str | None = None
    at: datetime
    #: ``pi_notes.id``.
    entry_id: str | None = None


class Obligation(ContractModel):
    """A known risk carried to the stage that must control it."""

    obligation_id: str
    source_stage_key: str
    item_id: str | None = None
    finding_id: str | None = None
    text: str
    target_stage_key: str
    status: Literal["open", "controlled", "unresolved"] = "open"
    #: Set with ``controlled``.
    locator: str | None = None
    #: Set with ``unresolved``.
    note: str | None = None
    #: The consultation id that set the status.
    checked_by: str | None = None


class ObligationCheck(ContractModel):
    """The PI's reading of one obligation against the artifacts of the stage it targets."""

    obligation_id: str
    status: Literal["controlled", "unresolved"]
    #: Where in the stage's artifacts the risk is controlled; required with ``controlled``.
    locator: str | None = None
    #: Why it is not controlled and what the reader must know; required with ``unresolved``.
    note: str | None = None

    @model_validator(mode="after")
    def validate_check(self) -> Self:
        if self.status == "controlled" and not (self.locator or "").strip():
            raise ValueError("controlled requires locator")
        if self.status == "unresolved" and not (self.note or "").strip():
            raise ValueError("unresolved requires note")
        return self


class DirectiveApplied(ContractModel):
    entry_id: str
    how: str


class PIModels(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    lead: ModelConfig


class ResearchProposal(ContractModel):
    """One proposed next research question, built by code at the run close from a main verdict's
    next step, an exploration candidate or a signal the run left unresolved. The PI may reorder
    the list and give each item one reason line; it adds and removes none. The researcher picks:
    a proposal is never the researcher's question."""

    proposal_id: str
    text: str
    #: What code built it from: ``claim <claim key>``, ``candidate <id>`` or ``signal <id>``.
    source: str
    #: The PI's one reason line; empty until the PI ranks the list.
    reason: str = ""


class OversightSettings(ContractModel):
    """Per-request tuning the Platform sends; the service keeps no copy in its environment."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    llm_timeout_seconds: float = Field(180.0, gt=0)
    #: Sent to OpenAlex as ``mailto`` so lookups use its polite pool.
    contact_email: str | None = None
    #: The level of the e-value ledger: a claim is promoted when its product reaches 1 / alpha.
    evalue_alpha: float = Field(0.05, gt=0, lt=1)
    #: Model calls the PI may make per consultation kind. A kind with one action and no choice
    #: of its own (a stage outcome) answers in one call from a briefing that holds what it needs.
    #: A kind left out takes its default.
    pi_steps_by_kind: dict[ConsultationKind, Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: dict(PI_STEPS_BY_KIND)
    )
    #: Model calls of a stage outcome that must propose the next step: the proposal is a choice
    #: the PI owns, made with its own tool before the decision.
    pi_proposal_steps: int = Field(24, ge=2)

    @field_validator("pi_steps_by_kind")
    @classmethod
    def every_kind(cls, value: dict[ConsultationKind, int]) -> dict[ConsultationKind, int]:
        return {**PI_STEPS_BY_KIND, **value}


class ConsultationRequest(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    contract_version: str
    consultation_id: str
    platform_run_id: str
    kind: ConsultationKind
    interaction_mode: InteractionMode
    authority: Authority
    #: The run's research case; the PI's charter is ``case.charter``.
    case: ResearchCase
    profile: ResearchProfile = Field(default_factory=ResearchProfile)
    situation: Situation
    gate: Gate | None = None
    allowed: list[AllowedAction] = Field(default_factory=list)
    artifacts: list[ConsultArtifact] = Field(default_factory=list)
    notebook: list[NotebookEntry] = Field(default_factory=list)
    obligations: list[Obligation] = Field(default_factory=list)
    #: The run's exploration notes, oldest first.
    explorations: list[ExplorationDigest] = Field(default_factory=list)
    #: For kind `close`: the next research list code built, in code order, for the PI to rank.
    next_research: list[ResearchProposal] = Field(default_factory=list)
    models: PIModels
    settings: OversightSettings = Field(default_factory=OversightSettings)
    #: Tokens the run still has for this consultation (input + output).
    token_budget: int = Field(gt=0)
    callback_url: str

    @field_validator("contract_version")
    @classmethod
    def validate_version(cls, value: str) -> str:
        if not is_compatible(value):
            raise ValueError("incompatible contract_version")
        return value

    @model_validator(mode="after")
    def validate_request(self) -> Self:
        if self.kind != ConsultationKind.charter and self.case.charter is None:
            raise ValueError("every kind except charter requires the charter")
        return self

    @property
    def charter(self) -> Charter | None:
        return self.case.charter

    def to_wire(self) -> dict[str, Any]:
        """Reveal credentials only for an outgoing PI HTTP request."""
        data = self.model_dump(mode="json", by_alias=True)
        key = self.models.lead.api_key
        data["models"]["lead"]["api_key"] = key.get_secret_value() if key else None
        return data


class ConsultationAccepted(ContractModel):
    consultation_id: str
    created: bool


class PIDecision(ContractModel):
    action: PIAction
    option_id: str | None = None
    note: str | None = None
    findings: list[Finding] = Field(default_factory=list)
    selection: dict[str, list[str]] = Field(default_factory=dict)
    target_stage_key: str | None = None
    charter: Charter | None = None
    #: For `explore`: the question to ask over the exploration rows.
    question: str | None = None
    #: Gate answer parameters, sent as ``GateAnswer.params`` (for example ``dropped`` ids).
    params: dict[str, list[str]] = Field(default_factory=dict)
    #: A reading of the obligations that target the consulted stage.
    obligation_checks: list[ObligationCheck] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.action == PIAction.answer and not self.option_id:
            raise ValueError("answer requires option_id")
        if self.action == PIAction.comment and not self.findings:
            raise ValueError("comment requires findings")
        if self.action == PIAction.send_back and not self.target_stage_key:
            raise ValueError("send_back requires target_stage_key")
        if self.action == PIAction.charter and self.charter is None:
            raise ValueError("charter requires charter")
        if self.action == PIAction.explore and not (self.question or "").strip():
            raise ValueError("explore requires question")
        return self


class ConsideredOption(ContractModel):
    action: str
    summary: str
    why_not: str | None = None


class EvidencePoint(ContractModel):
    ref: str
    point: str


class Critique(ContractModel):
    verdict: Literal["upheld", "revised"]
    points: list[str] = Field(default_factory=list)


class Escalation(ContractModel):
    reason_code: EscalationReason
    message: str = Field(min_length=1)


class NoteDraft(ContractModel):
    kind: Literal["lesson", "risk", "observation", "question"]
    text: str = Field(min_length=1)


class NextStepProposal(ContractModel):
    """The PI's proposed next step for the claims it names, checked by code against the computed
    facts: ``replicate`` only for a claim with a supported verdict and an independent snapshot."""

    #: The pinned question of the run, copied by code.
    question: str
    claim_keys: list[str] = Field(min_length=1)
    next_step: NextStepKind
    #: Why the step departs from the one the evidence bundle computed; empty when it does not.
    reason: str = ""
    #: Open blocking gaps and other risks the decision carries.
    known_risks: list[str] = Field(default_factory=list)


class TraceStep(ContractModel):
    """One step of the PI agent loop: what it looked at or did, never full content."""

    actor: Literal["pi"]
    tool: str
    summary: str


class ClaimSource(ContractModel):
    kind: Literal["result", "ref", "assumption"]
    id: str  # a record_id, a card_id, or an assumption id
    quote: str | None = None  # ref only: the abstract's own words


class Claim(ContractModel):
    claim_id: str
    text: str
    kind: Literal["empirical", "literature", "assumption", "interpretation"]
    sources: list[ClaimSource] = Field(default_factory=list)
    grade: Grade | None = None  # set by code: the weakest grade of the cited records
    status: Literal["sourced", "unsourced"]  # set by code
    e_product: float | None = None  # product of the claim's e-values across rounds
    promoted: bool = False  # the product reached 1 / alpha
    # e-BH over every claim group of the project at e_bh_alpha, for the group of the product above:
    # it controls the false discovery rate across the e_bh_groups groups without an independence
    # assumption. It is evidence, not a verdict.
    e_bh_discovery: bool = False
    e_bh_groups: int | None = None
    e_bh_alpha: float | None = None


class ReportRecord(ContractModel):
    """One evidence record of the latest round, as the report lists it (copied by code)."""

    record_id: str
    analysis_id: str
    hypothesis_ids: list[str]
    role: str
    verdict: str
    grade: Grade
    #: True for the main program of a hypothesis. It is not the label the plan gave the hypothesis.
    confirmatory: bool
    flags: list[str] = Field(default_factory=list)
    deviations: list[str] = Field(default_factory=list)


class AttemptCount(ContractModel):
    """How many analyses of one hypothesis were tried, and how many were not tested."""

    hypothesis_id: str
    analyses: int = Field(ge=0)
    not_tested: int = Field(ge=0)


class PIReport(ContractModel):
    """The closing report: the PI's text and claims; every number in it is filled by code."""

    schema_id: Literal["pi.report/v1"] = Field(PI_REPORT, alias="schema")
    platform_run_id: str
    text: str
    claims: list[Claim] = Field(default_factory=list)
    records: list[ReportRecord] = Field(default_factory=list)
    attempts: list[AttemptCount] = Field(default_factory=list)
    job_attempts: int = Field(0, ge=0)
    failed_job_attempts: int = Field(0, ge=0)
    #: The next research list code built, in the PI's order with its reason lines.
    next_research: list[ResearchProposal] = Field(default_factory=list)
    #: Papers the literature review included, read from its flow by code; None when no review
    #: was handed off.
    literature_included: int | None = None
    #: The columns whose order with the exposure the plan leaves unconfirmed, read by code.
    open_orders: list[str] = Field(default_factory=list)
    #: False when the PI's text did not pass the source check and was dropped (``text`` is empty).
    summary_available: bool = True


class ConsultationResult(ContractModel):
    consultation_id: str
    status: Literal["decided", "failed"]
    failure: FailureInfo | None = None
    decision: PIDecision | None = None
    rationale: str = ""
    confidence: float | None = Field(None, ge=0, le=1)
    options_considered: list[ConsideredOption] = Field(default_factory=list)
    evidence: list[EvidencePoint] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    would_change_my_mind: list[str] = Field(default_factory=list)
    critique: Critique | None = None
    escalate: Escalation | None = None
    handoff: list[str] = Field(default_factory=list)
    notebook: list[NoteDraft] = Field(default_factory=list)
    #: Set when the PI proposed a next step for named claims (a stage outcome with claims).
    proposal: NextStepProposal | None = None
    brief: str = ""
    directives_applied: list[DirectiveApplied] = Field(default_factory=list)
    usage: dict[Literal["lead"], TokenUsage] = Field(default_factory=dict)
    trace: list[TraceStep] = Field(default_factory=list)
    report: PIReport | None = None  # a close consultation's report

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if (self.status == "decided") != (self.decision is not None):
            raise ValueError("decision is required exactly when status is decided")
        if (self.status == "failed") != (self.failure is not None):
            raise ValueError("failure is required exactly when status is failed")
        return self


class ConsultationState(ContractModel):
    consultation_id: str
    status: Literal["running", "decided", "failed"]
    result: ConsultationResult | None = None


class PIHealth(ContractModel):
    status: Literal["ok", "degraded"]
    service_version: str
    contract_version: str
    active_consultations: int = Field(0, ge=0)


class PICapabilities(ContractModel):
    service_key: Literal["pi"] = "pi"
    service_version: str
    contract_version: str
    kinds: list[ConsultationKind] = Field(min_length=1)
    providers: list[Literal["openai_compatible"]] = Field(
        default_factory=lambda: ["openai_compatible"]
    )
