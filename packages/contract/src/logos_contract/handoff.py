import hashlib
import json
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from .base import ContractModel
from .envelope import as_sent
from .erp import ErpSection
from .handoff_dataset import (
    Confirmation,
    DataLimit,
    Finding,
    Lead,
    PairFitness,
    SensitivityRequest,
    Timeline,
    WorkingOutcome,
)
from .handoff_decisions import Decision, EarlierJudgement, LedgerEntry
from .handoff_finding import ResearchFinding
from .tree import ResearchTree


class Coverage(StrEnum):
    exact = "exact"
    proxy = "proxy"
    derived = "derived"
    gap = "gap"


class Fitness(StrEnum):
    fit = "fit"
    fit_with_limits = "fit_with_limits"
    not_fit = "not_fit"


class SplitKind(StrEnum):
    none = "none"
    two_way = "two_way"
    three_way = "three_way"
    #: The researcher chose to use every row with no confirmation part. Every result is
    #: exploratory, and a claim never reads confirmed or supported.
    exploratory_all = "exploratory_all"


class ContributionType(StrEnum):
    replication = "replication"
    extension = "extension"
    conflict_resolution = "conflict_resolution"
    true_gap = "true_gap"
    #: The cell is empty in this search, but fewer than two sources answered for it, so it is not
    #: shown to be a gap of the research.
    search_limited = "search_limited"
    user_defined = "user_defined"


class Origin(StrEnum):
    literature = "literature"
    data = "data"
    user = "user"
    #: The claim the student stated before the review, as the first hypothesis.
    student = "student"
    #: A model proposed the claim and cites no card: no study stands behind it.
    model = "model"


class HypothesisBasis(StrEnum):
    """Why a hypothesis may be tested: it sits on a gap the researcher chose, it reads an exposure
    or an outcome the question or the researcher named, it states a mechanism and a test that
    would refute it, or an outcome relation of the exploration rows suggested it."""

    gap = "gap"
    question = "question"
    theory = "theory"
    data = "data"


class MapLabel(StrEnum):
    """Where a hypothesis sits on the evidence map, computed by code. A label, never a reason to
    drop the hypothesis."""

    #: Studies of the cell exist and agree on the direction.
    supported_prior = "supported_prior"
    #: Studies of the cell disagree on the direction.
    contested = "contested"
    #: The cell holds no study.
    no_prior = "no_prior"
    #: The pair is not a cell of the map.
    unmapped = "unmapped"


class ConfirmationTier(StrEnum):
    replicated = "replicated"
    reserve = "reserve"
    unsealed_untouched = "unsealed_untouched"
    unsealed_touched = "unsealed_touched"


class NextStepKind(StrEnum):
    collect_more_data = "collect_more_data"
    explore_signal = "explore_signal"
    replicate = "replicate"
    write_paper = "write_paper"
    revise_plan = "revise_plan"
    #: The researcher confirms the order of a column with the exposure, which selects between
    #: the answers of a conditional claim locked before the unseal.
    confirm_order = "confirm_order"


def content_hash(obj: ContractModel) -> str:
    """SHA-256 of the canonical JSON of a contract model."""
    data = obj.model_dump(mode="json", by_alias=True)
    if isinstance(obj, AnalysisPlan) and not obj.set_aside:
        # a plan that set nothing aside keeps the hash it had before the field existed
        data.pop("set_aside")
    if isinstance(obj, AnalysisPlan):
        # the ledger is context the plan carries, not a decision it pins; a journal entry written
        # after the lock must not make the lock stale
        data.pop("ledger", None)
    if isinstance(obj, DatasetSnapshot) and not obj.sensitive_columns:
        # a snapshot with no sensitive column keeps the hash it had before the field existed
        data.pop("sensitive_columns")
    canonical = json.dumps(as_sent(data), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _without(retired: frozenset[str], data: Any) -> Any:
    """``data`` without the fields retired from its model, so an object saved before they went
    still reads."""
    return {k: v for k, v in data.items() if k not in retired} if isinstance(data, dict) else data


class HandoffObject(ContractModel):
    """An object one stage hands to the next; immutable once accepted."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    id: str
    version: int = Field(ge=1)
    #: Upstream object id -> content hash of the version this object was built on.
    pinned: dict[str, str] = Field(default_factory=dict)


#: Fields a saved snapshot may still hold from before they were retired.
_RETIRED_SNAPSHOT_FIELDS = frozenset(
    {
        "table_model",
        "profile",
        "fitness",
        "fitness_reasons",
        "fitness_rules",
        "provenance",
        "skipped_checks",
    }
)


class QuestionReading(ContractModel):
    """The Dataset agent's reading of the brief for profiling the table."""

    question: str = ""
    input_kind: Literal["goal", "question", "claim"] | None = None
    reason: str = ""


class DatasetReviewStatus(ContractModel):
    """An incomplete independent review of the dataset and the reasons it could not finish."""

    review_complete: Literal[False]
    gaps: dict[str, str] = Field(min_length=1)


class ResearcherAnswer(ContractModel):
    """One question a stage put to the researcher at a gate and what they answered, carried whole
    to the later stages: the question as the gate showed it, the labels of its options, the id of
    the option they chose (an "unknown" answer is an answer) and the words they typed. A later
    stage asks the same thing again only on a contradiction it states; ``gate_id`` is where the
    answer was given."""

    stage: str = Field(min_length=1)
    #: The action the question was put for, when it was put for one.
    action: str = Field(default="", exclude_if=lambda value: not value)
    gate_id: str = Field(default="", exclude_if=lambda value: not value)
    asked: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    chosen: str = Field(default="", exclude_if=lambda value: not value)
    typed: str = Field(default="", exclude_if=lambda value: not value)


class DatasetSnapshot(HandoffObject):
    # A snapshot saved before its retired fields went keeps them in its dump, so the hash its lock
    # pinned still holds; any other unknown field is refused.
    model_config = ConfigDict(extra="allow", populate_by_name=True, frozen=True)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    dictionary: list[dict[str, Any]] = Field(default_factory=list)
    cleaning_recipe: dict[str, Any] = Field(default_factory=dict)
    question_map: list[dict[str, Any]] = Field(default_factory=list)
    question_reading: QuestionReading | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    split: dict[str, Any] = Field(default_factory=dict)
    source_roles: dict[str, str] = Field(default_factory=dict)
    data_checks: list[dict[str, Any]] = Field(default_factory=list)
    #: Columns the researcher or code marked as sensitive attributes, by column name to kind.
    sensitive_columns: dict[str, str] = Field(default_factory=dict)
    # The five below are left out when empty, so a snapshot saved before they existed keeps the
    # hash its lock pinned.
    #: What limits every claim on this table (self-report, one cross-section), one line each.
    table_limits: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The limits among ``table_limits`` and the pair reasons that a later record can settle, each
    #: with its kind, subject and settling record; left out when empty, for the same reason.
    limit_records: list[DataLimit] = Field(default_factory=list, exclude_if=lambda value: not value)
    timeline: Timeline | None = Field(default=None, exclude_if=lambda value: value is None)
    findings: list[Finding] = Field(default_factory=list, exclude_if=lambda value: not value)
    pair_fitness: list[PairFitness] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    sensitivity_requests: list[SensitivityRequest] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The answers that only confirmed a suggestion, with the file they were given on; left out
    #: when empty for the same reason.
    confirmations: list[Confirmation] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The exploratory relations handed to the hypothesis stage; left out when empty for the same
    #: reason.
    leads: list[Lead] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The sections of the experiment result package the dataset stage owns, as it published
    #: them; left out when empty, for the same reason.
    erp_sections: list[ErpSection] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The outcome an open case explored, when it named one; left out when none, for the same
    #: reason.
    working_outcome: WorkingOutcome | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: What the researcher said of where the data came from, part by part, with the reading
    #: "not stated by the researcher" for each part they left out, and the limits that follow.
    #: Left out when empty, for the same reason.
    origin: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda value: not value)
    #: A descriptive profile of each column, computed on the rows the profile names (never a
    #: confirmation row). Left out when empty, for the same reason.
    table_profile: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda value: not value)
    #: Which data checks ran and found something, ran and found nothing, or did not apply; the rows
    #: the profile rests on and the counts of the cleaning. Counts only, never a cell value. Left
    #: out when empty, for the same reason.
    ida_summary: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda value: not value)
    #: The verdict of the table for the question, its reasons and who accepted it. Left out when
    #: empty, for the same reason.
    fitness_verdict: dict[str, Any] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    #: Present when the independent Dataset review could not be completed.
    dataset_review: DatasetReviewStatus | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: The research contract of a version published from a data Workspace, as it was frozen at
    #: publication: its outcome, constraints (forbidden columns, fits in fold, the split), the
    #: readiness, the candidate questions, the limitations, the data context and the column
    #: dictionary. The Workspace states facts; the hypothesis stage reads them and decides. Left
    #: out when empty, so a snapshot saved before it existed keeps the hash its lock pinned.
    research_contract: dict[str, Any] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    #: Marked columns whose mark nobody confirmed or denied: code's mark stands as an assumption.
    #: Left out when empty, for the same reason.
    sensitive_assumed: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: What each search of public data looked for and what it found. Left out when empty, for the
    #: same reason.
    public_search: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda value: not value)
    #: The decisions of the stage, each with who made it, why and how far it stands. Left out when
    #: empty, for the same reason.
    decisions: list[Decision] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The research ledger the next stage starts from (``LedgerEntry``). Left out when empty, for
    #: the same reason.
    ledger: list[LedgerEntry] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: Every answer the researcher gave at a gate of the stage, the "unknown" ones too, so a later
    #: stage does not put the same question again. Left out when empty, for the same reason.
    researcher_answers: list[ResearcherAnswer] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The whole list of points the researcher was shown at the end of the stage, one line each,
    #: not the few the gate had room for. Left out when empty, for the same reason.
    review_points: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _known_fields(self) -> Self:
        if unknown := set(self.model_extra or ()) - _RETIRED_SNAPSHOT_FIELDS:
            raise ValueError(f"unknown snapshot fields: {sorted(unknown)}")
        return self


class LiteratureBase(HandoffObject):
    protocol_versions: list[dict[str, Any]] = Field(default_factory=list)
    search_log: list[dict[str, Any]] = Field(default_factory=list)
    prisma_flow: dict[str, Any] = Field(default_factory=dict)
    screening: list[dict[str, Any]] = Field(default_factory=list)
    #: Cohen's kappa of the first and second screeners; None when too few records had both.
    screening_agreement: float | None = None
    evidence_cards: list[dict[str, Any]] = Field(default_factory=list)
    appraisals: list[dict[str, Any]] = Field(default_factory=list)
    evidence_map: dict[str, Any] = Field(default_factory=dict)
    bibtex: str = ""
    #: The included studies as structured references: ``key`` is the BibTeX key and the
    #: ``reference_key`` of its evidence card, ``card_id`` the card; ``authors``, ``venue``,
    #: ``volume``, ``issue``, ``pages``, ``type`` and ``url`` appear only when the source gave
    #: them. Left out when empty, so an object saved before the field existed keeps its hash.
    references: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The gaps the review chose to work on, as code knows them: the cell, the kind of gap, why it
    #: stays open and the cards it rests on. Left out when empty, for the same reason.
    chosen_gaps: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The decisions of the review (the gaps it works on), with who made them and why. Left out
    #: when empty, for the same reason.
    decisions: list[Decision] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: What the field says of each pair of the question, when the review was a brief: the third
    #: variables with their role, column, cards and record ids; the expected direction and how
    #: settled it is; the cards to cite; and the size of the effect code computed, or why there is
    #: none. Left out when empty, for the same reason.
    brief: list[dict[str, Any]] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: What the agent decided about pooling the effect sizes of each cell it looked at, each with
    #: its studies, the effects code could not put on a common scale, and, when it pooled, the
    #: random-effects estimate with its heterogeneity (``tau2``, ``i2``, Q and the prediction
    #: interval); when it did not, why not. Left out when empty, for the same reason.
    syntheses: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )

    @model_validator(mode="before")
    @classmethod
    def _drop_retired(cls, data: Any) -> Any:
        return _without(frozenset({"pooled_priors"}), data)


class ExplorationTrace(ContractModel):
    """How an outcome relation of the exploration rows led to a hypothesis, written by code. Only
    the exploration rows can stand here: confirmation rows never inform a hypothesis."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    scan_id: str = Field(min_length=1)
    op: str = Field(min_length=1)  # the table operation that read the rows
    args_digest: str = Field(min_length=1)  # SHA-256 of the arguments of that operation
    part: Literal["exploration"] = "exploration"
    rows: int = Field(ge=1)
    pairs_tested: int = Field(ge=1)  # every pair the scan read, kept or not
    rank: int = Field(ge=1)  # the place of this pair among them


class RivalKind(StrEnum):
    """The closed list of explanations that compete with a hypothesis."""

    direct_effect = "direct_effect"
    confounder = "confounder"
    reverse_order = "reverse_order"
    selection = "selection"
    measurement_error = "measurement_error"
    mediator = "mediator"
    #: A group picked for an extreme value of the outcome's earlier measure moves back toward the
    #: average by chance alone; only code or a person proposes it, never the rivals model.
    regression_to_mean = "regression_to_mean"


class Rival(ContractModel):
    """One explanation that would produce the same pattern, checked by code against the
    dictionary and the stored cards. Hypothesis does not conclude which rival is right."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    kind: RivalKind
    statement: str = Field(min_length=1)
    #: Dictionary columns the rival names; empty only for the line that says it cannot be measured.
    columns: list[str] = Field(default_factory=list)
    #: Stored cards the rival rests on.
    card_ids: list[str] = Field(default_factory=list)
    #: Whether the table can tell this rival from the hypothesis; set by code.
    distinguishable: bool = False
    #: Why the table can or cannot tell them apart, one line.
    distinguishing_note: str = ""
    #: The exploration scan that ran the telling-apart check, if one ran.
    scan_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What the rival rests on besides cards: ids of a dataset finding, lead or timeline entry.
    #: Left out when none, so a stored rival keeps its hash.
    grounds: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: What the table would show if this rival were true and the hypothesis were not, in the
    #: agent's words (for example "the unadjusted slope is near 0 and the slope within age bands is
    #: positive"). Left out when none, so a stored rival keeps its hash.
    prediction: str = Field("", exclude_if=lambda value: not value)
    #: Who put the rival forward when it is not the hypothesis stage's own list: ``agent``,
    #: ``code`` or ``researcher``. Left out when the hypothesis stage named it.
    by: Literal["agent", "code", "researcher"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class StakesScenario(ContractModel):
    """What the confirmation test would show under one scenario, and what it would change."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    name: str = Field(min_length=1)
    changes_understanding: bool
    note: str = ""


class Stakes(ContractModel):
    """What a confirmation test of this hypothesis can show and what that would change, computed
    by code from the confirmation row count and the corrected threshold."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    #: Smallest effect the confirmation rows can detect at the worst corrected level.
    mde: float | None = None
    mde_scale: str = ""
    confirmation_rows: int | None = Field(default=None, ge=0)
    #: Chance that the result changes nothing; ranks hypotheses, never blocks one.
    p_no_change: float | None = Field(default=None, ge=0, le=1)
    scenarios: list[StakesScenario] = Field(default_factory=list)
    sign_error_note: str = ""
    magnitude_error_note: str = ""


class Inquiry(ContractModel):
    """Why the question is worth asking, written for the next stage: the rival explanations, the
    stakes and what the work must add to what is known."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    rivals: list[Rival] = Field(default_factory=list)
    stakes: Stakes | None = None
    contribution_objective: str = ""
    evidence_requirements: list[str] = Field(default_factory=list)


class PopulationScope(ContractModel):
    """Who a hypothesis is about, as the question map names them: the column, the requirement in
    the question's words, the levels that name the people (labels, never counts) and whether the
    researcher confirmed the row."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    column: str = Field(min_length=1)
    requirement: str = ""
    levels: list[str] = Field(default_factory=list)
    confirmed: bool = False


class PriorSupportFacts(ContractModel):
    """What the stored cards of a hypothesis's cell show, counted by code from the evidence map and
    the appraisals. Facts only: they say nothing of whether the prior work supports the claim."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    studies: int = Field(ge=0)
    #: The certainty ceiling of the cell; None when it holds no study.
    certainty: Literal["high", "moderate", "low", "very_low"] | None = None
    #: How many appraised studies of the cell have the review's population, and how many do not.
    population_match: int = Field(0, ge=0)
    population_differs: int = Field(0, ge=0)
    #: How the studies' directions on the good side of the outcome are spread: positive, negative,
    #: null, mixed counts of cards.
    directions: dict[str, int] = Field(default_factory=dict)
    #: Whether the studies' directions disagree (more than one of positive, negative, null).
    directions_disagree: bool = False
    card_ids: list[str] = Field(default_factory=list)
    #: Indirect cards the concept check placed beside the cell; counted in no ``studies``.
    related_card_ids: list[str] = Field(default_factory=list, exclude_if=lambda ids: not ids)


class PriorSupport(ContractModel):
    """The prior support of a hypothesis: the facts code counted, and the agent's own judgement of
    them. ``MapLabel.supported_prior`` is set only by a judgement of ``supported``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    facts: PriorSupportFacts
    judgement: Literal["supported", "mixed", "unsupported"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: The agent's reason, from the quality, relevance and consistency of the studies.
    reason: str = Field(default="", exclude_if=lambda value: not value)
    #: The cards the reason cites; each is a stored card.
    cited_card_ids: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)


class HypothesisDifference(ContractModel):
    """How a hypothesis differs scientifically from another one on the same columns."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    from_id: str = Field(min_length=1)
    kind: Literal["direction", "mechanism", "population", "form"]
    reason: str = Field(min_length=1)


class HypothesisEntry(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    # Left out when unset, so a set saved without ids keeps the hash its lock pinned.
    id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    statement: str
    claim_key: str
    # The columns the hypothesis reads, ``exposure|outcome``. Left out when unset, so a set saved
    # without it keeps the hash its lock pinned.
    pair_key: str | None = Field(default=None, exclude_if=lambda value: value is None)
    claim_type: str
    primary: bool = False
    draft_estimand: dict[str, Any] = Field(default_factory=dict)
    variables: list[str] = Field(default_factory=list)
    exposure: list[str] = Field(default_factory=list)
    outcome: list[str] = Field(default_factory=list)
    covariates: list[str] = Field(default_factory=list)
    stratifiers: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    prediction: Literal["> 0", "< 0", "!= 0", "≈ 0"] | None = None
    constructs: list[str] = Field(default_factory=list)
    confounders: list[dict[str, Any]] = Field(default_factory=list)
    prior_effect_range: dict[str, Any] | None = None
    # Left out when unset, so a set saved before the field existed keeps the hash its lock pinned.
    literature_summary: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    sesoi_suggestion: dict[str, Any] | None = None
    falsification: str = ""
    contribution_type: ContributionType
    origin: Origin
    #: Set when the researcher approved a claim the review proposed: the idea keeps its origin and
    #: the approval is theirs. Left out when unset, so a set saved without it keeps its hash.
    approved_by: Literal["researcher"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    evidence_trail: list[dict[str, Any]] = Field(default_factory=list)
    #: What the prior work of the claim's cell looked like, counted by code from its cards and
    #: appraisals: ``studies``, ``population_differs`` (studies whose population is not the
    #: review's), ``measures`` and ``designs``. Left out when no card covers the claim, so a set
    #: saved without it keeps the hash its lock pinned.
    prior_art_summary: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # The three below are left out when unset, so a set saved before they existed keeps the hash
    # its lock pinned.
    basis: HypothesisBasis | None = Field(default=None, exclude_if=lambda value: value is None)
    map_label: MapLabel | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The facts of the prior work and the agent's judgement of them. Left out when unset.
    prior_support: PriorSupport | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Set when this hypothesis shares its columns with another one and says how they differ. Left
    #: out when unset.
    difference: HypothesisDifference | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: The mechanism a theory hypothesis states, in one sentence.
    mechanism: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What the researcher said the analysis is for, read from their words by code. Left out when
    #: they said nothing, so a hypothesis saved before the field existed keeps its hash.
    intent: Literal["confirmatory", "exploratory", "descriptive"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: Left out when unset, so a hypothesis that no exploration informed keeps its hash.
    exploration: ExplorationTrace | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: Left out when unset, so a hypothesis saved before the field existed keeps its hash.
    inquiry: Inquiry | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Who the hypothesis is about, the population rows of the question map, copied by code. The
    #: statement and draft estimand say it in words; the design reads these rows. Left out when
    #: unset, so a hypothesis saved before the field existed keeps its hash.
    population: list[PopulationScope] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: How each concept of the hypothesis is measured: ``concept``, ``variable`` (the column, None
    #: when unmeasured) and ``fit`` (direct, proxy or unmeasured). ``constructs`` keeps only the
    #: concepts. Left out when unset, so a hypothesis saved before the field existed keeps its hash.
    construct_fit: list[dict[str, Any]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="before")
    @classmethod
    def _drop_retired(cls, data: Any) -> Any:
        return _without(frozenset({"draft_power"}), data)

    @model_validator(mode="after")
    def _data_basis_has_a_trace(self) -> Self:
        if (self.basis == HypothesisBasis.data) != (self.exploration is not None):
            raise ValueError("a hypothesis has basis data exactly when it has an exploration trace")
        if self.exploration is not None and self.origin != Origin.data:
            raise ValueError("a hypothesis with an exploration trace has origin data")
        return self


class IdeaChange(ContractModel):
    """The conclusion a study would change: what it is aimed at and why."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    #: A hypothesis id, a rival as ``<hypothesis id>#<position>``, or ``none`` when the study would
    #: change no present conclusion.
    target: str = Field(min_length=1)
    #: Which way the result would move that conclusion, in the agent's words.
    reason: str = Field(min_length=1)


class ResearchIdea(ContractModel):
    """A study worth doing next that this review did not do, in the agent's words, and what it
    comes from."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    id: str = Field(min_length=1)
    #: The question of the next study, as one plain statement.
    idea: str = Field(min_length=1)
    #: ``gap`` (a gap of the evidence map), ``rival`` (an explanation the table cannot tell from a
    #: hypothesis) or ``conflict`` (studies whose results disagree).
    source: Literal["gap", "rival", "conflict"]
    #: What it comes from: gap ids of the literature base's ``chosen_gaps`` and candidates, a rival
    #: as ``<hypothesis id>#<position among its rivals, from 1>``, or the ids of the cards that
    #: disagree.
    refs: list[str] = Field(min_length=1)
    #: Why this study would add what the hypotheses of the set do not.
    why: str = Field(min_length=1)
    #: The claim or open rival the result would change, and which way. Absent when the agent did
    #: not say; left out then, so an idea saved without it keeps its hash.
    would_change: IdeaChange | None = Field(default=None, exclude_if=lambda value: value is None)


class ResearchQuestion(ContractModel):
    """The question the hypothesis stage proposes for its set."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    text: str = Field(min_length=1)
    #: Who proposed it: the agent, or the researcher whose words it states.
    proposed_by: Literal["agent", "researcher"]
    #: What it comes from: a stored lead ID, ``gap:<id>`` or ``card:<id>``.
    refs: list[str] = Field(default_factory=list)
    #: The case problem shown alongside the proposal when it reframes existing words.
    refines: str | None = Field(default=None, exclude_if=lambda value: value is None)
    reason: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The engine inserts this from a researcher's approval of this version of the set.
    approval_gate_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


class CandidateDisposition(ContractModel):
    """What the stage did with one candidate of its pool: a pair of the exploration scan, a rival,
    a cell of the evidence map or a column that may modify an effect."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    candidate_id: str = Field(min_length=1)
    action: Literal["propose", "merge", "leave", "need_data"]
    reason: str = Field(min_length=1)
    #: The hypothesis that stands on the candidate, for ``propose``.
    hypothesis_id: str = ""
    #: The candidate or hypothesis it repeats, for ``merge``.
    merged_with: str = ""
    #: The data it would take, for ``need_data``.
    needs: str = ""


class OriginReadiness(ContractModel):
    """Whether a hypothesis of one origin stands. ``kind`` is ``literature`` or ``data`` for the
    origin of a hypothesis, or ``question`` for the pinned question of an open case."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    kind: Literal["literature", "data", "question"]
    state: Literal["green", "red", "not_applicable"]
    #: The hypotheses that stand on it, when green.
    hypotheses: list[str] = Field(default_factory=list)
    #: What was looked at and why it went no further, when red or not applicable.
    reason: str = ""
    #: How many candidates of the origin the pool held and how many got a disposition.
    candidates: int | None = Field(default=None, exclude_if=lambda value: value is None)
    with_disposition: int | None = Field(default=None, exclude_if=lambda value: value is None)


class HypothesisSet(HandoffObject):
    hypotheses: list[HypothesisEntry]
    #: An incomplete independent review carried from the dataset snapshot.
    dataset_review: DatasetReviewStatus | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: The question the stage formed or refined and the sources for it. Sets without a proposal
    #: keep their hash.
    question: ResearchQuestion | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Studies worth doing next, written by the agent from the gaps the set did not take, the
    #: rivals the table cannot tell apart and the conflicts of the literature. Left out when
    #: empty, so a set saved without it keeps its hash.
    research_ideas: list[ResearchIdea] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: What the review could have tested and did not, each ``{target, reason}``: a cell
    #: ("sleep x wellbeing") or a dataset column. Left out when empty, so a set saved without it
    #: keeps the hash it had before the field existed.
    not_studied: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: Every decision so far: those of the snapshot and the literature base, with their present
    #: status, then this stage's own. Left out when empty, so a set saved without it keeps its hash.
    decisions: list[Decision] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The research ledger so far (``LedgerEntry``). Left out when empty, for the same reason.
    ledger: list[LedgerEntry] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: What the stage did with each candidate it considered. Left out when empty, so a set saved
    #: without it keeps its hash.
    candidate_dispositions: list[CandidateDisposition] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: One row for each origin of hypothesis the stage reports on (``literature`` and ``data``) and,
    #: in an open case, one for the pinned question. A red row is a limit of the set, not a
    #: failure. Left out when empty, for the same reason.
    origin_readiness: list[OriginReadiness] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The section of the experiment result package the hypothesis stage owns, as it published
    #: it. Left out when empty, so a set saved without it keeps its hash.
    erp_sections: list[ErpSection] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The cards the set cites (``evidence_trail``, ``prior_effect_range``, ``sesoi_suggestion``
    #: and the ``card:`` refs of ``decisions``), copied from the literature base under the same
    #: ids: title, year, design, population and each effect as the card states it with its quote.
    #: Left out when empty, so a set saved without it keeps its hash.
    evidence_cards: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def validate_set(self) -> Self:
        if not self.hypotheses:
            raise ValueError("a hypothesis set needs at least one hypothesis")
        # Two columns of one concept share a claim key and are two claims, so the columns decide;
        # a set saved before ``pair_key`` has only the claim key.
        # one that states how it differs from another hypothesis is a claim of its own.
        keys = []
        for item in self.hypotheses:
            key = item.pair_key or item.claim_key
            if item.difference is not None:
                if item.difference.from_id == item.id:
                    raise ValueError("a hypothesis differs from another one, not from itself")
                if any(o is not item and o.claim_key == item.claim_key for o in self.hypotheses):
                    raise ValueError(
                        "a stated difference does not make a shared claim key distinct"
                    )
                key = f"{key}#{item.id}"
            keys.append(key)
        if len(set(keys)) != len(keys):
            raise ValueError("claim keys must be distinct")
        ids = [item.id for item in self.hypotheses if item.id is not None]
        if ids and len(ids) != len(self.hypotheses):
            raise ValueError("give every hypothesis an id or none")
        if len(set(ids)) != len(ids):
            raise ValueError("hypothesis ids must be distinct")
        if sum(item.primary for item in self.hypotheses) != 1:
            raise ValueError("exactly one hypothesis must be primary")
        return self


class BranchSignal(StrEnum):
    """A fact that code measures about the data before the unseal, without any estimate, and that
    the plan answers with a branch registered before the lock."""

    non_convergence = "non_convergence"
    sparse_level = "sparse_level"
    non_linearity = "non_linearity"
    row_count_drift = "row_count_drift"
    missing_data = "missing_data"
    linear_with_covariates = "linear_with_covariates"
    separation = "separation"


class AnalysisPlan(HandoffObject):
    hypotheses: list[dict[str, Any]] = Field(default_factory=list)
    robustness: dict[str, Any] = Field(default_factory=dict)
    design_diagnosis: dict[str, Any] = Field(default_factory=dict)
    external_validation: dict[str, Any] | None = None
    figure_slots: list[dict[str, Any]] = Field(default_factory=list)
    family_structure: dict[str, Any] = Field(default_factory=dict)
    #: The hypotheses of the set that the plan leaves out, each with the reason (id, reason,
    #: failure, was_primary, new_primary).
    set_aside: list[dict[str, Any]] = Field(default_factory=list)
    #: What the hypothesis stage left untested, each ``{target, reason}``, copied from the
    #: hypothesis set. Left out when empty, so a plan without it keeps its hash.
    not_studied: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The reasons the researcher gave, at the lock, for a result opposite to the prediction, each
    #: ``{id, text}``. Left out when empty, so a plan without it keeps its hash.
    premortem: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The if-then tree registered before the lock: one entry per signal (``BranchSignal``) with
    #: its threshold, the branch that answers it, the rule of that branch and its status
    #: (``registered`` or ``deferred``). Left out when empty, so a plan without it keeps its hash.
    if_then: list[dict[str, Any]] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: What the plan leaves open at the lock, each ``{kind, field, text}``: a finding of the
    #: independent review that was still open (``review_finding_open``) and a part of the design
    #: that was not done before the lock. The execution stage and the result package carry them.
    #: Left out when empty, so a plan without it keeps its hash.
    open_gaps: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The study's design among the Writing Bank's designs, ``{design, reason, release}``, chosen
    #: before the lock when the run's frame reached the stage. Left out when unset, so a plan
    #: without it keeps its hash.
    design: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Each threat to validity of that design read against the plan, by threat id:
    #: ``{applies, ground, fork}``, ``fork`` the plan's fork that checks it or None. Left out when
    #: empty.
    threat_readings: dict[str, dict[str, Any]] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    #: Every decision so far: those of the hypothesis set with their present status, then the
    #: design's own (the adjustment set, the exposure form, the rows kept, the family, the margin,
    #: each premise about column order). Left out when empty, so a plan without it keeps its hash.
    decisions: list[Decision] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The research ledger so far (``LedgerEntry``). Left out when empty, for the same reason.
    ledger: list[LedgerEntry] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: A redo's account of each judgement an earlier try of this stage made (a fork, a rival
    #: judgement): kept, revised or not kept. Left out when empty, so a plan without it keeps its
    #: hash.
    earlier_judgements: list[EarlierJudgement] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: ``confirm``: the plan is for a confirmatory test on the confirmation rows, and the seal is
    #: written when it is accepted. ``explore``: the plan is for a search on the exploration rows
    #: only; no seal is written. Left out when ``confirm``, so a plan without it keeps its hash.
    row_mode: Literal["confirm", "explore"] = Field(
        default="confirm", exclude_if=lambda value: value == "confirm"
    )


class Forecast(ContractModel):
    """A model forecast, recorded before the lock: the probability that the verdict of one
    hypothesis will be ``supported``, with a one-line reason. It is a stated value of a model, not
    a result, and no verdict, grade, gate or next step reads it."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    hypothesis_id: str
    probability: float = Field(ge=0.01, le=0.99)
    reason: str = Field(min_length=1)
    #: The student's own probability for the same event, given at the lock. Left out when the
    #: student gave none, so a lock saved without it keeps the hash it had. A lock made now keeps
    #: the student's number in ``Lock.student_forecasts``; this field is read only from older
    #: locks.
    student_probability: float | None = Field(
        default=None, ge=0.01, le=0.99, exclude_if=lambda value: value is None
    )


class Lock(HandoffObject):
    spec_hash: str
    program_hash: str
    golden_outputs_hash: str
    snapshot_version: int = Field(ge=1)
    split_digest: str
    locked_by: str
    locked_at: str
    #: The model forecasts of the plan, one per hypothesis. Left out when empty, so a lock saved
    #: without them keeps the hash it had before the field existed.
    forecasts: list[Forecast] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The student's own probability that the verdict of a hypothesis will be ``supported``, by
    #: hypothesis id, whether or not the model wrote a forecast for it. Left out when empty, so a
    #: lock saved without it keeps the hash it had.
    student_forecasts: dict[str, Annotated[float, Field(ge=0.01, le=0.99)]] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    #: The sentence in which the researcher said what the locked design can and cannot tell, and
    #: who gave it. Left out when empty, so a lock saved without it keeps the hash it had.
    teach_back: str = Field(default="", exclude_if=lambda value: not value)
    teach_back_by: str = Field(default="", exclude_if=lambda value: not value)
    #: The sections of the experiment result package the design stage owns, as locked. Left out
    #: when empty, so a lock saved without them keeps the hash it had.
    erp_sections: list[ErpSection] = Field(default_factory=list, exclude_if=lambda value: not value)


class LaneCandidate(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    claim_key: str
    confirmation_tier: ConfirmationTier
    details: dict[str, Any] = Field(default_factory=dict)


class ClaimAcceptance(ContractModel):
    """The researcher's act on the final claim of one main hypothesis: the claim is accepted with
    a sentence in their own words (the teach-back). Code stores the sentence and who gave it and
    never grades it."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    hypothesis_id: str
    accepted: bool
    teach_back: str
    #: ``user`` when the researcher answered, ``system`` when a reviewing agent did.
    by: Literal["user", "system"]
    at: str
    #: A warning an earlier version stored beside the sentence; code no longer writes one. Left
    #: out when empty, so an acceptance saved before keeps its hash.
    warning: str = Field(default="", exclude_if=lambda value: not value)


class EvidenceBundle(HandoffObject):
    confirmatory_results: list[dict[str, Any]] = Field(default_factory=list)
    verdicts: list[dict[str, Any]] = Field(default_factory=list)
    grade: dict[str, Any] = Field(default_factory=dict)
    diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    robustness: list[dict[str, Any]] = Field(default_factory=list)
    deviation_log: list[dict[str, Any]] = Field(default_factory=list)
    tried_ledger: list[dict[str, Any]] = Field(default_factory=list)
    candidates: list[LaneCandidate] = Field(default_factory=list)
    tables_and_figures: list[dict[str, Any]] = Field(default_factory=list)
    replication_package: dict[str, Any] = Field(default_factory=dict)
    replicator_report: dict[str, Any] = Field(default_factory=dict)
    envelope_log: list[dict[str, Any]] = Field(default_factory=list)
    next_step: NextStepKind | None = None
    #: True when the stage ended before the unseal: the bundle holds no verdict and no result.
    ended_blind: bool = False
    #: The final claims the researcher accepted, one per main hypothesis at most. Left out when
    #: empty, so a bundle saved without them keeps the hash it had before the field existed.
    claim_acceptances: list[ClaimAcceptance] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The final claims the researcher rejected, with their words; ``accepted`` is false in each.
    #: Left out when empty, for the same reason.
    claim_rejections: list[ClaimAcceptance] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: A model's reading of each main result after the unseal, checked by code, in the shape of
    #: the result package's ``results.interpretation``. It decides nothing. Left out when absent,
    #: so a bundle saved without it keeps its hash.
    interpretation: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: Every decision so far: the plan's with their present status, then the stage's own (the
    #: claim, the next step, the researcher's acceptance). Left out when empty, so a bundle saved
    #: without it keeps its hash.
    decisions: list[Decision] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The research ledger so far (``LedgerEntry``), without any sealed confirmatory value. Left
    #: out when empty, for the same reason.
    ledger: list[LedgerEntry] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: One finding per main hypothesis, built by code (``logos_contract.handoff_finding``). Left
    #: out when empty, for the same reason.
    findings: list[ResearchFinding] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The search that chose the confirmed program: the node ledger (each node's spec, code hash,
    #: status, diagnostics and score) and the commit. Left out when empty, for the same reason.
    search: list[dict[str, Any]] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: Every try of the search as a tree (``logos_contract.tree``). Left out when absent, for the
    #: same reason.
    research_tree: ResearchTree | None = Field(default=None, exclude_if=lambda value: value is None)


class PaperPack(HandoffObject):
    sections: list[dict[str, Any]] = Field(default_factory=list)
    figures: list[dict[str, Any]] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    references: list[dict[str, Any]] = Field(default_factory=list)
    reporting_checklist: dict[str, Any] = Field(default_factory=dict)


HANDOFF_SCHEMAS: dict[type[ContractModel], str] = {
    DatasetSnapshot: "dataset.snapshot/v1",
    LiteratureBase: "hypothesis.literature_base/v1",
    HypothesisSet: "hypothesis.set/v1",
    AnalysisPlan: "experiment_design.plan/v1",
    Lock: "experiment_design.lock/v1",
    EvidenceBundle: "execution.bundle/v1",
    PaperPack: "paper.pack/v1",
}
