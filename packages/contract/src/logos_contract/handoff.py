import hashlib
import json
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from .base import ContractModel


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


def content_hash(obj: ContractModel) -> str:
    """SHA-256 of the canonical JSON of a contract model."""
    data = obj.model_dump(mode="json", by_alias=True)
    if isinstance(obj, AnalysisPlan) and not obj.set_aside:
        # a plan that set nothing aside keeps the hash it had before the field existed
        data.pop("set_aside")
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class HandoffObject(ContractModel):
    """An object one stage hands to the next; immutable once accepted."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    id: str
    version: int = Field(ge=1)
    #: Upstream object id -> content hash of the version this object was built on.
    pinned: dict[str, str] = Field(default_factory=dict)


class DatasetSnapshot(HandoffObject):
    sources: list[dict[str, Any]] = Field(default_factory=list)
    table_model: dict[str, Any] = Field(default_factory=dict)
    profile: dict[str, Any] = Field(default_factory=dict)
    dictionary: list[dict[str, Any]] = Field(default_factory=list)
    cleaning_recipe: dict[str, Any] = Field(default_factory=dict)
    question_map: list[dict[str, Any]] = Field(default_factory=list)
    split: dict[str, Any] = Field(default_factory=dict)
    source_roles: dict[str, str] = Field(default_factory=dict)
    fitness: Fitness
    #: Why the verdict is not plain ``fit``, one line per limit, and the ids of the rules that
    #: fired.
    fitness_reasons: list[str] = Field(default_factory=list)
    fitness_rules: list[str] = Field(default_factory=list)
    data_checks: list[dict[str, Any]] = Field(default_factory=list)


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
    pooled_priors: list[dict[str, Any]] = Field(default_factory=list)
    bibtex: str = ""


class HypothesisEntry(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    # Left out when unset, so a set saved without ids keeps the hash its lock pinned.
    id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    statement: str
    claim_key: str
    claim_type: str
    primary: bool = False
    draft_estimand: dict[str, Any] = Field(default_factory=dict)
    variables: list[str] = Field(default_factory=list)
    exposure: list[str] = Field(default_factory=list)
    outcome: list[str] = Field(default_factory=list)
    covariates: list[str] = Field(default_factory=list)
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
    evidence_trail: list[dict[str, Any]] = Field(default_factory=list)
    draft_power: dict[str, Any] | None = None
    #: What the prior work of the claim's cell looked like, counted by code from its cards and
    #: appraisals: ``studies``, ``population_differs`` (studies whose population is not the
    #: review's), ``measures`` and ``designs``. Left out when no card covers the claim, so a set
    #: saved without it keeps the hash its lock pinned.
    prior_art_summary: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class HypothesisSet(HandoffObject):
    hypotheses: list[HypothesisEntry]
    #: What the review could have tested and did not, each ``{target, reason}``: a cell
    #: ("sleep x wellbeing") or a dataset column. Left out when empty, so a set saved without it
    #: keeps the hash it had before the field existed.
    not_studied: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def validate_set(self) -> Self:
        if len(self.hypotheses) < 2:
            raise ValueError("a hypothesis set needs at least two hypotheses")
        keys = [item.claim_key for item in self.hypotheses]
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


class Forecast(ContractModel):
    """A model forecast, recorded before the lock: the probability that the verdict of one
    hypothesis will be ``supported``, with a one-line reason. It is a stated value of a model, not
    a result, and no verdict, grade, gate or next step reads it."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    hypothesis_id: str
    probability: float = Field(ge=0.01, le=0.99)
    reason: str = Field(min_length=1)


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


class LaneCandidate(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    claim_key: str
    confirmation_tier: ConfirmationTier
    details: dict[str, Any] = Field(default_factory=dict)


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
