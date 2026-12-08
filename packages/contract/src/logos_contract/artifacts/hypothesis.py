"""Typed bodies of the hypothesis artifacts that experiment design reads.

Every model allows extra fields, so hypothesis may add fields without a contract change. Only the
fields the consumer needs are required.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from logos_contract.artifacts.discovery import NextRunDirection
from logos_contract.base import HYPOTHESIS_HYPOTHESES, ContractModel
from logos_contract.handoff import (
    HypothesisBasis,
    HypothesisDifference,
    MapLabel,
    PopulationScope,
    PriorSupport,
)

HYPOTHESIS_EVIDENCE = "hypothesis.evidence/v1"

__all__ = [
    "HYPOTHESIS_EVIDENCE",
    "HYPOTHESIS_HYPOTHESES",
    "EvidenceCard",
    "EvidenceFinding",
    "EvidenceGap",
    "Quantity",
    "Construct",
    "Falsify",
    "ExplorationScan",
    "Hypothesis",
    "NoveltyLog",
    "HypothesisVariables",
    "EvidenceArtifact",
    "HypothesesArtifact",
]


class _Open(ContractModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class Quantity(ContractModel):
    """A number the hypothesis relies on, with where it comes from."""

    name: str = Field(min_length=1)  # "equivalence margin", "RRF rank constant"
    value: str = Field(min_length=1)  # as written: "0.2", "60", "20%"
    unit: str | None = None
    provenance: Literal["source", "calculated", "chosen"]
    ref: str | None = None  # source: EvidenceCard.card_id; calculated: what computed it
    why: str | None = None  # chosen: one-line justification

    @model_validator(mode="after")
    def _provenance_is_stated(self) -> "Quantity":
        if self.provenance == "source" and not (self.ref and self.ref.strip()):
            raise ValueError("a source quantity needs a ref")
        if self.provenance == "chosen" and len((self.why or "").split()) < 4:
            raise ValueError("a chosen quantity needs a why of at least four words")
        return self


class HypothesisVariables(ContractModel):
    """Variables of the data card a dataset-backed hypothesis is about."""

    outcome: list[str]
    exposure: list[str]
    covariates: list[str] = Field(default_factory=list)
    stratifiers: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)


class Falsify(ContractModel):
    """What result would show the hypothesis wrong, as a zone of the effect."""

    text: str
    zone: list[float | None] = Field(min_length=2, max_length=2)  # a None end is open
    unit: str
    within: list[float] | None = Field(default=None, min_length=2, max_length=2)


class Construct(ContractModel):
    """A concept the hypothesis is about and how well a variable of the card measures it."""

    concept: str = Field(min_length=1)
    variable: str | None = None
    fit: Literal["direct", "proxy", "unmeasured"]

    @model_validator(mode="after")
    def _unmeasured_iff_no_variable(self) -> "Construct":
        if (self.fit == "unmeasured") != (self.variable is None):
            raise ValueError("a construct is unmeasured exactly when it has no variable")
        return self


class NoveltyLog(ContractModel):
    """What the search for prior work looked at, so a reader can repeat it."""

    papers_checked: int = Field(ge=0)
    queries: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    searched_at: datetime | None = None
    closest: list[str] = Field(default_factory=list)  # card ids of the nearest prior work


class Hypothesis(_Open):
    id: str = Field(min_length=1)  # stable across revisions: "H1", "H2", ...
    statement: str
    prediction: Literal["> 0", "< 0", "!= 0", "≈ 0"]
    outcome: str = ""
    exposure: str = ""
    estimand: str = ""
    equivalence_margin: float | None = None
    variables: HypothesisVariables | None = None
    falsify: Falsify
    evidence_refs: list[str] = Field(default_factory=list)  # EvidenceCard.card_id values
    #: The cards among ``evidence_refs`` whose theory the hypothesis was drawn from, before any
    #: result. Left out when empty.
    theory_refs: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    quantities: list[Quantity] = Field(default_factory=list)
    claim_type: Literal["association", "causal", "prediction"] = "association"
    confounders: list[str] = Field(default_factory=list)  # variables of the card
    constructs: list[Construct] = Field(default_factory=list)
    origin: Literal["literature", "data", "student", "user", "model"] = "literature"
    pattern_ids: list[str] = Field(default_factory=list)  # Pattern.pattern_id values, origin "data"
    # why a claim already tested as not supported or trivial is proposed again
    new_reason: str | None = None
    novelty_log: NoveltyLog | None = None
    rank: int | None = None
    rank_keys: dict[str, Any] = Field(default_factory=dict)  # the computed facts the rank rests on
    # Left out when unset, so an artifact saved before these fields existed reads the same.
    basis: HypothesisBasis | None = Field(default=None, exclude_if=lambda value: value is None)
    approved_by: Literal["researcher"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    map_label: MapLabel | None = Field(default=None, exclude_if=lambda value: value is None)
    prior_support: PriorSupport | None = Field(default=None, exclude_if=lambda value: value is None)
    difference: HypothesisDifference | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    mechanism: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Who the hypothesis is about, the population rows of the question map, copied by code; the
    #: statement and estimand say it in words. Left out when unset.
    population: list[PopulationScope] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Set when the claim goes above what the dataset stage says its pair can carry: the stage
    # keeps the hypothesis, retained but not testable with current evidence, and no selection
    # holds it. The text says why.
    not_testable: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: EvidenceGap.gap_id of the gap the hypothesis narrows. Left out when unset.
    gap_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ExplorationScan(ContractModel):
    """One scan of the exploration rows that the stage ran: which operation, on which rows, with
    which arguments (by digest), and how many pairs it tested. It holds no estimate. The project
    record keeps it so a later run counts the scan among the tests tried on the same rows."""

    scan_id: str = Field(min_length=1)
    op: str = Field(min_length=1)
    args_digest: str = Field(min_length=1)  # SHA-256 of the arguments of the operation
    #: The split digest of the rows the scan read; None when the snapshot names none.
    rows_digest: str | None = None
    rows: int = Field(ge=0)
    pairs_tested: int = Field(ge=0)


class HypothesesArtifact(_Open):
    #: Empty when the stage ended without a hypothesis; the artifact's gaps then say why.
    hypotheses: list[Hypothesis]
    #: The scans of the exploration rows the stage read; left out when there were none.
    exploration_scans: list[ExplorationScan] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    # directions that need a public dataset outside the run, for a later run
    next_run_directions: list[NextRunDirection] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ids_are_unique(self) -> "HypothesesArtifact":
        ids = [h.id for h in self.hypotheses]
        if len(set(ids)) != len(ids):
            raise ValueError("hypothesis ids must be unique")
        return self


class EvidenceCard(_Open):
    card_id: str = Field(min_length=1)
    title: str
    paper_id: str | None = None
    year: int | str | None = None
    venue: str | None = None
    doi: str | None = None
    url: str | None = None
    data: str | None = None
    metrics: str | None = None
    findings: str | None = None
    limitations: str | None = None
    abstract: str | None = None  # the paper's abstract, the source every quote is checked against
    #: The theory or mechanism the paper says it rests on, in its own words (in ``quotes``
    #: under "theory"). Left out when the paper names none.
    theory: str | None = Field(default=None, exclude_if=lambda value: value is None)
    quotes: dict[str, list[str]] = Field(default_factory=dict)  # the abstract's words per field
    hypothesis_ids: list[str] = Field(default_factory=list)  # Hypothesis.id values citing it


class EvidenceFinding(ContractModel):
    """What one included paper found, in one line a reader can check: the quote is a sentence of
    the paper's own abstract, found there by code."""

    finding_id: str = Field(min_length=1)
    card_id: str = Field(min_length=1)  # EvidenceCard.card_id of the paper
    claim: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    measure: str
    value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    #: positive, negative, null or mixed, as the study measured the outcome.
    direction: str
    unit: str | None = None
    design: str | None = None
    population: str | None = None


class EvidenceGap(_Open):
    """A research gap the hypothesis stage found in the cards before any experiment: what the
    prior studies leave open, and the cards that show it."""

    gap_id: str = Field(min_length=1)  # "G2"
    text: str = Field(min_length=1)
    card_ids: list[str] = Field(default_factory=list)  # EvidenceCard.card_id values
    hypothesis_ids: list[str] = Field(default_factory=list)  # Hypothesis.id values narrowing it


class EvidenceArtifact(_Open):
    cards: list[EvidenceCard]
    gaps: list[EvidenceGap] = Field(default_factory=list)
    #: What the papers of the cards found, one entry per reported effect. Left out when empty.
    findings: list[EvidenceFinding] = Field(default_factory=list, exclude_if=lambda v: not v)
    #: One sentence: what was searched, what was included and what the papers found.
    summary: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _gaps_rest_on_cards(self) -> "EvidenceArtifact":
        known = {c.card_id for c in self.cards}
        for g in self.gaps:
            missing = [c for c in g.card_ids if c not in known]
            if missing:
                raise ValueError(f"gap {g.gap_id} rests on cards the artifact lacks: {missing}")
        return self
