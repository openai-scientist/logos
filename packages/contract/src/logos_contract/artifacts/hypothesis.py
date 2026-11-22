"""Typed bodies of the hypothesis artifacts that experiment design reads.

Every model allows extra fields, so hypothesis may add fields without a contract change. Only the
fields the consumer needs are required.
"""

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from logos_contract.base import HYPOTHESIS_HYPOTHESES, ContractModel

HYPOTHESIS_EVIDENCE = "hypothesis.evidence/v1"

__all__ = [
    "HYPOTHESIS_EVIDENCE",
    "HYPOTHESIS_HYPOTHESES",
    "EvidenceCard",
    "EvidenceGap",
    "Quantity",
    "Hypothesis",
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


class Hypothesis(_Open):
    id: str = Field(min_length=1)  # stable across revisions: "H1", "H2", ...
    statement: str
    evidence_refs: list[str] = Field(default_factory=list)  # EvidenceCard.card_id values
    quantities: list[Quantity] = Field(default_factory=list)
    gap_id: str | None = None  # EvidenceGap.gap_id of the gap the hypothesis narrows


class HypothesesArtifact(_Open):
    hypotheses: list[Hypothesis] = Field(min_length=1)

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
    hypothesis_ids: list[str] = Field(default_factory=list)  # Hypothesis.id values citing it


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

    @model_validator(mode="after")
    def _gaps_rest_on_cards(self) -> "EvidenceArtifact":
        known = {c.card_id for c in self.cards}
        for g in self.gaps:
            missing = [c for c in g.card_ids if c not in known]
            if missing:
                raise ValueError(f"gap {g.gap_id} rests on cards the artifact lacks: {missing}")
        return self
