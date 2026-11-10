"""What the dataset stage states about a table, each statement with its origin.

A ``Claim`` says where a value comes from, how far it is settled and what backs it. A ``Timeline``
holds one claim per column on an ordered list of tiers, and ``precedes`` is the only way a later
stage reads time order: a guess of a model never orders two columns.

A ``Finding`` is a fact code measured about the table, and a ``Disposition`` is what is known about
its cause. ``PairFitness`` says how far one exposure and outcome pair can carry a claim.
``Provenance`` holds what an independent recomputation needs to read the file and draw the split
the same way.

The categories of a finding are those of Kahn et al. 2016, "A harmonized data quality assessment
terminology and framework" (eGEMs 4(1):1244, doi:10.13063/2327-9214.1244)."""

from typing import Literal, Self

from pydantic import ConfigDict, Field, model_validator

from logos_contract.base import ContractModel, Severity

__all__ = [
    "Claim",
    "ClaimCeiling",
    "ClaimEvidence",
    "ClaimSource",
    "ClaimStatus",
    "Disposition",
    "DispositionLabel",
    "Finding",
    "FindingCategory",
    "FindingStatistic",
    "PairDimension",
    "PairFitness",
    "Provenance",
    "SensitivityKind",
    "SensitivityRequest",
    "SkippedCheck",
    "Timeline",
]

ClaimSource = Literal["file", "codebook", "document", "researcher", "code", "model"]
ClaimStatus = Literal["confirmed", "proposed", "unknown"]
FindingCategory = Literal["conformance", "completeness", "plausibility"]
DispositionLabel = Literal["error", "real", "structural", "unknown"]
ClaimCeiling = Literal["causal", "association", "descriptive"]
SensitivityKind = Literal["missing_not_at_random", "suspect_code", "extreme_values"]


class _Fact(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)


class ClaimEvidence(_Fact):
    """The passage that backs a claim and where it stands in its source."""

    quote: str = Field(min_length=1)
    locator: str = Field(min_length=1)  # "codebook.pdf, page 4", "variable label of age"


class Claim(_Fact):
    """One attribute of a table, with its origin. A model's reading is never confirmed; a claim
    that cites a document shows the passage."""

    value: str | int | float | bool | None = None
    source: ClaimSource
    status: ClaimStatus
    evidence: ClaimEvidence | None = None

    @model_validator(mode="after")
    def _honest(self) -> Self:
        if self.source == "model" and self.status == "confirmed":
            raise ValueError("a claim whose source is a model is never confirmed")
        if self.status == "unknown" and self.value is not None:
            raise ValueError("an unknown claim has no value")
        if self.status != "unknown" and self.value is None:
            raise ValueError("a confirmed or proposed claim has a value")
        if self.source == "document" and self.evidence is None:
            raise ValueError("a claim from a document quotes the document")
        return self


class Timeline(_Fact):
    """When each column was fixed: ``tiers`` from earliest to latest, one tier claim per column."""

    tiers: list[str] = Field(min_length=1)
    columns: dict[str, Claim] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known_tiers(self) -> Self:
        if len(set(self.tiers)) != len(self.tiers):
            raise ValueError("tiers must be distinct")
        for name, claim in self.columns.items():
            if claim.value is not None and claim.value not in self.tiers:
                raise ValueError(f"{name}: tier {claim.value} is not one of the tiers")
        return self

    def precedes(self, first: str, second: str) -> bool:
        """Whether ``first`` was fixed before ``second``: true only when both claims are confirmed
        and the tier of ``first`` is the earlier one."""
        a, b = self.columns.get(first), self.columns.get(second)
        if a is None or b is None or a.status != "confirmed" or b.status != "confirmed":
            return False
        return self.tiers.index(str(a.value)) < self.tiers.index(str(b.value))


class FindingStatistic(_Fact):
    """The number a check rests on: a share, an index or a test statistic."""

    name: str = Field(min_length=1)
    value: float
    df: float | None = None
    p_value: float | None = Field(default=None, ge=0, le=1)


class Finding(_Fact):
    """A fact code measured about the table. A count between 1 and ``min_cell - 1`` is None."""

    id: str = Field(min_length=1)
    check_id: str = Field(min_length=1)
    category: FindingCategory
    columns: list[str] = Field(default_factory=list)
    severity: Severity = Severity.minor
    counts: dict[str, int | None] = Field(default_factory=dict)
    statistic: FindingStatistic | None = None


class SkippedCheck(_Fact):
    """A screening check that could not judge ``columns``, and why: no finding from it does not
    mean that it looked and found nothing."""

    check_id: str = Field(min_length=1)
    columns: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1)


class Disposition(_Fact):
    """What is known about the cause of a finding, with what backs it."""

    finding_id: str = Field(min_length=1)
    label: DispositionLabel
    evidence: list[ClaimEvidence] = Field(default_factory=list)


class PairDimension(_Fact):
    """One side of the fitness of a pair."""

    status: Literal["ok", "limited", "unknown"]
    reason: str = ""


class PairFitness(_Fact):
    """How far one exposure and outcome pair can carry a claim."""

    exposure: str = Field(min_length=1)
    outcome: str = Field(min_length=1)
    timing: PairDimension
    measurement: PairDimension
    sample_strength: PairDimension
    missing: PairDimension
    positivity: PairDimension
    cluster: PairDimension
    generalisation: PairDimension
    claim_ceiling: ClaimCeiling

    @model_validator(mode="after")
    def _order_before_cause(self) -> Self:
        if self.claim_ceiling == "causal" and self.timing.status != "ok":
            raise ValueError("a pair whose time order is not settled has no causal ceiling")
        return self


class SensitivityRequest(_Fact):
    """A doubt about the values of a column that code cannot settle: the values stay, and the later
    stages run the analysis both ways."""

    id: str = Field(min_length=1)
    column: str = Field(min_length=1)
    kind: SensitivityKind
    reason: str = Field(min_length=1)
    anomaly_id: str | None = None


class Provenance(_Fact):
    """How the file was read and the rows were split, so a recomputation does the same."""

    missing_tokens: list[str] = Field(default_factory=list)  # words read as an empty cell
    encoding: str | None = None
    split_algorithm: str = Field(min_length=1)
    digest_method: str = Field(min_length=1)
