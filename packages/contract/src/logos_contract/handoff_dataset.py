"""What the dataset stage states about a table, each statement with its origin.

A ``Claim`` says where a value comes from, how far it is settled and what backs it. A ``Timeline``
holds one claim per column on an ordered list of tiers, and ``precedes`` is the only way a later
stage reads time order: a guess of a model never orders two columns.

A ``Finding`` is a fact code measured about the table. ``PairFitness`` says how far one exposure
and outcome pair can carry a claim.

The categories of a finding are those of Kahn et al. 2016, "A harmonized data quality assessment
terminology and framework" (eGEMs 4(1):1244, doi:10.13063/2327-9214.1244)."""

from collections.abc import Iterable, Mapping
from typing import Any, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from logos_contract.base import ContractModel, Severity

__all__ = [
    "ASSOCIATION",
    "CAUSAL",
    "CEILING_RANK",
    "Claim",
    "ClaimCeiling",
    "ClaimEvidence",
    "ClaimSource",
    "ClaimStatus",
    "Confirmation",
    "ConfirmationKind",
    "Lead",
    "DESCRIPTIVE",
    "FLOOR_CEILING",
    "Finding",
    "FindingCategory",
    "FindingStatistic",
    "INTERNAL_DIMENSIONS",
    "LEAKAGE_FLAG",
    "MEASURE_ASSUMED",
    "MIXED_UNIT",
    "NEAR_COPY",
    "NO_TIMELINE",
    "OUTSIDE_SCOPE",
    "PairDimension",
    "DataLimit",
    "PairFitness",
    "RARE_EVENT",
    "SCALE_OUTSIDE",
    "SCALE_SHIFT",
    "SensitivityKind",
    "SensitivityRequest",
    "TIME_TIERS",
    "Timeline",
    "UNIT_BREAK",
    "WorkingOutcome",
]

ClaimSource = Literal["file", "codebook", "document", "researcher", "code", "model"]
ClaimStatus = Literal["confirmed", "proposed", "unknown"]
FindingCategory = Literal["conformance", "completeness", "plausibility"]
ClaimCeiling = Literal["causal", "association", "descriptive"]
SensitivityKind = Literal[
    "missing_not_at_random", "suspect_code", "extreme_values", "unconfirmed_rule"
]

CAUSAL: ClaimCeiling = "causal"
ASSOCIATION: ClaimCeiling = "association"
DESCRIPTIVE: ClaimCeiling = "descriptive"
#: The kinds of finding a later stage reads by name, each the ``check_id`` of its ``Finding``.
FLOOR_CEILING = "floor_ceiling"
NEAR_COPY = "near_copy"
RARE_EVENT = "rare_event"
SCALE_SHIFT = "scale_shift"
UNIT_BREAK = "unit_break"
MIXED_UNIT = "mixed_unit"
OUTSIDE_SCOPE = "outside_scope"
MEASURE_ASSUMED = "measure_assumed"
SCALE_OUTSIDE = "scale_outside"
#: The ``kind`` of a data check that says a column may leak the outcome.
LEAKAGE_FLAG = "leakage_flag"
#: The tiers of the timeline the dataset stage publishes, earliest first.
TIME_TIERS = ("before", "concurrent", "after")
#: How far each ceiling lets a claim go; a higher rank goes further.
CEILING_RANK: dict[str, int] = {DESCRIPTIVE: 0, ASSOCIATION: 1, CAUSAL: 2}
#: The sides of a ``PairFitness`` that must all be ``ok`` for a causal ceiling. ``generalisation``
#: is not one of them: it says who a result reaches, not whether it holds.
INTERNAL_DIMENSIONS = (
    "timing",
    "measurement",
    "sample_strength",
    "missing",
    "positivity",
    "cluster",
)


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


class MeasurementTiming(_Fact):
    """A timing inquiry with an explicit reference column, independent of the question map."""

    reference: str = Field(min_length=1)
    columns: dict[str, Claim]
    asked: bool = False
    question: str = Field(default="", exclude_if=lambda value: not value)
    answer_ref: str | None = Field(default=None, exclude_if=lambda value: value is None)


class Timeline(_Fact):
    """When each column was fixed: ``tiers`` from earliest to latest, one tier claim per column."""

    tiers: list[str] = Field(min_length=1)
    columns: dict[str, Claim] = Field(default_factory=dict)
    measurement_timing: list[MeasurementTiming] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )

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
        against a shared timeline, or the researcher confirmed this relative order directly."""
        relative = self.relative_time(first, second)
        if (
            relative is not None
            and relative.source == "researcher"
            and relative.status == "confirmed"
        ):
            return relative.value == "before"
        a, b = self.columns.get(first), self.columns.get(second)
        if a is None or b is None or a.status != "confirmed" or b.status != "confirmed":
            return False
        return self.tiers.index(str(a.value)) < self.tiers.index(str(b.value))

    def relative_time(self, column: str, reference: str) -> Claim | None:
        """The latest researcher reading for this exact comparison; else the order their answers
        give through a chain of comparisons; else a proposal."""
        claims = []
        reverse = {"before": "after", "after": "before", "concurrent": "concurrent"}
        for inquiry in self.measurement_timing:
            if inquiry.reference == reference and column in inquiry.columns:
                claims.append(inquiry.columns[column])
            elif inquiry.reference == column and reference in inquiry.columns:
                claim = inquiry.columns[reference]
                claims.append(claim.model_copy(update={"value": reverse.get(str(claim.value))}))
        answered = [claim for claim in claims if claim.source == "researcher"]
        if answered:
            return answered[-1]
        if chained := self._chained(column, reference):
            return Claim(source="researcher", status="confirmed", value=chained)
        proposed = [claim for claim in claims if claim.status == "proposed"]
        return proposed[-1] if proposed else None

    def placed_by_answer(self, column: str) -> bool:
        """Whether a confirmed answer of the researcher orders ``column`` against another."""
        return any(column in pair for pair in self._stated())

    def _stated(self) -> dict[tuple[str, str], str]:
        """The researcher's confirmed comparisons, ``(column, reference)`` to the word, the
        latest answer on a pair replacing any earlier one."""
        found: dict[tuple[str, str], str] = {}
        for inquiry in self.measurement_timing:
            for column, claim in inquiry.columns.items():
                if claim.source != "researcher":
                    continue
                found.pop((column, inquiry.reference), None)
                found.pop((inquiry.reference, column), None)
                if claim.status == "confirmed" and claim.value is not None:
                    found[column, inquiry.reference] = str(claim.value)
        return found

    def _chained(self, column: str, reference: str) -> str | None:
        """``before``, ``concurrent`` or ``after`` when the stated comparisons give that order of
        ``column`` against ``reference``; None when they do not, or contradict each other."""
        links: dict[str, list[tuple[str, int]]] = {}
        for (a, b), word in self._stated().items():
            step = {"before": 1, "concurrent": 0, "after": -1}[word]
            links.setdefault(a, []).append((b, step))
            links.setdefault(b, []).append((a, -step))
        # walk forward in time only (steps 0 and 1) so a chain never mixes two directions
        found: set[str] = set()
        for start, end, strict in ((column, reference, "before"), (reference, column, "after")):
            seen = {(start, False)}
            queue = [(start, False)]
            while queue:
                node, later = queue.pop()
                if node == end:
                    found.add(strict if later else "concurrent")
                for other, step in links.get(node, []):
                    state = (other, later or step == 1)
                    if step >= 0 and state not in seen:
                        seen.add(state)
                        queue.append(state)
        if len(found) != 1:
            return None
        return found.pop()

    def after_any(self, column: str, others: Iterable[str]) -> bool:
        """Whether a confirmed order puts ``column`` after one of ``others``."""
        return any(self.precedes(other, column) for other in others)

    @classmethod
    def of_snapshot(cls, snapshot: Mapping[str, Any]) -> "Timeline":
        """The timeline a saved snapshot carries; a snapshot without one orders nothing."""
        raw = snapshot.get("timeline")
        return cls.model_validate(raw) if raw else NO_TIMELINE


#: What a snapshot without a timeline says of time: no column is ordered before another.
NO_TIMELINE = Timeline(tiers=["unordered"])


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
    # The three below are left out when empty, so a finding saved before they existed keeps the
    # hash its lock pinned.
    #: The sentence code wrote about the finding, for a report to print.
    text: str = Field(default="", exclude_if=lambda value: not value)
    #: A ``scale_shift``: the levels of the second column that mark the rows in another unit. A
    #: ``gated_missing``: the levels of the second column at which the first never has a value.
    levels: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: A ``unit_break``: the value of the second column where the first one changes.
    cut: float | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A ``gated_missing``: a model's plain reading of why the first column is empty at those
    #: levels. It is a reading, never a fact; code checked that it names both columns and the
    #: levels and holds no number the finding lacks.
    explanation: str = Field(default="", exclude_if=lambda value: not value)


class PairDimension(_Fact):
    """One side of the fitness of a pair."""

    status: Literal["ok", "limited", "unknown"]
    reason: str = ""


class DataLimit(_Fact):
    """One limit of the data as a record: the rule that raised it, its ``kind`` (``measurement``,
    ``covariates``, ``allocation``, ``plan_requirement``), what it is about (``subject``: columns,
    a pair as ``exposure/outcome``, ``allocation``), its default ``text`` and ``settled_by``, the
    later record that settles or rewords it (``measurement``, ``plan.covariates``,
    ``split.allocation``, ``plan.programs``). A reader that holds that record re-evaluates the
    limit. ``arms`` are the row counts of the two groups of the weakest comparison, on an
    allocation limit."""

    rule: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    text: str = Field(min_length=1)
    settled_by: str = Field(min_length=1)
    arms: list[int] | None = None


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
    #: A comparison nominated by an exploration lead, with no confirmatory fitness assessment.
    exploratory_lead_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # the smallest effect the rows that confirm detect for this pair, at the alpha and power of the
    # split, in the unit named by ``mde_unit``; None while no count of the pair's rows is recorded
    mde: float | None = Field(default=None, exclude_if=lambda value: value is None)
    mde_unit: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _order_before_cause(self) -> Self:
        if self.claim_ceiling == "causal" and self.timing.status != "ok":
            raise ValueError("a pair whose time order is not settled has no causal ceiling")
        return self


ConfirmationKind = Literal[
    "na_word",
    "key_meaning",
    "order_coding",
    "column_order",
    "column_time",
    "outcome_floor",
    "suspect_code",
]


class Confirmation(_Fact):
    """An answer the researcher gave that only confirms a suggestion: what a word read as missing
    means in a column, what a key column means, the numbers of ordered labels, whether a column's
    labels have an order and which, when a column was recorded relative to the exposure. It names
    the file
    it was given on (``sha256`` of the primary source), so a later run on the same file reuses it
    and a run on another file asks again."""

    kind: ConfirmationKind
    column: str = Field(min_length=1)
    #: What was confirmed: ``{"word", "answer"}``, ``{"meaning"}``, ``{"labels"}`` or, for a
    #: ``column_order``, ``{"status": "confirmed", "labels": [...]}`` (lowest first) or
    #: ``{"status": "not_ordered"}``; for a ``column_time``, ``{"tier": ...}``, one of the tiers
    #: of the timeline or ``unknown``; for an ``outcome_floor``, ``{"status": "keep" | "exclude",
    #: "earlier": [...]}``: whether the 0s of an outcome that an earlier column of its group
    #: measured above 0 are real scores (keep) or missing values (exclude); for a ``suspect_code``,
    #: ``{"values": {"0": "keep" | "missing"}}``: whether each value far from the rest of the
    #: column, on a column of the question, is a real value or a code for a missing one.
    answer: dict[str, Any] = Field(default_factory=dict)
    sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    at: str = Field(min_length=1)  # the day it was given, ISO 8601
    #: True when this run reused the answer an earlier run on the same file recorded.
    earlier: bool = False
    #: The run where the researcher gave the answer, kept on every later reuse of it; None when
    #: this run asked it or the run is not known.
    from_run_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


class WorkingOutcome(ContractModel):
    """The column an open case explored as its outcome, and who stands behind it: ``agent`` when the
    researcher has not answered the question that fixes it, ``researcher`` once they approved it.
    It is a working choice for exploring, not the question of the study."""

    column: str = Field(min_length=1)
    by: Literal["agent", "researcher"]


class Lead(_Fact):
    """A relation found while exploring, for the hypothesis stage to weigh: a column whose relation
    with the column of a finding beats the noise bar of shuffles on the exploration rows. It is
    exploratory: it changes no verdict and no value, and the confirmation rows never shaped it.
    ``call`` is the table operation that computes it again from the snapshot."""

    id: str = Field(min_length=1)
    kind: Literal["relation"] = "relation"
    label: Literal["exploratory"] = "exploratory"
    # the finding whose column the search started from; a lead the agent recorded for the
    # researcher's question has none
    finding_id: str | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None
    )
    target: str = Field(min_length=1)
    column: str = Field(min_length=1)
    p_value: float = Field(ge=0, le=1)
    noise_bar: float = Field(ge=0, le=1)  # the p value chance gives the best of the candidates
    n: int = Field(ge=0)  # exploration rows that hold both columns
    candidates: int = Field(ge=1)  # columns the search tested, which the bar pays for
    call: dict[str, Any] = Field(default_factory=dict)
    mask_digest: str | None = Field(default=None, exclude_if=lambda value: value is None)
    recipe_hash: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The other end of the question's pair (the exposure when ``target`` is the outcome, the
    #: outcome otherwise) and the column's relation with it, read the same way: a column that
    #: relates to both ends can confound the comparison. Left out when it could not be read.
    other_end: str | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None
    )
    other_p_value: float | None = Field(
        default=None, ge=0, le=1, exclude_if=lambda value: value is None
    )
    other_noise_bar: float | None = Field(
        default=None, ge=0, le=1, exclude_if=lambda value: value is None
    )
    other_n: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    #: The largest standardised mean difference of the column between the arms of the exposure,
    #: on the exploration rows: how unevenly this candidate confounder is spread across them.
    exposure_smd: float | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    #: The columns held fixed when the agent states the relation holds only given them, and the
    #: relation of the column with ``target`` given those columns, read on the exploration rows by
    #: ``given_call`` (the operation ``partial_association``): the share of the variance the given
    #: columns leave that the column explains, its F-test p value and the rows used.
    given: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    given_p_value: float | None = Field(
        default=None, ge=0, le=1, exclude_if=lambda value: value is None
    )
    given_partial_r2: float | None = Field(
        default=None, ge=0, le=1, exclude_if=lambda value: value is None
    )
    given_n: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    given_call: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    given_not_computed: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Why the agent holds it bears on the researcher's question (a possible selection or effect
    #: modifier), and how far it stands; the numbers above are the computation's, never these words.
    why: str | None = Field(default=None, exclude_if=lambda value: value is None)
    uncertainty: str | None = Field(default=None, exclude_if=lambda value: value is None)


class SensitivityRequest(_Fact):
    """A doubt about the values of a column that code cannot settle: the values stay, and the later
    stages run the analysis both ways."""

    id: str = Field(min_length=1)
    column: str = Field(min_length=1)
    kind: SensitivityKind
    reason: str = Field(min_length=1)
    anomaly_id: str | None = None
    # a suspect_code doubt: the code, in the digits the dataset stage found it (a negative code
    # with its sign), so a later stage finds its rows without the anomaly list
    value: str | None = None
    # an extreme_values doubt: robust spreads from the median beyond which a value counts as far,
    # the distance the dataset stage's check used, so a later stage leaves out the same rows
    distance: float | None = Field(default=None, gt=0)
    # an unconfirmed_rule doubt: the kind and the params of the range or levels rule, so a later
    # stage leaves out the rows that break it; left out when empty, so a request saved before this
    # field existed keeps the hash its lock pinned
    rule: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
