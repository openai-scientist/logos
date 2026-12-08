"""The records of a rapid review: protocol, search log, PRISMA flow, screening, cards, appraisals
and the evidence map. Code fills every count; a model fills only the judged fields."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

#: The workspace object a review round writes when the stage budget cut it short: why, and how
#: many cards and appraisals it left pending. Empty once a round ends with nothing pending.
REVIEW_LIMIT = "review_limit"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExclusionReason(StrEnum):
    """The fixed reasons a record may be excluded for."""

    wrong_population = "wrong_population"
    wrong_exposure = "wrong_exposure"
    wrong_outcome = "wrong_outcome"
    wrong_design = "wrong_design"
    not_empirical = "not_empirical"
    no_abstract = "no_abstract"
    out_of_date_range = "out_of_date_range"
    language = "language"
    retracted = "retracted"
    #: The researcher left the record out at a screening check; their note says why.
    researcher = "researcher"


class NotScreenedReason(StrEnum):
    """Why code left a found record out of the screening. Each is a gap of the review."""

    #: The round already screened ``max_screened_per_round`` records: the top hits of every
    #: query came first.
    round_cap = "round_cap"
    #: The run's token budget left no room for another batch, so screening stopped.
    budget = "budget"
    #: The agent scoped screening to the records needed for its scientific question.
    deferred = "deferred"


class GapType(StrEnum):
    no_studies = "no_studies"
    conflicting = "conflicting"
    only_cross_sectional = "only_cross_sectional"
    not_in_this_population = "not_in_this_population"
    high_risk_of_bias = "high_risk_of_bias"
    #: Set by code: the cell has cards but no effect number, or only a dichotomised one.
    magnitude_shape = "magnitude_shape"
    #: Tagged by a model on a gap it explains, with a stored card of the cell: the concept is
    #: measured in different ways or weakly.
    measurement = "measurement"
    #: Tagged by a model, with a stored card of the cell: the average effect is known, not how it
    #: differs between groups.
    heterogeneity = "heterogeneity"
    #: Tagged by a model, with a stored card of the cell: no mechanism, or a theory not tried in
    #: this setting.
    theory = "theory"


#: The one word set of the gap types: what each says of the map cells that carry it, after a
#: count of them ("3 map cells ..."). Every place that renders a gap type reads this.
GAP_WORDS: dict[GapType, str] = {
    GapType.no_studies: "map cells hold no included study",
    GapType.conflicting: "map cells hold studies whose results disagree",
    GapType.only_cross_sectional: (
        "map cells rest on cross-sectional studies only, which cannot show the order of events"
    ),
    GapType.not_in_this_population: (
        "map cells hold studies of another population than the one this review asks about"
    ),
    GapType.high_risk_of_bias: (
        "map cells rest on studies a quick appraisal of the abstract judged at high risk of bias"
    ),
    GapType.magnitude_shape: (
        "map cells have cards but no effect number, or only a dichotomised one"
    ),
    GapType.measurement: "map cells measure the concept in different ways or weakly",
    GapType.heterogeneity: (
        "map cells know the average effect but not how it differs between groups"
    ),
    GapType.theory: "map cells have no mechanism, or a theory not tried in this setting",
}


class Design(StrEnum):
    """Study designs, strongest first."""

    rct = "rct"
    quasi_experimental = "quasi_experimental"
    cohort = "cohort"
    case_control = "case_control"
    cross_sectional = "cross_sectional"
    qualitative = "qualitative"
    other = "other"


DESIGN_ORDER: tuple[Design, ...] = tuple(Design)

RISK_OF_BIAS_LABEL = (
    "Rapid appraisal: one quick judgment from the abstract, not a validated risk-of-bias tool."
)

Direction = Literal["positive", "negative", "null", "mixed"]
#: A comparison of groups or conditions, a relation along a measure, or a level with no relation.
EffectKind = Literal["contrast", "association", "descriptive"]
OutcomeGood = Literal["up", "down", "neither"]
Screener = Literal["first", "second", "third", "user"]


# -- protocol -------------------------------------------------------------------------------------


class Concept(_Record):
    """One exposure or outcome of the question: the axis label of the evidence map. ``columns``
    are the DatasetSnapshot dictionary columns that measure it (empty when the data has none)."""

    key: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str
    columns: list[str] = Field(default_factory=list)
    #: English words the field uses for the concept (at most five): synonyms, the mechanism, an
    #: indirect relation. Code composes the search strings of the protocol from these terms alone.
    terms: list[str] = Field(default_factory=list, max_length=5)


class Peco(_Record):
    #: The kind of person the question is about, as the field names it (for example "secondary
    #: school students"). The only part of the population that excludes a record.
    kind_of_person: str = Field(
        description="The kind of person the question is about, as the field names it, with no "
        "country, school, course or table (for example 'secondary school students'). A paper "
        "about another kind of person is the only one excluded for its population."
    )
    #: Where or in which group the researcher's own rows sit (for example "learning Portuguese in
    #: Portugal"). A comment for the relevance note; it never excludes a record.
    stratum: str = Field(
        "",
        description="Optional: the stratum of the researcher's own table (a country, a course, a "
        "school). It is a comment: it may colour a relevance note and never excludes a paper.",
    )
    exposure: str
    comparator: str
    outcome: str

    @model_validator(mode="before")
    @classmethod
    def _plain_population(cls, data: Any) -> Any:
        """A protocol stored with one ``population`` string reads as its ``kind_of_person``."""
        if isinstance(data, dict) and "population" in data:
            rest = {k: v for k, v in data.items() if k != "population"}
            if "kind_of_person" in data:
                return rest
            return {"kind_of_person": data["population"], **rest}
        return data

    @computed_field  # type: ignore[prop-decorator]
    @property
    def population(self) -> str:
        """The kind of person and, when given, the stratum in brackets: the one string this field
        always held, kept in the stored shape so a reader of the base sees what it saw before."""
        return f"{self.kind_of_person} ({self.stratum})" if self.stratum else self.kind_of_person


class StopRule(_Record):
    """Coverage references recorded in the locked protocol. The agent decides when to stop."""

    min_studies_per_cell: int = Field(ge=1)
    max_rounds: int = Field(ge=1)


class Lens(_Record):
    """A search string the agent writes itself, beside the strings code composes from the concepts:
    a new way to look at a cell, for example by the mechanism that produces a column that no
    topical paper describes. It says which cell it serves and why."""

    string: str = Field(min_length=3)
    #: A cell label when useful. Empty or a label outside the map is valid for a wider lens.
    cell: str = ""
    why: str = Field(min_length=1)


class Protocol(_Record):
    """Each edit is a new version; screening starts only on a locked version."""

    version: int = Field(ge=1)
    question: str
    peco: Peco
    exposures: list[Concept] = Field(min_length=1)
    outcomes: list[Concept] = Field(min_length=1)
    inclusion: list[str] = Field(min_length=1)
    exclusion: list[str] = Field(min_length=1)
    sources: list[str] = Field(min_length=1)
    #: Composed by code from the terms of the concepts, then the strings of the lenses.
    search_strings: list[str] = Field(min_length=1)
    #: The agent's own strings (``Lens``); they are part of ``search_strings``.
    lenses: list[Lens] = Field(default_factory=list, exclude_if=lambda lenses: not lenses)
    year_min: int = 0
    #: Why this version differs from the one before; empty on the first version, required for an
    #: edit made after screening began.
    amendment_reason: str = ""
    locked: bool = False
    #: Set by code for a brief; left out for a protocol without one.
    stop_rule: StopRule | None = Field(None, exclude_if=lambda rule: rule is None)


# -- search ---------------------------------------------------------------------------------------


class SearchEntry(_Record):
    """One query sent to one source, as PRISMA-S reports it."""

    round: int = Field(ge=1)
    query: str
    source: str
    date: str  # ISO date the query ran
    #: Records the source returned for the query, at most ``limit``.
    hits: int = Field(ge=0)
    #: The most records the query asked of the source; ``hits`` equal to it means the source may
    #: have had more.
    limit: int = Field(0, ge=0)
    #: Why the source failed for this query; empty when it answered (a true zero has no error).
    error: str = ""
    #: The records the source returned for the query, found before or in this round; left out
    #: when empty, so an entry stored before the field existed reads the same.
    record_ids: list[str] = Field(default_factory=list, exclude_if=lambda ids: not ids)


class Record(_Record):
    """One unique paper found by the search."""

    record_id: str
    title: str
    abstract: str = ""
    year: int = 0
    doi: str = ""
    #: Whether a source reports the work as retracted; code excludes such a record.
    is_retracted: bool = False
    found_in_round: int = Field(ge=1)
    #: What the source's own record says about the work, kept so a reference can be written from
    #: it. A field the source did not give stays empty, and an empty one is left out so a record
    #: stored before these fields existed reads the same.
    authors: list[str] = Field(default_factory=list, exclude_if=lambda names: not names)
    venue: str = Field("", exclude_if=lambda text: not text)
    volume: str = Field("", exclude_if=lambda text: not text)
    issue: str = Field("", exclude_if=lambda text: not text)
    pages: str = Field("", exclude_if=lambda text: not text)
    #: The source's own publication type, as it words it (``journal-article``, ``preprint``).
    type: str = Field("", exclude_if=lambda text: not text)
    url: str = Field("", exclude_if=lambda text: not text)
    #: Where the source says an open-access copy can be read: the only place the full-text step
    #: asks, and only for an included record.
    oa_url: str = Field("", exclude_if=lambda text: not text)


class ReviewMethod(_Record):
    """How deep the review went: the setting, the screeners per record, the rounds, the sources
    and, in plain sentences, what it did not do."""

    depth: Literal["brief", "systematic"]
    #: Screeners who decide a record with an abstract: one in a brief; two in a systematic review
    #: (on every record or a share of them, as ``screening_dual_limit`` sets).
    screeners: int = Field(ge=1)
    rounds_allowed: int = Field(ge=1)
    rounds_run: int = Field(ge=0)
    sources_asked: list[str] = Field(default_factory=list)
    #: Each source that failed for at least one query, with its last error.
    sources_failed: dict[str, str] = Field(default_factory=dict)
    not_done: list[str] = Field(default_factory=list)
    coverage_gaps: list[dict[str, Any]] = Field(default_factory=list, exclude_if=lambda x: not x)


class Prisma(_Record):
    """The PRISMA 2020 flow; ``check_prisma`` proves the counts add up."""

    identified: int = Field(ge=0)
    duplicates_removed: int = Field(ge=0)
    screened: int = Field(ge=0)
    excluded: int = Field(ge=0)
    included: int = Field(ge=0)
    excluded_by_reason: dict[ExclusionReason, int] = Field(default_factory=dict)
    #: ``identified`` split by the source that returned the records (before deduplication).
    identified_by_source: dict[str, int] = Field(default_factory=dict)
    #: Unique records that code left out of the screening, with the reason: the PRISMA 2020 box
    #: of records removed before screening. Once screening is done, the unique records are the
    #: screened plus the not screened ones.
    not_screened: int = Field(0, ge=0)
    not_screened_by_reason: dict[NotScreenedReason, int] = Field(default_factory=dict)
    #: Of the screened records, those that no source gave an abstract for, judged on the title
    #: alone; left out when zero. Such a record is never included. One whose title fits the
    #: criteria is excluded with the reason ``no_abstract`` (kept, not read in full), so
    #: ``excluded_by_reason["no_abstract"]`` is a part of this count, not a second count of it;
    #: the rest were excluded on their title for another reason.
    title_only: int = Field(0, ge=0, exclude_if=lambda count: not count)
    #: Of the included records, those the screener kept for a purpose other than a cell of the
    #: question (a mechanism, a rival explanation, a method, a new hypothesis), each with the
    #: reason it gave; left out when zero. They are included and counted, never dropped.
    included_without_cell: int = Field(0, ge=0, exclude_if=lambda count: not count)
    #: Of the excluded and the included records, those whose final decision is the researcher's,
    #: made at a screening check against the screeners' decision (PRISMA 2020 separates the
    #: records a person excluded from those a tool excluded); left out when zero.
    excluded_by_researcher: int = Field(0, ge=0, exclude_if=lambda count: not count)
    included_by_researcher: int = Field(0, ge=0, exclude_if=lambda count: not count)
    #: How the review was run and what it did not do; set in the published base, left out in the
    #: workspace.
    method: ReviewMethod | None = Field(None, exclude_if=lambda method: method is None)


# -- screening ------------------------------------------------------------------------------------


class NotScreened(_Record):
    """A found record that code left out of the screening, and why."""

    record_id: str
    reason: NotScreenedReason


class ScreeningDecision(_Record):
    record_id: str
    screener: Screener
    include: bool
    #: The screener's confidence that the record meets the inclusion criteria, 0 to 1.
    score: float = Field(ge=0, le=1)
    reason: ExclusionReason | None = None  # required when ``include`` is false
    #: The cells of the question (``exposure_key x outcome_key``) an included record bears on.
    cells: list[str] = Field(default_factory=list, exclude_if=lambda cells: not cells)
    #: Why an included record is kept when it bears on no cell: the mechanism, rival explanation,
    #: method or hypothesis it can open, in the screener's words. An included record has a cell
    #: or a purpose.
    purpose: str = Field("", exclude_if=lambda text: not text)


class Screening(_Record):
    """Every decision on one record and the final one. A record with an abstract has two
    independent decisions (a sample of them in a large review); a disagreement adds a third
    screener."""

    record_id: str
    #: The record's title, kept so the screened base can be audited without the record list; left
    #: out on a screening stored before the field existed.
    title: str = Field("", exclude_if=lambda text: not text)
    #: The protocol version the record was screened against; an amendment of the eligibility
    #: criteria screens it again.
    protocol_version: int = Field(1, ge=1)
    decisions: list[ScreeningDecision] = Field(min_length=1)
    #: Kept so that a stored screening of an earlier version still loads; always false now.
    near_threshold: bool = False
    #: The record has no abstract, so one screener read its title alone. It is never included:
    #: one the title fits is kept as not read in full, with the reason ``no_abstract``.
    title_only: bool = False
    include: bool
    reason: ExclusionReason | None = None


def researcher_decision(screening: Screening) -> ScreeningDecision | None:
    """The researcher's own decision on the record, made at a screening check; None when the
    screeners' decision stands."""
    last = screening.decisions[-1]
    return last if last.screener == "user" else None


def overruled(screening: Screening, decision: ScreeningDecision) -> Screening:
    """``screening`` with the researcher's ``decision`` as the final one, stored last. When the
    screeners already decided the same way, the screening is returned without it: the researcher's
    decision is kept only where it changes the result."""
    screeners = [d for d in screening.decisions if d.screener != "user"]
    final = screeners[-1]
    kept = final.include and not screening.title_only
    if decision.include == kept:
        unread = screening.title_only and final.include
        return screening.model_copy(
            update={
                "decisions": screeners,
                "include": kept,
                "reason": ExclusionReason.no_abstract if unread else final.reason,
            }
        )
    return screening.model_copy(
        update={
            "decisions": [*screeners, decision],
            "include": decision.include,
            "reason": None if decision.include else decision.reason,
        }
    )


def kept_for(screening: dict[str, Any]) -> tuple[list[str], str]:
    """The cells and the purpose a stored screening kept its record for: those of the decisions
    that included it. Empty for a record that was excluded or screened before cells were asked."""
    if not screening.get("include"):
        return [], ""
    said = [d for d in screening.get("decisions") or [] if d.get("include")]
    cells = list(dict.fromkeys(c for d in said for c in d.get("cells") or []))
    purpose = next((d["purpose"] for d in reversed(said) if d.get("purpose")), "")
    return cells, purpose


# -- cards and appraisal --------------------------------------------------------------------------


class Quoted(_Record):
    """A filled field and the source's own words behind it; both empty when not reported."""

    value: str | None = None
    quote: str | None = None


class Effect(_Record):
    exposure: str  # a Concept key of the protocol
    outcome: str  # a Concept key of the protocol
    measure: str  # for example "odds ratio", "mean difference", "correlation"
    value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    #: What happens to the outcome as the study measured it when ``exposure_text`` rises or is
    #: present.
    direction: Direction
    quote: str  # every number above appears in it
    #: The study's own words for the exposure and the outcome of this result, from the abstract.
    #: Empty on an effect stored before the fields existed, and left out then.
    exposure_text: str = Field("", exclude_if=lambda text: not text)
    outcome_text: str = Field("", exclude_if=lambda text: not text)
    #: True when ``exposure_text`` names the low end, the absence or the failure of the exposure
    #: concept ("low grades", "failing a course" for grades), so the concept rises as it falls.
    #: Left out when false.
    exposure_low_end: bool = Field(False, exclude_if=lambda low: not low)
    kind: EffectKind | None = Field(None, exclude_if=lambda kind: kind is None)
    #: The column of the exposure concept that measures ``exposure_text``; None when none does.
    exposure_column: str | None = Field(None, exclude_if=lambda column: column is None)
    #: Which way of ``outcome_text`` is good for those studied.
    outcome_good: OutcomeGood | None = Field(None, exclude_if=lambda good: good is None)
    #: The unit or scale of ``value`` as the abstract words it ("mm Hg", "per standard
    #: deviation"); None when the abstract states none. Copied from the abstract.
    unit: str | None = Field(None, exclude_if=lambda text: text is None)
    #: The group this result is about when it is a part of the study's population ("girls",
    #: "adults over 60"), copied from the abstract; None when it is the whole study.
    result_population: str | None = Field(None, exclude_if=lambda text: text is None)
    #: Whether ``value`` is on the same scale as the table's column of the exposure and the
    #: column of the outcome, as the agent judged it from the units the task lists; None when
    #: there is no value or the units give no ground. The card keeps the value as the study
    #: reports it; a synthesis converts it on its own, only for the effects its agent names.
    same_scale_as_table: bool | None = Field(None, exclude_if=lambda flag: flag is None)


_OPPOSITE: dict[str, Direction] = {"positive": "negative", "negative": "positive"}


def concept_direction(effect: Effect) -> Direction:
    """What happens to the outcome as the exposure concept rises: the study's direction, turned
    over when the study words the exposure as its low end."""
    if effect.exposure_low_end:
        return _OPPOSITE.get(effect.direction, effect.direction)
    return effect.direction


def direction_std(effect: Effect) -> Direction | None:
    """The direction of an effect read on the good side of its outcome as the exposure concept
    rises, so that fewer deaths and better recovery count the same way, and "low grades raise
    dropout" counts as "higher grades lower it": positive means the exposure goes with a better
    outcome. A descriptive result relates nothing, so it has none. Without a good side the
    direction stays as the concept direction."""
    if effect.kind == "descriptive":
        return None
    direction = concept_direction(effect)
    if effect.outcome_good == "down":
        return _OPPOSITE.get(direction, direction)
    return direction


class Card(_Record):
    card_id: str
    record_id: str
    scope: Literal["abstract", "full_text"] = "abstract"
    #: Why the agent read this record deeply (its kind and its reason); empty for an abstract card.
    deep_reason: str = Field("", exclude_if=lambda text: not text)
    extraction_reason: str = Field("", exclude_if=lambda text: not text)
    population: Quoted = Field(default_factory=Quoted)
    setting: Quoted = Field(default_factory=Quoted)
    design: Quoted = Field(default_factory=Quoted)
    sample_size: Quoted = Field(default_factory=Quoted)
    #: The theory or mechanism the study says it rests on, in its own words; empty when it names
    #: none.
    theory: Quoted = Field(default_factory=Quoted)
    effects: list[Effect] = Field(default_factory=list)


class Appraisal(_Record):
    card_id: str
    design: Design
    risk_of_bias: Literal["low", "some_concerns", "high"]
    #: Whether the study's population is the protocol's population.
    population_match: bool
    reason: str
    label: Literal["rapid appraisal"] = "rapid appraisal"


Support = Literal["supports", "partial", "no"]


class EffectSupport(_Record):
    """Whether the quote of one effect supports what its card says."""

    #: The position of the effect in the card, counted from 1.
    effect: int = Field(ge=1)
    verdict: Support
    reason: str


class QuoteSupport(_Record):
    """The support check of one card. A check that did not run says why in ``gap``; it is a known
    risk of the card, never a reason to drop it."""

    card_id: str
    checked: bool
    effects: list[EffectSupport] = Field(default_factory=list)
    gap: str = ""


class EffectConcept(_Record):
    """Whether one effect measures the concepts its card files it under."""

    #: The position of the effect in the card, counted from 1.
    effect: int = Field(ge=1)
    verdict: Literal["same", "narrower", "indirect", "different"]
    reason: str
    #: An indirect effect whose magnitude can also apply to the review's question.
    size_transferable: bool | None = None


class ConceptMatch(_Record):
    """The concept check of one card. A check that did not run says why in ``gap``; its effects
    stay placed."""

    card_id: str
    checked: bool
    effects: list[EffectConcept] = Field(default_factory=list)
    gap: str = ""


# -- evidence map ---------------------------------------------------------------------------------


class ColumnPair(_Record):
    """One exposure column x outcome column of a cell: the unit of a gap. The outcome column is
    only that of the concept, since an effect names its exposure column alone."""

    exposure_column: str
    outcome_column: str
    card_ids: list[str] = Field(default_factory=list)
    study_count: int = Field(0, ge=0)
    directions: dict[str, int] = Field(default_factory=dict)
    gaps: list[GapType] = Field(default_factory=list)


class MapCell(_Record):
    """One exposure x outcome cell, built by code from the cards, appraisals and protocol. A cell
    is what the search covers; a gap is one of its ``pairs``."""

    exposure: str
    outcome: str
    card_ids: list[str] = Field(default_factory=list)
    #: Cards with a result the concept check judged to measure another construct than this cell's
    #: concepts. They are related studies the researcher can read: counted in no ``study_count``
    #: and no direction vote. The judge's reason and the quote are in the stored concept check and
    #: on the card. Left out when none.
    related_card_ids: list[str] = Field(default_factory=list, exclude_if=lambda ids: not ids)
    #: Cards of this cell with a result the concept check judged to measure the same construct
    #: another way or by an intervention. They are counted like any card of the cell and read as
    #: indirect evidence. Left out when none.
    indirect_card_ids: list[str] = Field(default_factory=list, exclude_if=lambda ids: not ids)
    study_count: int = Field(ge=0)
    #: The cards by direction on the good side of the outcome; a card with only descriptive results
    #: is not counted.
    directions: dict[str, int] = Field(default_factory=dict)
    #: True when more of the cell's effects call a fall of the outcome good than a rise; left out
    #: when false.
    falling_is_good: bool = Field(False, exclude_if=lambda falling: not falling)
    #: True when the good side proposed for the outcome column differs from the one the cell's
    #: cards call good. The cell is then not flipped; the researcher is told the direction is
    #: unclear. Left out when false.
    direction_unclear: bool = Field(False, exclude_if=lambda unclear: not unclear)
    strongest_design: Design | None = None
    #: Cards of the cell by risk-of-bias level, from the rapid appraisal.
    risk_of_bias: dict[str, int] = Field(default_factory=dict)
    #: Share of the cell's appraised cards whose population is not the protocol's original
    #: population; None when no card of the cell is appraised.
    population_mismatch_share: float | None = None
    #: True when the snapshot measures both concepts, None when no snapshot was given.
    testable: bool | None = None
    #: Sources that returned hits, without an error, for a search string that names the cell;
    #: None when no search log was given.
    sources_answered: int | None = None
    #: True when one of those pages was full, so the search saw only part of the literature; None
    #: when no search log was given.
    search_capped: bool | None = None
    #: Records those pages returned that have no screening (left out by the round cap or the token
    #: budget); None when the log or the build holds no record ids.
    unscreened: int | None = None
    unextracted: int = Field(0, ge=0, exclude_if=lambda count: not count)
    gaps: list[GapType] = Field(default_factory=list)
    #: A ceiling the cell's evidence cannot rise above, set by code from the strongest design and
    #: the downgrades named in ``certainty_reasons``; None for a cell with no study. It is not a
    #: GRADE rating: nothing here is judged from a full text.
    certainty: Literal["high", "moderate", "low", "very_low"] | None = None
    certainty_reasons: list[str] = Field(default_factory=list)
    #: The downgrades the researcher judged not serious at a certainty check, each
    #: ``{"reason": ..., "note": ...}``: they no longer lower ``certainty`` and are no longer in
    #: ``certainty_reasons``. Left out when none.
    certainty_lifted: list[dict[str, str]] = Field(
        default_factory=list, exclude_if=lambda lifted: not lifted
    )
    #: The column pairs of the cell; left out when the concepts list no columns.
    pairs: list[ColumnPair] = Field(default_factory=list, exclude_if=lambda pairs: not pairs)


#: What the direction counts of the map and its cells mean, printed with every map.
DIRECTION_BASIS = (
    "Each count is a number of cards. A card is read on the good side of its outcome: positive "
    "means the outcome moves to its good side when the exposure rises or is present, negative "
    "that it moves to its bad side, null no change, mixed that the card's effects disagree. "
    "Where a fall of the outcome is good (falling_is_good), a fall of the outcome counts "
    "positive; the direction of the effect as the study measured it is on the card."
)


class EvidenceMap(_Record):
    #: How to read every ``directions`` count of the cells.
    direction_basis: str = DIRECTION_BASIS
    cells: list[MapCell]
    #: What ``risk_of_bias`` in the cells is: a quick judgment from the abstract, not a tool.
    risk_of_bias_label: str = RISK_OF_BIAS_LABEL
    #: Share of all appraised cards whose population is not the protocol's original population.
    population_mismatch_share: float | None = None
    #: Cards with no effect. They cannot be placed in a cell, so a cell with no placed card is not
    #: called empty while any of them exists.
    unplaced_card_ids: list[str] = Field(default_factory=list)
    #: What restricts the review, written by code when the hand-off is built (empty in the
    #: workspace).
    restrictions: list[str] = Field(default_factory=list)
