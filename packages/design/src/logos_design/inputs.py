"""The Design Input Standard (``logos.design-input/1.0``): what an experiment design needs from the
stages before it, defined from the methods the nine steps follow, not from what those stages hand
on today.

One document holds four parts:

- ``data``: the data version and what each column is (Datasheets for Datasets, Gebru et al. 2021;
  REFORMS module on data, Kapoor et al. 2024), when each column is known relative to time zero
  (target trial emulation, Hernán & Robins 2016; leakage, Kapoor & Narayanan 2023), the sealed
  part and every look at the outcome (preregistration of secondary data, Van den Akker et al. 2021)
  and the limits the data carries.
- ``hypotheses``: one entry per hypothesis, with the attributes of an estimand (ICH E9 Revision 1:
  population, treatment or contrast, variable, intercurrent events, population-level summary), the
  direction and the result that would refute it (falsification), the causal assumptions as a
  diagram with the confounders named (Tennant et al. 2021), the rivals with how each could be told
  apart, the published effects and a suggested smallest difference with its basis (Lakens, Scheel &
  Isager 2018), and where the hypothesis came from (theory, literature, or a look at these data).
- ``researcher``: what the researcher knew of the data and who acts on the result.
- ``constraints``: the time budget and the level the Project Manager requires.

``required_gaps`` says what stops a design from being made; what else a plan still lacks is read
off the plan itself (``parts.received``, its problems and its review)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from logos_data.objects import TOO_LATE
from logos_data.statements import (
    SETTLED,
    Moment,
    Status,
    before_groups,
    before_outcome,
    in_words,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

from logos_design.model import (
    Diagram,
    Exposure,
    Groups,
    Intercurrent,
    PriorEffect,
    QuestionType,
    RowFilter,
    SesoiBasis,
)

SCHEMA = "logos.design-input/1.0"


class _Doc(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- data -----------------------------------------------------------------------------------------

ColumnKind = Literal[
    "numeric", "binary", "categorical", "ordinal", "date", "text", "id", "unknown"
]  # fmt: skip
ColumnRole = Literal[
    "outcome", "exposure", "candidate_predictor", "covariate", "id", "time", "unit_key", "weight",
    "other",
]  # fmt: skip
#: When a column is known, relative to time zero (the moment the unit enters the study, or the
#: moment a prediction is made).
Measured = Literal["before_time_zero", "at_time_zero", "after_time_zero", "at_outcome", "unknown"]


class Timing(_Doc):
    """When a column was measured, as it was known when the plan was made
    (``logos_data.statements``): a copy, so what is said later changes no plan."""

    value: Moment | None
    status: Status
    words: str
    source: str


class ColumnSpec(_Doc):
    name: str = Field(min_length=1)
    meaning: str = Field(description="What the column measures, in plain words")
    kind: ColumnKind
    unit: str | None = Field(default=None, description="The unit of a number, or its scale")
    levels: list[str] = Field(default=[], description="The levels of a categorical column")
    role: ColumnRole
    measured: Measured
    #: what is known of its time, with whose words say it; ``measured`` is read off it
    timing: Timing | None = Field(default=None, exclude_if=lambda value: value is None)
    forbidden_reason: str | None = Field(
        default=None, description="Why the column may not be used (leaks the outcome, law, consent)"
    )
    sensitive: bool = False
    missing_share: float | None = Field(default=None, ge=0, le=1)


class SealSpec(_Doc):
    method: str = Field(min_length=1, description="random, by time, by unit")
    rows: int = Field(ge=0)
    opened: bool = Field(description="Whether any outcome on the sealed rows was ever read")


class LookSpec(_Doc):
    """One look at the outcome: what was read, on which rows, how."""

    columns: list[str] = Field(description="The columns read with the outcome; empty: the table")
    part: Literal["exploration", "sealed", "all"]
    kind: Literal["profile", "relation", "model"]
    at: str | None = Field(default=None, description="ISO date")
    note: str = ""


class LimitSpec(_Doc):
    id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    text: str = Field(min_length=3)
    columns: list[str] = []


class DataPart(_Doc):
    workspace_id: str = Field(min_length=1, description="The data Workspace the platform pins")
    clean_version_id: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rows: int = Field(ge=1)
    source: str | None = Field(
        default=None, description="Where the data come from, and the licence"
    )
    unit: str | None = Field(default=None, description="What one row is (a student, a visit)")
    unit_keys: list[str] = Field(default=[], description="Columns that identify a unit with rows")
    one_row_per_unit: bool | None = Field(
        default=None, description="Each unit has exactly one row (no repeated units)"
    )
    time_zero: str | None = Field(
        default=None, description="When a unit enters the study, or when a prediction is made"
    )
    time_order_column: str | None = None
    dictionary: list[ColumnSpec] = Field(min_length=1)
    sealed: SealSpec | None = None
    looks: list[LookSpec] = []
    limitations: list[LimitSpec] = []

    def column(self, name: str) -> ColumnSpec | None:
        return next((c for c in self.dictionary if c.name == name), None)


# --- hypotheses ----------------------------------------------------------------------------------

Claim = Literal["descriptive", "associational", "predictive", "exploratory"]
Direction = Literal[
    "increase", "decrease", "differ", "no_difference", "below_size", "above_minus_size", "none"
]  # fmt: skip


class Population(_Doc):
    text: str = Field(min_length=3, description="Who the result speaks for")
    eligibility: list[RowFilter] = Field(default=[], description="Row filters that define it")


class Outcome(_Doc):
    column: str = Field(min_length=1)
    positive_class: Any = None
    horizon: str | None = Field(default=None, description="When the outcome is read")


class ColumnSet(_Doc):
    """One set of columns of a comparison of nested sets (``Decisions.feature_sets``)."""

    id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    label: str = Field(min_length=1, max_length=80)
    columns: list[str] = Field(min_length=1)


class Contrast(_Doc):
    """What is compared: two groups, more against less of an amount, models or arms of one factor,
    components of a pipeline."""

    kind: Literal["groups", "amount", "models", "arms", "components", "feature_sets", "none"]
    groups: Groups | None = None
    exposure: Exposure | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="kind amount: the numeric exposure, and the step its answer is given for",
    )  # fmt: skip
    arms: list[str] = Field(default=[], description="Arms of the standard, such as model:svm")
    sets: list[ColumnSet] = Field(
        default=[], description="Nested sets of columns one model reads, smallest first"
    )
    text: str = Field(min_length=3, description="The comparison in plain words")


class Confounder(_Doc):
    name: str = Field(min_length=1, description="A column, or a cause not in the data")
    measured: bool
    reason: str = Field(min_length=3, description="Why it causes both the exposure and outcome")


class RivalCheck(_Doc):
    """How the plan tells a rival apart: a column it adjusts for or restricts on, an outcome the
    exposure cannot change, or (``model``) another model run on the same folds (``arm``, an arm
    of the standard such as model:random_forest)."""

    kind: Literal["adjust_for", "restrict", "negative_control_outcome", "model", "none"]
    column: str | None = None
    filter: RowFilter | None = None
    arm: str | None = None


class RivalSpec(_Doc):
    """Another explanation the design must answer: tell it apart (``check``) or say why not
    (``why_not``). ``id``, ``source`` and ``prediction`` are copied by code from the question
    stage: where it was named (a rival hypothesis, the question's rivals, a threat) and what it
    predicts instead."""

    statement: str = Field(min_length=5)
    check: RivalCheck = RivalCheck(kind="none")
    id: str | None = None
    source: Literal["hypothesis", "question", "threat", "design"] | None = None
    prediction: str | None = None
    why_not: str | None = Field(default=None, min_length=3)


class SesoiSuggestion(_Doc):
    value: float = Field(gt=0)
    basis: SesoiBasis
    source: str = Field(min_length=3)


class Origin(_Doc):
    kind: Literal["theory", "literature", "exploration"]
    looks: list[int] = Field(default=[], description="Indices of data.looks it came from")


class TestAsked(_Doc):
    """How the question stage asked for the hypothesis to be judged, in its own words: what is
    computed, what supports it, what leaves it undecided, what each result changes."""

    quantity: str = ""
    supports: str = ""
    undecided: str = ""
    decision: str = ""


class QuestionAsked(_Doc):
    """What the question stage handed on for this hypothesis, copied by code from its snapshot,
    never by whoever fills in the design fields: the plan is read against it before it is locked
    (``parts.received``). ``claim_kind``: the question's family; ``level``: ``exploratory`` when
    the hypothesis was stated after looking and no unseen row is left for it;
    ``confirm_on``: the rows its answer is read on;
    ``direction``: which way it predicts (``> 0``, ``< 0``, ``!= 0``, ``≈ 0``,
    ``< size``, ``> -size``); ``answered_when``:
    the question's criterion of done; ``confounders``: the causes of the question's causal sketch
    that point into both an exposure and the outcome. Empty: the question named none."""

    claim_kind: str | None = None
    level: Literal["confirmatory", "exploratory"] | None = None
    #: the question can claim no more than this, whatever the data allow
    ceiling: Literal["explore"] | None = Field(default=None, exclude_if=lambda value: value is None)
    confirm_on: str | None = None
    outcome: str | None = None
    population: str | None = None
    contrast: str | None = None
    answered_when: str | None = None
    rivals: list[str] = []
    confounders: list[str] = []
    direction: str | None = None
    #: the size that matters the question stage set, in its own metric
    sesoi: float | None = None
    #: its unit, and who or what gave it, in the question stage's words
    sesoi_unit: str | None = Field(default=None, exclude_if=lambda value: value is None)
    sesoi_source: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: set when the researcher gave it themselves; without it nothing says whose it was
    sesoi_given_by: Literal["researcher"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: set when it is a difference in the unit the outcome's column holds, whatever words name it
    sesoi_as_recorded: Literal[True] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: the columns whose groups or amount the question compares
    compared: list[str] = Field(default=[], exclude_if=lambda value: not value)
    #: of an input made before ``ColumnSpec.timing``: the columns said to be known too late
    known_after: list[str] = Field(default=[], exclude_if=lambda value: not value)
    #: for an effect question whose data source says the exposure was assigned at random: each
    #: exposure column with the source's own words (``parts.claim_of``)
    assigned: dict[str, str] = Field(default={}, exclude_if=lambda value: not value)
    #: what the kept studies found of the size and of the causes, in the review's words
    earlier_studies: list[str] = Field(default=[], exclude_if=lambda value: not value)


class HypothesisSpec(_Doc):
    """One target of the design: a hypothesis, or (``kind="question"``) the question itself when
    the question stage handed on none, as a describe or measure question does. A question makes
    no prediction and names no refuting result: it says when it is answered (``answered_when``).
    Its design is held to the same plan, seal and record as a hypothesis's."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        json_schema_extra={
            "if": {"properties": {"kind": {"const": "question"}}, "required": ["kind"]},
            "then": {
                "required": ["answered_when"],
                "not": {"anyOf": [{"required": ["prediction"]}, {"required": ["falsification"]}]},
            },
            "else": {"required": ["prediction", "falsification"]},
        },
    )

    kind: Literal["hypothesis", "question"] = "hypothesis"
    id: str = Field(min_length=1)
    statement: str = Field(min_length=5)
    question_type: QuestionType
    claim: Claim
    primary: bool = True
    population: Population
    outcome: Outcome | None = None
    contrast: Contrast
    direction: Direction
    prediction: str | None = Field(
        default=None, min_length=3, description="What the hypothesis expects to see"
    )
    falsification: str | None = Field(
        default=None, min_length=3, description="The result that would refute it"
    )
    answered_when: str | None = Field(
        default=None, min_length=3, description="A question: when it counts as answered"
    )
    summary_measure: str | None = Field(default=None, description="A metric of the standard")
    intercurrent: list[Intercurrent] = []
    confounders: list[Confounder] = []
    mediators: list[str] = []
    colliders: list[str] = []
    diagram: Diagram | None = None
    rivals: list[RivalSpec] = []
    prior_evidence: list[PriorEffect] = []
    sesoi_suggestion: SesoiSuggestion | None = None
    origin: Origin
    mechanism: str | None = None
    test: TestAsked | None = Field(default=None, exclude_if=lambda value: value is None)
    asked: QuestionAsked | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _target(self) -> HypothesisSpec:
        if self.kind == "hypothesis" and (self.prediction is None or self.falsification is None):
            raise ValueError("a hypothesis names its prediction and the result that refutes it")
        if self.kind == "question":
            if self.prediction is not None or self.falsification is not None:
                raise ValueError("a question makes no prediction: hand on a hypothesis instead")
            if self.answered_when is None:
                raise ValueError("a question says when it counts as answered (answered_when)")
        return self


# --- researcher and constraints ------------------------------------------------------------------


class Researcher(_Doc):
    prior_knowledge: str = Field(
        min_length=3, description="What the researcher knew of the data before (or 'nothing else')"
    )
    intended_use: str | None = Field(default=None, description="Who acts on the result, and how")
    conflicts: str | None = None


class Constraints(_Doc):
    compute_minutes: int | None = Field(default=None, ge=1)
    level_required: Literal["exploration", "confirmation"] | None = None
    deadline: str | None = None


class DesignInput(_Doc):
    schema_id: Literal["logos.design-input/1.0"] = Field(SCHEMA, alias="schema")
    produced_by: str = Field(min_length=1, description="The stage or person that wrote it")
    produced_at: str = Field(min_length=1, description="ISO time")
    data: DataPart
    hypotheses: list[HypothesisSpec] = Field(min_length=1)
    researcher: Researcher
    constraints: Constraints = Constraints()

    def hypothesis(self, hid: str) -> HypothesisSpec | None:
        return next((h for h in self.hypotheses if h.id == hid), None)


# --- what is missing ------------------------------------------------------------------------------


class InputGap(_Doc):
    field: str
    message: str


COMPARATIVE = ("compare_groups", "compare_methods", "ablation", "predict", "forecast")


def required_gaps(doc: DesignInput, hid: str) -> list[InputGap]:
    """What the document lacks for hypothesis ``hid`` that no design can be made without. Shape
    and types are the model's to check."""
    h = doc.hypothesis(hid)
    if h is None:
        return [InputGap(field="hypotheses", message=f"No hypothesis {hid!r} in the input.")]
    gaps: list[InputGap] = []

    def gap(field: str, message: str) -> None:
        gaps.append(InputGap(field=field, message=message))

    names = {c.name for c in doc.data.dictionary}
    if h.question_type not in ("cluster", "explore"):
        if h.outcome is None:
            gap("hypotheses.outcome", "Name the outcome column.")
        elif h.outcome.column not in names:
            gap("hypotheses.outcome",
                f"The outcome {h.outcome.column!r} is not in the data dictionary.")  # fmt: skip
    if h.question_type in COMPARATIVE and h.contrast.kind == "none":
        gap("hypotheses.contrast",
            "A comparison needs what is compared: groups, models, arms or components.")  # fmt: skip
    if h.question_type == "compare_groups":
        groups, exposure = h.contrast.groups, h.contrast.exposure
        if not (groups or exposure):
            gap("hypotheses.contrast.groups",
                "A comparison of groups needs the two sides as row filters; a relation with an "
                "amount needs contrast.kind amount and contrast.exposure with its column.")
        sides = {f.column for f in groups.a + groups.b} if groups else set()
        sides |= {exposure.column} if exposure and not groups else set()
        for name in sorted(sides - names):
            gap("hypotheses.contrast.groups",
                f"The side column {name!r} is not in the data dictionary.")  # fmt: skip
    return gaps


# --- from the input to what a design reads ------------------------------------------------------

def family_key(doc: DesignInput) -> str:
    """The key of the hypotheses one document hands on together: the same document, the same key
    (a short digest of its content; never shown)."""
    import hashlib
    import json

    body = json.dumps(doc.model_dump(mode="json", by_alias=True), sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def family_of(doc: DesignInput) -> Any:
    """The hypotheses of the document, as the family of every design made from it; None when the
    document holds one hypothesis."""
    from logos_design.model import FamilyFacts, FamilyMember

    if len(doc.hypotheses) < 2:
        return None
    return FamilyFacts(
        key=family_key(doc),
        members=[
            FamilyMember(id=h.id, statement=h.statement, primary=h.primary, claim=h.claim)
            for h in doc.hypotheses
        ],
    )


def in_unit_of(question: Any, doc: dict[str, Any]) -> Any:
    """``question`` with its outcome in the unit the input ``doc`` gives its column now."""
    outcome = (question.hypothesis or {}).get("outcome") or {}
    unit = next((c.get("unit") for c in doc["data"]["dictionary"]
                 if c["name"] == outcome.get("column")), None)  # fmt: skip
    if not unit or unit == outcome.get("unit"):
        return question
    return question.model_copy(
        update={"hypothesis": {**question.hypothesis, "outcome": {**outcome, "unit": unit}}}
    )


def question_of(doc: DesignInput, hid: str, object_id: str | None = None, version: int = 1) -> Any:
    """The question a design made from the input serves: the hypothesis, labelled as an input
    the platform did not check against the question stage (``object_id``: the input pinned)."""
    from logos_design.model import QuestionFacts

    h = doc.hypothesis(hid)
    assert h is not None
    hypothesis = h.model_dump(mode="json")
    spec = doc.data.column(h.outcome.column) if h.outcome else None
    if spec is not None and spec.unit:  # what a size is read in, for a difference of averages
        hypothesis["outcome"]["unit"] = spec.unit
    return QuestionFacts(
        family=family_of(doc),
        object_id=object_id or f"input:{h.id}",
        version=version,
        status="committed",
        external=True,
        question_type=h.question_type,
        text=h.statement,
        looked="after" if h.origin.kind == "exploration" else "before",
        max_claim=h.claim,
        why_matters=doc.researcher.intended_use,
        rivals=[r.statement for r in h.rivals],
        hypothesis=hypothesis,
    )


def _time(spec: ColumnSpec) -> tuple[bool, bool]:
    """Whether a column is known too late, and whether its time is settled. A time somebody said
    or a source shows settles it; one an assistant took for granted leaves it open."""
    if spec.timing is None:  # typed in, or of an older input
        return spec.measured in TOO_LATE, spec.measured != "unknown"
    before = before_outcome(spec.timing.value)
    settled = spec.timing.status in SETTLED and before is not None
    return settled and not before, settled


def tightened(data: Any, doc: DesignInput) -> Any:
    """The data facts with what the input's dictionary adds: a column known too late is measured
    after the outcome, a column with a reason not to use it is forbidden, a column whose time is
    not settled has an open timing question. A time the dictionary settles closes the question
    the data stage left open, in its limitation too; a column the data stage held back is never
    freed."""
    columns = []
    outcome = data.outcome
    late = {c for h in doc.hypotheses if h.asked for c in h.asked.known_after}
    for c in data.columns:
        if c.name in late and c.name != outcome:
            c = c.model_copy(update={"measured_after_outcome": True})
        spec = doc.data.column(c.name)
        if spec is None or c.name == outcome:
            columns.append(c)
            continue
        too_late, settled = _time(spec)
        columns.append(
            c.model_copy(
                update={
                    "measured_after_outcome": c.measured_after_outcome
                    or (too_late and spec.role != "outcome"),
                    "forbidden": c.forbidden or spec.forbidden_reason is not None,
                    "sensitive": c.sensitive or spec.sensitive,
                    "timing_open": not settled
                    and (c.timing_open or spec.role not in ("id", "other")),
                }
            )
        )
    limits = []
    for x in data.limitations:
        if x.kind == "timing_open":
            left = [c for c in x.columns if not ((s := doc.data.column(c)) and _time(s)[1])]
            if not left:
                continue
            said = f"{x.text.partition(': ')[0]}: {', '.join(left)}"
            x = x if left == x.columns else x.model_copy(update={"columns": left, "text": said})
        limits.append(x)
    return data.model_copy(update={"columns": columns, "limitations": limits})


def _answer_of(spec: ColumnSpec) -> Any:
    """What is known of a covariate's time, and no more: one there before the groups were set is
    not changed by them; of any other nobody said whether it is."""
    from logos_design.model import VariableAnswer

    if spec.timing is None:
        before = "yes" if spec.measured == "before_time_zero" else "unknown"
        before = "no" if spec.measured in TOO_LATE else before
    else:
        before = before_groups(spec.timing.value) if _time(spec)[1] else "unknown"
    return VariableAnswer(
        column=spec.name, before=before,
        changed_by_exposure="no" if before == "yes" else "unknown",
    )  # fmt: skip


def against_the_word(d: Any, when: Mapping[str, Any]) -> list[str]:
    """The columns the plan answers for otherwise than a person or a source did, with their words.
    ``when``: what stands in the project now on when each column was measured."""
    out = []
    for a in d.variables:
        made = when.get(a.column)
        told = before_groups(made.value) if made and made.status in SETTLED else "unknown"
        if told not in ("unknown", a.before):
            out.append(f"{a.column}: {in_words(made)} (“{made.words}”); the plan says "
                       f"before = {a.before}")  # fmt: skip
    return out


def prefilled(doc: DesignInput, hid: str, offered: list[str]) -> tuple[Any, list[dict[str, Any]]]:
    """The decisions a design starts from, and the proposals it starts with. The researcher's own
    words (the population, the events, what they knew) go into the decisions; the hypothesis
    stage's suggestions (the smallest difference, a metric not offered) stay proposals the
    researcher uses or not."""
    from logos_design.model import Decisions, FeatureSet, VariableAnswer

    h = doc.hypothesis(hid)
    assert h is not None
    sealed = doc.data.sealed is not None and doc.data.sealed.rows > 0 and not doc.data.sealed.opened
    sealed = sealed or (h.asked is not None and h.asked.confirm_on == "unseen rows")
    level = doc.constraints.level_required or (
        "confirmation" if h.origin.kind != "exploration" or sealed else "exploration"
    )
    variables = [
        _answer_of(spec)
        for c in h.confounders
        if c.measured and (spec := doc.data.column(c.name)) is not None
    ]
    variables += [
        VariableAnswer(column=m, before="no", changed_by_exposure="yes")
        for m in h.mediators
        if doc.data.column(m) is not None
    ]
    variables += [
        VariableAnswer(column=m, before="no", changed_by_exposure="yes", changed_by_outcome="yes")
        for m in h.colliders
        if doc.data.column(m) is not None
    ]
    metric = h.summary_measure if h.summary_measure in offered else None
    groups, rows = h.contrast.groups, h.population.eligibility
    if groups is not None:  # what defines the population selects the rows of both sides
        groups = groups.model_copy(update={
            side: [*held, *(f for f in rows if f.key() not in {x.key() for x in held})]
            for side, held in (("a", groups.a), ("b", groups.b))
        })  # fmt: skip
    decisions = Decisions(
        level=level,
        outcome=h.outcome.column if h.outcome else None,
        primary_metric=metric,
        groups=groups,
        exposure=None if h.contrast.groups else h.contrast.exposure,
        arms=list(h.contrast.arms),
        feature_sets=[FeatureSet(**c.model_dump()) for c in h.contrast.sets]
        if h.contrast.kind == "feature_sets"
        else [],
        full_against_baseline=h.contrast.kind == "feature_sets",
        variables=variables if h.question_type == "compare_groups" else [],
        population=h.population.text,
        intercurrent=list(h.intercurrent),
        known_before=doc.researcher.prior_knowledge,
        sesoi_basis=h.sesoi_suggestion.basis if h.sesoi_suggestion else None,
        sesoi_source=h.sesoi_suggestion.source if h.sesoi_suggestion else None,
    )
    proposals: list[dict[str, Any]] = []
    if h.sesoi_suggestion is not None:
        proposals.append(
            {
                "field": "sesoi",
                "value": h.sesoi_suggestion.value,
                "why": f"Suggested by {doc.produced_by} ({h.sesoi_suggestion.basis}): "
                f"{h.sesoi_suggestion.source}",
            }
        )
    if h.summary_measure and metric is None:
        proposals.append(
            {
                "field": "primary_metric",
                "value": h.summary_measure,
                "why": f"The hypothesis names {h.summary_measure}, which the platform does not "
                "offer for this outcome: choose one it offers.",
            }
        )
    return decisions, proposals


def schema() -> dict[str, Any]:
    """The JSON Schema of the standard, for the stages that write it."""
    return DesignInput.model_json_schema(by_alias=True)
