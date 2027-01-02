"""The objects of a design: what it reads (``DataFacts``, ``QuestionFacts``), what the researcher
decides (``Decisions``) and what it hands on (``Protocol``).

Only the researcher writes ``Decisions``: what is compared, the outcome and its primary metric,
the smallest difference that matters, the level, and the plain answers about each variable from
which code derives its role. Everything else in a ``Protocol`` is filled by the standard, and
every filled field carries a ``Choice`` saying who set it, why, and what was not taken."""

from __future__ import annotations

from typing import Any, Literal

from logos_data.statements import NAMES_A_UNIT
from pydantic import BaseModel, ConfigDict, Field, model_validator

from logos_design.standard import ALPHA

QuestionType = Literal[
    "describe",
    "compare_groups",
    "predict",
    "compare_methods",
    "ablation",
    "cluster",
    "forecast",
    "explore",
]
#: Questions that compare configurations of models on the same splits (they include the
#: ablation: the full pipeline against the pipeline without each of its components).
MODEL_COMPARISONS = ("compare_methods", "ablation")
#: The level a design asks for; the data stage has a third, ``analysis``, between them.
Level = Literal["exploration", "confirmation"]
DataLevel = Literal["exploration", "analysis", "confirmation"]
OutcomeKind = Literal["binary", "continuous", "count", "categorical", "none"]
#: Who set a choice. ``platform``: filled in by code from the input or lowered to what the data
#: allow, and never decided by a person.
#: ``agent``: the assistant chose it and nobody was asked; ``agent_accepted``: it proposed the value
#: and the researcher approved it
SetBy = Literal["researcher", "standard", "agent", "agent_accepted", "deviation", "platform"]
Role = Literal["confounder", "mediator", "collider", "late", "unclear"]
#: What a result may be read as (ICH E9 Revision 1 estimand; Hernán 2019 on the three tasks).
ClaimKind = Literal["descriptive", "associational", "causal", "predictive", "exploratory"]
#: How an event after the start that changes what the outcome means is handled (ICH E9 Revision 1).
IntercurrentStrategy = Literal[
    "excluded", "treatment_policy", "composite", "while_observed", "hypothetical"
]
#: Where the smallest difference that matters comes from (Lakens, Scheel & Isager 2018).
SesoiBasis = Literal["literature", "practical", "resource", "convention"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _none(value: Any) -> bool:
    return value is None


def _empty(value: Any) -> bool:
    return not value


# --- what a design reads -------------------------------------------------------------------------


class ColumnFact(_Strict):
    """A column as the design sees it: its role in the data stage and whether it may be used.
    ``level`` is read by nothing: it stays for the plans locked with it."""

    name: str
    role: str | None = None
    forbidden: bool = False
    measured_after_outcome: bool = False
    timing_open: bool = False
    level: DataLevel = "confirmation"
    kind: Literal["continuous", "categorical"] | None = Field(default=None, exclude_if=_none)
    #: a column about a person that the law or fairness may forbid a decision to use (sex,
    #: age, nationality), as the hand-on's dictionary marks it; left out of the canonical JSON
    #: when false, so plans locked before it keep their hash
    sensitive: bool = Field(default=False, exclude_if=lambda v: not v)


class HandedRule(_Strict):
    kind: str
    columns: list[str] = []
    value: Any = None


def _names_a_unit(rule: HandedRule) -> bool:
    return isinstance(rule.value, dict) and rule.value.get("why") == NAMES_A_UNIT


class DataLimit(_Strict):
    """A limit the data version carries (handoff 1.3): a criterion not met when the study moved
    on, a finding kept as it is by decision, a check that could not run. No columns: the whole
    table."""

    id: str
    kind: str
    text: str
    columns: list[str] = []
    #: the rows a doubt is about, when its finding says it: those that meet every condition of any
    #: one list
    rows: list[list[RowFilter]] | None = Field(default=None, exclude_if=_none)


class Sealed(_Strict):
    """The rows the data stage sealed for confirmation. ``spent``: a look at the outcome already
    read them, by the official opening or with the whole table before the seal.
    ``fraction``, ``columns`` and ``exploration_rows`` say how the rows were split and how many
    the exploration part holds (left out when unknown, so a Protocol locked before them keeps
    its hash)."""

    method: str
    rows: int = Field(ge=0)
    spent: bool = False
    id: str | None = Field(default=None, exclude_if=_none)
    fraction: float | None = Field(default=None, exclude_if=_none)
    columns: list[str] = Field(default=[], exclude_if=_empty)
    exploration_rows: int | None = Field(default=None, ge=0, exclude_if=_none)


class Unmet(_Strict):
    """A condition of the data stage's confirmation level that does not hold, and why."""

    name: str
    why: str


class Converted(_Strict):
    """A column the data stage changed the unit of on some rows only: those past a bound."""

    column: str
    factor: float
    above: float | None = Field(default=None, exclude_if=_none)
    below: float | None = Field(default=None, exclude_if=_none)

    def said(self) -> str:
        """Which rows, as a reader knows them."""
        past = [f"{word} {v:,g}" for word, v in (("above", self.above), ("below", self.below))
                if v is not None]  # fmt: skip
        return f"the {self.column} values {' and '.join(past)}"


SealedState = Literal["unseen", "read_with_every_row", "opened"]


class LookFact(_Strict):
    """A look at the outcome the data stage recorded: which columns, on which part of the rows.
    ``check``: what read them, kept for a look that reached the sealed rows."""

    columns: list[str]
    part: Literal["all", "exploration", "sealed"]
    check: str | None = Field(default=None, exclude_if=_none)


class DataFacts(_Strict):
    """What the design reads from the data stage's handoff, frozen when it is pinned."""

    handoff_schema_version: str
    workspace_id: str
    data_version_id: str
    clean_version_id: str
    clean_sha256: str
    rows: int = Field(ge=0)
    outcome: str | None
    outcome_kind: OutcomeKind
    positive_class: Any = None
    columns: list[ColumnFact]
    constraints: list[HandedRule] = []
    readiness: DataLevel
    sealed: Sealed | None = None
    looks: list[LookFact] = []
    limitations: list[DataLimit] = Field(default=[], exclude_if=_empty)
    converted: list[Converted] = Field(default=[], exclude_if=_empty)
    #: the conditions of the confirmation level the data stage did not meet (handoff readiness)
    unmet: list[Unmet] = Field(default=[], exclude_if=_empty)
    published: bool
    published_revision: int | None = None
    publication_id: str | None = Field(default=None, exclude_if=_none)
    source_clean_sha256: str | None = Field(default=None, exclude_if=_none)

    def column(self, name: str) -> ColumnFact | None:
        return next((c for c in self.columns if c.name == name), None)

    def leaking(self) -> set[str]:
        """The columns no code of the study may read: every forbidden one but a name of the unit,
        which is no predictor yet says which rows belong together."""
        rules = [r for r in self.constraints if r.kind == "forbidden_column"]
        names = {c for r in rules if _names_a_unit(r) for c in r.columns}
        names -= {c for r in rules if not _names_a_unit(r) for c in r.columns}
        return {
            c.name for c in self.columns
            if (c.forbidden or c.measured_after_outcome) and c.name not in names
        }  # fmt: skip

    def sealed_state(self) -> SealedState | None:
        """Whether the outcome of the sealed rows was read, and how; None with no sealed rows. An
        opening of the sealed part comes before a look that read the whole table."""
        if self.sealed is None:
            return None
        parts = {x.part for x in self.looks}
        if "sealed" in parts or (self.sealed.spent and "all" not in parts):
            return "opened"
        return "read_with_every_row" if "all" in parts else "unseen"

    def sealed_seen(self) -> str:
        """Which looks read the sealed rows, in one sentence; empty when none did."""
        state = self.sealed_state()
        if state is None or state == "unseen":
            return ""
        by = dict.fromkeys(
            f"{x.check or 'a look'} ({', '.join(x.columns)})"
            for x in self.looks
            if x.part != "exploration" and x.columns
        )
        how = (
            "they were already opened"
            if state == "opened"
            else "looks that were not kept to the exploration rows read every row"
        )
        read = f"; the outcome was read by {', '.join(by)}" if by else ""
        return f"The sealed rows are no longer unseen: {how}{read}."

    def constrained(self, kind: str) -> list[HandedRule]:
        return [c for c in self.constraints if c.kind == kind]

    def file_order_only(self) -> bool:
        """Whether the rows keep their order only because the data stage kept the last rows of
        the file aside (columns drift along it): no column names the order and nobody declared
        it is time. A file sorted by its outcome drifts as one ordered in time does."""
        kept = self.constrained("keep_row_order")
        return (
            bool(kept)
            and not self.constrained("time_index")
            and not any(r.columns or r.value for r in kept)
        )


class FamilyMember(_Strict):
    """One hypothesis of the input document a design was made from."""

    id: str
    statement: str
    primary: bool = True
    claim: str | None = None


class FamilyFacts(_Strict):
    """The hypotheses one Design Input document hands on together. Each becomes its own design
    (its own rows, dry run and review); the primary ones are read as one family, so the chance of
    a false claim is held across them (EMA 2017 guideline on multiplicity; Rubin 2021)."""

    key: str
    members: list[FamilyMember] = Field(min_length=1)


class QuestionFacts(_Strict):
    """The question or hypothesis the design serves. ``external`` when typed in by hand while the
    question Workspace has none (labelled "external source, not checked")."""

    object_id: str
    version: int
    status: str
    external: bool = False
    question_type: QuestionType
    text: str = Field(min_length=1)
    looked: Literal["before", "after", "unknown"] = "unknown"
    max_claim: str | None = None
    why_matters: str | None = None
    rivals: list[str] = []
    #: The hypothesis as the Design Input Standard gave it (``inputs.HypothesisSpec``); left
    #: out when the design was not made from an input. ``input_gaps``: only on older plans.
    hypothesis: dict[str, Any] | None = Field(default=None, exclude_if=_none)
    input_gaps: list[dict[str, Any]] = Field(default=[], exclude_if=_empty)
    #: The hypotheses handed on with this one (the same input document), each its own design.
    family: FamilyFacts | None = Field(default=None, exclude_if=_none)


# --- what the researcher decides -----------------------------------------------------------------


class RowFilter(_Strict):
    column: str
    #: A blank cell satisfies none of them but ``is_missing``, which takes no value.
    op: Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "is_missing"]
    value: Any = None

    def said(self) -> str:
        if self.op == "is_missing":
            return f"{self.column} is missing"
        return f"{self.column} {self.op} {self.value}"

    def key(self) -> tuple[str, str, Any]:
        """The rows the condition keeps, however it is written: two filters with one key are the
        same. A list of one value is that value, a list has no order, and 15 is 15.0."""

        def form(v: Any) -> str:
            number = isinstance(v, int | float) and not isinstance(v, bool)
            return repr(float(v)).removesuffix(".0") if number else str(v).strip()

        op, value = self.op, self.value
        if op in ("in", "not_in") and isinstance(value, list):
            held = tuple(sorted({form(v) for v in value}))
            if len(held) != 1:
                return self.column, op, held
            return self.column, "==" if op == "in" else "!=", held[0]
        return self.column, op, form(value)

    def misfit(self) -> str | None:
        """Why the value does not fit the comparison; asked when a filter is set, not when a
        stored one is read."""
        if self.op in ("in", "not_in"):
            return None if isinstance(self.value, list) else f'"{self.op}" takes a list of values'
        if self.op == "is_missing":
            return None
        if self.op in ("==", "!="):
            return None if self.value is not None else f'"{self.op}" takes a value'
        try:
            float(self.value)
        except (TypeError, ValueError):
            return (
                f'"{self.op}" compares with a number: for a date, ask Data for a column that '
                "counts it (a year, the days since a start)"
            )
        return None


class Groups(_Strict):
    """The two sides of a comparison of groups, each a filter on the rows."""

    a: list[RowFilter] = Field(min_length=1)
    b: list[RowFilter] = Field(min_length=1)
    a_label: str = Field(min_length=1, max_length=80)
    b_label: str = Field(min_length=1, max_length=80)


class Exposure(_Strict):
    """An amount whose relation with the outcome is asked, in place of two groups: the change in
    the outcome for ``step`` more of ``column``. With no step the plan takes the distance from the
    first to the third quarter of its values on the exploration rows, or 1."""

    column: str = Field(min_length=1)
    step: float | None = Field(default=None, gt=0, description="How much more of it: 1")
    words: str | None = Field(
        default=None, min_length=1, max_length=80, exclude_if=_none,
        description="The step in words, read after 'each extra': hour of study",
    )  # fmt: skip
    step_from: Literal["stated", "quarters", "one"] = "stated"

    def more(self) -> str:
        """The step as a sentence says it."""
        if self.words:
            return f"each extra {self.words}"
        return f"each {self.step or 1:g} more of {self.column}"


class VariableAnswer(_Strict):
    """The plain answers about one variable, from which code derives its role."""

    column: str
    before: Literal["yes", "no", "unknown"]
    changed_by_exposure: Literal["yes", "no", "maybe", "unknown"]
    changed_by_outcome: Literal["yes", "no", "unknown"] = "unknown"


class Intercurrent(_Strict):
    """An event after the start that changes what the outcome means, and how it is handled."""

    event: str = Field(min_length=1)
    strategy: IntercurrentStrategy
    note: str = ""


class FeatureSet(_Strict):
    """One set of columns a model reads, in a comparison of nested sets: each set holds the one
    before it and adds columns, the same model and steps reading each."""

    id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    label: str = Field(min_length=1, max_length=80)
    columns: list[str] = Field(min_length=1)


class ForkOff(_Strict):
    """A robustness check the researcher leaves out, with the reason."""

    id: str
    reason: str = Field(min_length=1)


MissingMechanism = Literal["mcar", "mar", "mnar"]


class SubgroupAnswer(_Strict):
    """A subgroup the researcher declares before any result: a column measured before time
    zero, why the effect may differ in it, and which way."""

    column: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1)
    direction: str = ""


class RivalCheck(_Strict):
    """How the plan tells one rival explanation, or one doubt about the data, apart: the main
    analysis with ``column`` held equal (``adjust_for``), on the rows ``filter`` keeps
    (``restrict``), with ``column`` as an outcome the exposure cannot change
    (``negative_control_outcome``), or against ``arm`` of the matrix or a method of the design's own
    beside it (``model``). ``none``: nothing is tried, and ``why_not`` says why, or what the person
    answered. ``rival``: the id or words of one that was named; other words add one the design
    thought of."""

    rival: str = Field(min_length=1)
    kind: Literal["adjust_for", "restrict", "negative_control_outcome", "model", "none"]
    column: str | None = Field(default=None, exclude_if=_none)
    filter: RowFilter | None = Field(default=None, exclude_if=_none)
    arm: str | None = Field(default=None, exclude_if=_none)
    why_not: str | None = Field(default=None, min_length=3, exclude_if=_none)


class OwnMethod(_Strict):
    """One declared method outside the standard: a model or in-fold step the run function builds,
    or an ``estimator``, how a comparison of groups or a description gets its number and standard
    error, or a ``metric``, how a model's predictions are scored. ``code`` of an estimator or a
    metric is locked with the plan; ``columns``: what else an estimator reads."""

    id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    kind: Literal["model", "step", "estimator", "metric"]
    label: str = Field(min_length=1, max_length=120)
    learns: bool
    why: str = Field(min_length=1)
    code: str | None = Field(default=None, max_length=12_000, exclude_if=_none)
    columns: list[str] = Field(default=[], exclude_if=_empty)
    #: an estimator run beside the main one, as another reasonable way to the same number
    beside: bool = Field(default=False, exclude_if=lambda v: not v)
    #: a metric whose smaller value is the better one
    lower_is_better: bool = Field(default=False, exclude_if=lambda v: not v)


class Diagram(_Strict):
    """A causal diagram: nodes (measured: a column of the dictionary) and directed edges."""

    nodes: list[dict[str, Any]] = Field(min_length=2)
    edges: list[list[str]] = []


class PriorEffect(_Strict):
    source: str = Field(min_length=3, description="A DOI or a full citation")
    metric: str = Field(min_length=1)
    low: float
    high: float
    note: str = ""


class PlannedAnalysis(_Strict):
    """A secondary analysis the researcher locks with the plan: what it computes and on which
    rows, and why. It is run after the family is read, reported whatever it shows, and decides no
    hypothesis; locked before the outcome is read, it is no analysis added after the results."""

    id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    name: str = Field(min_length=3, max_length=160)
    what: str = Field(min_length=10, max_length=1200)
    why: str = Field(min_length=3, max_length=600)


class Decisions(_Strict):
    """The researcher's decisions. ``sesoi`` is ``None`` with ``sesoi_unknown`` when the
    researcher answered "I don't know"; ``target`` is the precision a description needs, or the
    stability a cluster must reach."""

    level: Level
    outcome: str | None = None
    primary_metric: str | None = None
    sesoi: float | None = Field(default=None, gt=0)
    sesoi_unknown: bool = False
    groups: Groups | None = None
    #: a relation with an amount, in place of ``groups``
    exposure: Exposure | None = Field(default=None, exclude_if=_none)
    arms: list[str] = []
    variables: list[VariableAnswer] = []
    features: list[str] = []
    horizon: int | None = Field(default=None, ge=1)
    target: float | None = Field(default=None, gt=0)
    # the estimand step: who the result speaks for, and the events that change what the outcome
    # means (each left out when unset, so decisions saved before them keep their hash)
    population: str | None = Field(default=None, exclude_if=_none)
    intercurrent: list[Intercurrent] = Field(default=[], exclude_if=_empty)
    # the rows step: what the researcher knew of the data before this plan (secondary data prereg)
    known_before: str | None = Field(default=None, exclude_if=_none)
    #: how the units came to be in their group, as the researcher tells it (a draw for each row,
    #: a choice of the ward): what decides which doubts about the comparison hold
    assignment: str | None = Field(default=None, exclude_if=_none)
    #: where chance put each row in its group and somebody said with what share: the share of the
    #: first group. The rows are then counted against it, as a draw that lost or moved rows shows
    drawn_share: float | None = Field(default=None, gt=0, lt=1, exclude_if=_none)
    # the rule step: where the smallest difference comes from, and the researcher's own forecast
    sesoi_basis: SesoiBasis | None = Field(default=None, exclude_if=_none)
    sesoi_source: str | None = Field(default=None, exclude_if=_none)
    forecast: float | None = Field(default=None, ge=0.01, le=0.99, exclude_if=_none)
    # the robustness step: the robustness checks the researcher leaves out
    forks_off: list[ForkOff] = Field(default=[], exclude_if=_empty)
    #: a comparison of methods over nested sets of columns, smallest first (one model)
    feature_sets: list[FeatureSet] = Field(default=[], exclude_if=_empty)
    #: the largest set is also compared with the constant baseline
    full_against_baseline: bool = Field(default=False, exclude_if=lambda value: not value)
    #: Why values are missing, as the researcher reads it (Sterne et al. 2009), with the reason.
    missing_mechanism: MissingMechanism | None = Field(default=None, exclude_if=_none)
    missing_reason: str | None = Field(default=None, exclude_if=_none)
    #: Subgroups declared before any result, each with its reason and direction.
    subgroups: list[SubgroupAnswer] = Field(default=[], exclude_if=_empty)

    #: how the plan tells the rivals apart, each a robustness check beside the main analysis
    rival_checks: list[RivalCheck] = Field(default=[], exclude_if=_empty)

    #: the causal diagram and the published effects, where the question gave none
    diagram: Diagram | None = Field(default=None, exclude_if=_none)
    prior_evidence: list[PriorEffect] = Field(default=[], exclude_if=_empty)

    own_methods: list[OwnMethod] = Field(default=[], exclude_if=_empty)
    own_method_confirmations: dict[str, str] = Field(default={}, exclude_if=_empty)
    #: Secondary analyses locked beside the main one (at most six), each reported, none deciding.
    planned_analyses: list[PlannedAnalysis] = Field(default=[], max_length=6, exclude_if=_empty)

    @property
    def exposed(self) -> list[str]:
        """The columns that say who is exposed, or how much."""
        if self.groups is not None:
            return [f.column for f in (*self.groups.a, *self.groups.b)]
        return [self.exposure.column] if self.exposure is not None else []

    @property
    def compared(self) -> list[str]:
        """The columns the two sides differ on: a condition both hold selects the rows."""
        if self.groups is None:
            return self.exposed
        a, b = ({f.key() for f in side} for side in (self.groups.a, self.groups.b))
        both = a & b
        return [f.column for f in (*self.groups.a, *self.groups.b) if f.key() not in both]

    @model_validator(mode="after")
    def _sesoi_or_unknown(self) -> Decisions:
        if self.sesoi is not None and self.sesoi_unknown:
            raise ValueError("a smallest difference and 'I don't know' cannot both be given")
        if len({m.id for m in self.own_methods}) != len(self.own_methods):
            raise ValueError("each own method needs a unique ID")
        if len({a.id for a in self.planned_analyses}) != len(self.planned_analyses):
            raise ValueError("each planned analysis needs a unique ID")
        return self


# --- what a design hands on ----------------------------------------------------------------------


class Alternative(_Strict):
    value: str
    why_not: str


class Choice(_Strict):
    field: str
    value: Any
    set_by: SetBy
    why: str
    alternatives: list[Alternative] = []


class Ceiling(_Strict):
    """The highest level the design may claim and on which rows a confirmation would run."""

    level: Level
    basis: Literal["sealed_part", "blind_all_rows"] | None
    reasons: list[str]
    #: what the data leave unknown, which the conclusion states beside its level
    conditions: list[str] = Field(default=[], exclude_if=_empty)


class Config(_Strict):
    id: str
    model: str
    steps: list[str] = []
    arm: str | None = None
    role: Literal["baseline", "compared", "reference", "estimate"]
    #: the columns this configuration reads, of ``Protocol.features``; none: every one
    columns: list[str] = Field(default=[], exclude_if=_empty)


class Validation(_Strict):
    scheme: str
    folds: int | None = None
    repeats: int | None = None
    origins: int | None = None
    resamples: int | None = None
    group_by: list[str] = []
    #: the columns of ``group_by`` name one unit together (a school and a pupil's number in it);
    #: else each names a kind of unit of its own, and rows that share any of them are alike
    group_together: bool = Field(default=False, exclude_if=_empty)
    time_by: list[str] = []
    sealed: bool = False
    blind: bool = False
    #: ``subset_first`` (exploration only): the configurations are screened on a
    #: subset of the development rows first; every screened-out one still counts.
    screening: str = "none"
    tuning: str
    learned_in_fold: list[str] = []
    locked_out: list[Alternative] = []


class Rule(_Strict):
    """The decision rule, fixed before any result: a template of the standard with its
    thresholds."""

    template: str
    sesoi: float | None = None
    target: float | None = None
    higher_is_better: bool = True
    #: a difference between groups of rows: a side is "higher" or "lower", never better
    groups: bool = Field(default=False, exclude_if=lambda v: not v)
    text: str
    #: How the rule's tests are read with the other primary hypotheses of the family (Holm,
    #: every one must hold, or separate questions): how a result is read, not what the dry run runs.
    family: str | None = Field(default=None, exclude_if=lambda v: v is None)

    def said(self) -> str:
        """The rule as a reader reads it: its text, then how it is read with the family."""
        return f"{self.text} {self.family}" if self.family else self.text


class Analysis(_Strict):
    primary_metric: str | None
    secondary_metrics: list[str] = []
    test: str
    multiplicity: str
    comparisons: int = Field(ge=0)
    rule: Rule
    sensitivity: list[str] = []


class Precision(_Strict):
    justification: str
    half_width: float | None = None
    enough: bool | None = None  # only in older plans: the width is read, not judged
    note: str


class Deviation(_Strict):
    field: str
    standard_value: Any
    value: Any
    reason: str = Field(min_length=1, max_length=4000)


class ExecutionContract(_Strict):
    """What Execution must hold to when it runs this design.

    The run function the agent writes returns predictions (or cluster labels) only; the platform
    scores them with its own read-only code, so no agent can change how it is scored. Every run
    records the fingerprint of its environment, and results are compared only within one
    fingerprint. Refinement is bounded by the standard's budgets."""

    run_returns: Literal["predictions", "cluster_labels", "platform_method"]
    scoring: Literal["platform"] = "platform"
    scorer_read_only: bool = True
    code_matches_protocol: bool = True
    environment_fingerprint: bool = True
    unseen_seeds_recheck: bool = False
    budgets: dict[str, int] = {}


class Finding(_Strict):
    """A problem as the record keeps it (``problems.Problem`` in stored form)."""

    code: str
    field: str
    message: str
    blocking: bool = True


class LeakItem(_Strict):
    """One item of the leakage checklist, read on the fitted pipeline (Kapoor & Narayanan 2023)."""

    code: str
    text: str
    status: Literal["pass", "fail", "warn", "not_applicable"]
    detail: str


class ConfigRun(_Strict):
    """One configuration in the dry run: whether it built, fitted and predicted, and how long one
    fold took."""

    id: str
    ok: bool
    folds: int = 0
    seconds: float = 0.0
    error: str | None = None
    line: int | None = None
    code: str | None = None


class DryRun(_Strict):
    """The dry run: the run function run on one split of the development rows with the outcome
    shuffled (a twin), so no result is seen. ``status``: passed, failed (it did not run),
    mismatch (it ran but does not do what the Protocol says) or leak (the leakage
    checklist failed)."""

    plan_hash: str
    run_function_sha256: str
    status: Literal["passed", "failed", "mismatch", "leak"]
    rows: int
    twin: bool = True
    configs: list[ConfigRun] = []
    leakage: list[LeakItem] = []
    problems: list[Finding] = []
    splits_total: int = 0
    estimate_seconds: float = 0.0
    budget_seconds: float = 0.0
    over_budget: bool = False
    scorer_verified: bool = False
    environment: dict[str, Any] = {}
    attempt: int = 1
    note: str = ""
    #: The primary metric of every fold of the twin, by configuration (the power step reads its
    #: noise). Left out when empty, so a dry run kept before it keeps its shape.
    twin_folds: dict[str, Any] = Field(default={}, exclude_if=_empty)
    #: The standard error of each comparison (``se``) from a rehearsal of the sealed scoring on
    #: ``rows`` development rows, scaled to ``sealed_rows``. The size of a difference is dropped.
    rehearsal: dict[str, Any] = Field(default={}, exclude_if=_empty)
    #: How often the interval of a comparison of groups leaves out the truth where the truth is
    #: known: made-up labels with no difference, and neighbouring rows made alike.
    calibration: dict[str, Any] = Field(default={}, exclude_if=_empty)
    #: What ran on what, so the result can be checked rather than believed: the data (Workspace,
    #: clean version and its sha256, part, rows, columns sent, the sha256 of the table the
    #: sandbox got, how the outcome was shuffled), the code (sha256 of the run function, the
    #: harness, the scorer and the plan) and where it ran (backend, image, network).
    provenance: dict[str, Any] = {}


class CritiqueItem(_Strict):
    """One item of the critique: what was checked, against which source, and how the
    researcher handled it. A blocking item (a level 1 rule) is fixed, never accepted as a limit."""

    id: str
    source: Literal["code", "critic"]
    ref: str
    text: str
    verdict: Literal["pass", "fix", "limit"]
    blocking: bool = False
    #: ``answered`` is how an older plan writes ``disagree``
    resolution: Literal["fixed", "disagree", "limit", "answered"] | None = None
    reason: str | None = None
    #: what more a point of the reviewer says (``logos_data.review.Point``), and who answered it;
    #: ``closed`` and ``why`` are the reviewer's word when it read the plan again
    where: str = Field(default="", exclude_if=_empty)
    harm: str = Field(default="", exclude_if=_empty)
    rule: str = Field(default="", exclude_if=_empty)
    by: str = Field(default="", exclude_if=_empty)
    closed: bool | None = Field(default=None, exclude_if=lambda v: v is None)
    why: str = Field(default="", exclude_if=_empty)


class Critique(_Strict):
    #: the answers are as they were given and ``closed`` is the reviewer's word. A plan from before
    #: kept a fix only once the reviewer had confirmed it, and turned any other into a limit
    by_point: bool = Field(default=False, exclude_if=lambda v: not v)
    plan_hash: str
    items: list[CritiqueItem] = []
    independent: bool = False
    model: str | None = None
    note: str = ""


class Estimand(_Strict):
    """The estimand step: what is estimated and in whom (ICH E9 Revision 1).
    The population, what varies and what
    it is compared with, the outcome, the measure and the population-level summary, the
    intercurrent events and the claim the result may carry."""

    claim: ClaimKind
    population: str
    unit: str
    exposure: str
    contrast: str
    outcome: str | None
    measure: str | None
    summary: str
    intercurrent: list[Intercurrent] = []
    level: Level
    direction: str | None = Field(default=None, exclude_if=_none)
    prediction: str | None = Field(default=None, exclude_if=_none)
    falsification: str | None = Field(default=None, exclude_if=_none)
    #: a question handed on without a hypothesis: when it counts as answered
    answered_when: str | None = Field(default=None, exclude_if=_none)


class VariableRow(_Strict):
    """The variables step: one column, how the plan uses it and why (adjustment or leakage)."""

    column: str
    use: Literal["outcome", "group", "feature", "adjust", "split_key", "excluded", "unused"]
    role: str | None = None
    #: against the exposure or the outcome; None for those two themselves
    timing: Literal["before", "after", "open", "unknown"] | None = Field(
        default=None, exclude_if=_none
    )
    ground: str
    by: Literal["researcher", "data_stage", "standard"]


class DataStrategy(_Strict):
    """The rows step: which rows answer the question, how they are split, what was seen before."""

    rows_total: int
    rows_used: int | None = None
    part: Literal["sealed_part", "blind_all_rows", "exploration_rows", "all_rows"]
    split: str
    looks: list[str] = []
    limitations: list[DataLimit] = []
    known_before: str | None = None
    declared: bool = False


class DagCheck(_Strict):
    """The variables step: the adjustment set read against the hypothesis's causal diagram (Tennant
    et al. 2021): what is wrong with the diagram, why the set does not block every backdoor path,
    and the instruments it adjusts for."""

    exposure: str
    outcome: str
    adjustment: list[str]
    problems: list[str] = []
    warnings: list[str] = []
    valid: bool


class Margin(_Strict):
    """The rule step: one smallest difference considered, and where it comes from."""

    value: float
    kind: Literal["literature_low", "literature_high", "suggested", "researcher", "detectable"]
    source: str


class IfThen(_Strict):
    """The analysis step: what code does when an analysis cannot run as planned, fixed before any
    result."""

    id: str
    signal: str
    action: str


class PowerPoint(_Strict):
    """At a true difference ``margin``: the chance the interval excludes zero (``power``), lies
    wholly beyond the smallest difference (``meaningful``) or wholly within it (``equivalent``)."""

    margin: float
    power: float
    meaningful: float | None = None
    equivalent: float | None = None


class Diagnosis(_Strict):
    """The power step: what the design can detect before it runs (MIDA diagnosands): the standard
    error of the main estimate, the smallest effect it detects with 80% power, the power at the
    smallest difference that matters and at margins around it."""

    method: Literal[
        "analytic", "simulated", "sealed_rehearsal", "twin_folds", "pending", "not_applicable"
    ]
    alpha: float = ALPHA
    se: float | None = None
    detectable: float | None = None
    power_at_sesoi: float | None = None
    #: The chance of 'practically equivalent' when there is no difference at all.
    equivalence_at_zero: float | None = None
    adequate: bool | None = None  # only in older plans: the power is read, not judged
    curve: list[PowerPoint] = []
    inputs: dict[str, Any] = {}
    note: str
    #: A comparison of models: the same curve with the noise of the sealed rows assumed larger
    #: (the rehearsal's times ``inflation``), so power is read as a band, never one line.
    band: list[PowerPoint] = Field(default=[], exclude_if=_empty)
    power_at_sesoi_low: float | None = Field(default=None, exclude_if=_none)
    detectable_high: float | None = Field(default=None, exclude_if=_none)
    inflation: float | None = Field(default=None, exclude_if=_none)

    @property
    def power_words(self) -> str:
        """The power at the smallest difference as it is judged: a band when the spread was read
        as one ("60% to 95%"), since ``adequate`` reads the lower edge. The upper edge alone said
        "power is 95%: a 'no difference' result would mean little"."""
        if self.power_at_sesoi is None:
            return ""
        high, low = f"{self.power_at_sesoi:.0%}", self.power_at_sesoi_low
        return high if low is None or f"{low:.0%}" == high else f"{low:.0%} to {high}"


class Fork(_Strict):
    """The robustness step: another reasonable way to analyse, run beside the planned one."""

    id: str
    name: str
    change: str
    why: str
    source: Literal["standard", "limitation", "rival", "data_stage", "design", "researcher"]
    kept: bool = True
    reason_off: str | None = None
    #: a rival's check code can run: ``{"adjust_for": column}`` or ``{"restrict": filter}``
    check: dict[str, Any] | None = Field(default=None, exclude_if=_none)


class Rival(_Strict):
    """The robustness step: a rival explanation and whether this table can tell it apart.
    ``id``: as the question stage named it; ``why_not``: why the plan does not test it, as the
    design said."""

    statement: str
    testable: bool
    how: str
    id: str | None = Field(default=None, exclude_if=_none)
    why_not: str | None = Field(default=None, exclude_if=_none)
    #: the analysis beside the main one that tells it apart, a method of the design's own among them
    fork: str | None = Field(default=None, exclude_if=_none)
    #: the open rows its check leaves out, and of how many: whether those are the rows in doubt is
    #: for the reader to see
    leaves_out: list[int] | None = Field(default=None, exclude_if=_none)
    #: of the open rows in doubt on the column of its check, how many it leaves out, and of how many
    in_doubt: list[int] | None = Field(default=None, exclude_if=_none)


class Received(_Strict):
    """One thing the question stage asked for and what this plan does with it. ``state``:
    ``kept``; ``changed`` (the plan answers another question there, for the researcher to accept);
    ``undecided`` (the plan has not settled it yet); ``limit`` (these data or this plan cannot do
    it: it goes with the conclusion); ``stated`` (words code cannot compare with the plan: the
    independent reviewer does). ``plan``: what the plan holds instead, or how it does it."""

    kind: Literal[
        "outcome", "comparison", "baseline", "size", "rival",
        "quantity", "supports", "refutes", "undecided", "decision",
        "claim", "direction", "rows", "answered_when", "population", "contrast", "confounder",
        "question",
    ]  # fmt: skip
    asked: str
    state: Literal["kept", "changed", "undecided", "limit", "stated"]
    plan: str | None = None


class MissingRow(_Strict):
    column: str
    use: str
    share: float = Field(ge=0, le=1)


class MissingPlan(_Strict):
    """Missing data (Sterne et al. 2009; Gamble et al. 2017): how much is missing in each column
    the plan uses, why, how the main analysis handles it and what is run the other way."""

    rows: list[MissingRow] = []
    #: None: nobody counted the blank cells
    largest: float | None = None
    mechanism: MissingMechanism | None = None
    reason: str | None = None
    #: ``fill_covariates`` (the median, a level for blanks): plans locked before ``complete``
    primary: Literal[
        "none", "complete_case", "multiple_imputation", "fill_covariates", "impute_in_fold",
        "pending",
    ]  # fmt: skip
    primary_text: str
    sensitivity: list[str] = []
    limit: str | None = None
    #: The share of the rows of the two groups with every column held equal, and how many times
    #: the blank cells are drawn when they are. Left out of plans locked before they were counted.
    complete: float | None = Field(default=None, exclude_if=_none)
    draws: int | None = Field(default=None, exclude_if=_none)


class BalanceRow(_Strict):
    column: str
    smd: float
    a: str
    b: str
    #: what holds it equal: the ``main`` comparison, only one ``beside`` it, or ``none``; ``out``:
    #: the answers say it came later, or that the groups or the outcome change it (older plans: no
    #: word, all were held)
    held: Literal["main", "beside", "none", "out"] | None = Field(default=None, exclude_if=_none)
    #: when the plan's answers say it was set, against the groups; ``open``: nobody settled it
    timing: Literal["before", "after", "open"] | None = Field(default=None, exclude_if=_none)


class Balance(_Strict):
    """How alike the two groups are before any result (Austin 2009): the standardized mean
    difference of each column it may read, the most unlike first, never with the outcome."""

    rows: list[BalanceRow] = []
    largest: float | None = None
    #: only in older plans: the differences are shown, not judged
    verdict: str | None = Field(default=None, exclude_if=_none)
    text: str


class EValuePoint(_Strict):
    effect: float
    risk_ratio: float
    e_value: float


class EValuePlan(_Strict):
    """Unmeasured confounding (VanderWeele & Ding 2017): the E-value of the estimate and of the
    interval bound nearer the null is reported; before any result, the E-value the smallest
    difference that matters would have."""

    scale: str
    baseline: float | None = None
    at_sesoi: float | None = None
    curve: list[EValuePoint] = []
    report: str
    text: str


class SizeCriterion(_Strict):
    name: str
    required: int
    source: str


class SampleSize(_Strict):
    """The rows a prediction model needs (Riley et al. 2019, 2020): the largest of the criteria
    for a model that does not overfit, for the parameters the plan fits."""

    n: int
    parameters: int
    prevalence: float | None = None
    r2: float
    r2_basis: str
    criteria: list[SizeCriterion]
    required: int
    enough: bool | None = Field(default=None, exclude_if=_none)  # only in older plans
    text: str


class Subgroup(_Strict):
    column: str
    reason: str
    direction: str
    test: str
    credible: list[str] = []


class SubgroupPlan(_Strict):
    """Subgroups declared before any result (Wang et al. 2007; ICEMAN, Schandelmaier et al.
    2020): each a secondary analysis with its interaction test, corrected for their number."""

    subgroups: list[Subgroup] = []
    multiplicity: str
    text: str


class Estimator(_Strict):
    """How the estimand is computed from the rows, so another analyst gets the same number: the
    model, how the difference is formed from it, and how its interval is obtained."""

    name: str
    model: str
    contrast: str
    interval: str
    source: str
    #: The method Execution runs to compute it, as the plan hands it on.
    executed_as: str | None = Field(default=None, exclude_if=_none)
    #: The rule of ``model`` for few rows is in the plan, so the platform's method follows it; a
    #: plan locked before the rule runs as it was written.
    few_rows: bool = Field(default=False, exclude_if=lambda v: not v)


class TablePlan(_Strict):
    """A table the report will show, fixed before any result (STROBE; Gamble et al. 2017)."""

    id: str
    title: str
    rows: list[str] = []
    columns: list[str] = []
    note: str = ""


FamilyCombine = Literal["holm", "all", "separate"]


class FamilyPlan(_Strict):
    """How this hypothesis is read with the others of its family: the rule that combines them,
    and the level of each test that follows from it."""

    key: str
    this: str
    members: list[FamilyMember]
    primary: int = Field(ge=0)
    combine: FamilyCombine
    combine_set_by: Literal["standard", "researcher"] = "standard"
    reason: str | None = None
    alpha: float = Field(gt=0, lt=1)
    text: str


class Reading(_Strict):
    """The rule step: one result the plan can meet and what it will be read as, fixed before any
    result (the inference criteria of a preregistration): the condition, the conclusion of the rule,
    what it says of the hypothesis and the sentence the report may write."""

    id: str
    when: str
    conclusion: str
    #: ``fits_side``: on the predicted side, whether by the size that matters is left open
    hypothesis: Literal["fits", "fits_side", "against", "not_settled", "no_test", "qualifies"]
    say: str


class FigurePlan(_Strict):
    """The rule step: a figure the report will show, fixed before any result: what it shows, from
    which numbers, and which reading it lets a reader check."""

    id: str
    key: str
    title: str
    shows: str
    data: str
    answers: str


class Protocol(_Strict):
    standard: str
    #: The level of each primary test, when the study set its own (``design.alpha``); None: the
    #: standard's. Left out when None, so a Protocol locked before it keeps its hash.
    alpha: float | None = Field(default=None, gt=0, lt=1, exclude_if=_none)
    question_type: QuestionType
    question: QuestionFacts
    data: DataFacts
    decisions: Decisions
    ceiling: Ceiling
    level: Level
    #: The level asked for before any was chosen, kept beside the one the data allow
    #: (``ceiling``) and the one the plan has (``level``; who set it is in ``choices``).
    level_asked: Level | None = Field(default=None, exclude_if=_none)
    features: list[str] = []
    adjust_for: list[str] = []
    #: the columns that reach a comparison beside the main one and not the main number, and the
    #: decisions that change nothing in the plan (``effect``)
    only_beside: list[str] = Field(default=[], exclude_if=_empty)
    no_effect: list[str] = Field(default=[], exclude_if=_empty)
    roles: dict[str, Role] = {}
    matrix: list[Config]
    validation: Validation
    analysis: Analysis
    precision: Precision | None = None
    deviations: list[Deviation] = []
    choices: list[Choice]
    limits: list[str] = []
    statement: str | None = None
    execution: ExecutionContract | None = None
    run_function_sha256: str | None = None
    dry_run: DryRun | None = None
    critique: Critique | None = None
    # each step's output
    # (left out when empty, so a Protocol locked before them keeps its hash)
    estimand: Estimand | None = Field(default=None, exclude_if=_none)
    variables: list[VariableRow] = Field(default=[], exclude_if=_empty)
    strategy: DataStrategy | None = Field(default=None, exclude_if=_none)
    if_then: list[IfThen] = Field(default=[], exclude_if=_empty)
    diagnosis: Diagnosis | None = Field(default=None, exclude_if=_none)
    forks: list[Fork] = Field(default=[], exclude_if=_empty)
    rivals: list[Rival] = Field(default=[], exclude_if=_empty)
    received: list[Received] = Field(default=[], exclude_if=_empty)
    dag_check: DagCheck | None = Field(default=None, exclude_if=_none)
    margins: list[Margin] = Field(default=[], exclude_if=_empty)
    readings: list[Reading] = Field(default=[], exclude_if=_empty)
    figures: list[FigurePlan] = Field(default=[], exclude_if=_empty)
    family: FamilyPlan | None = Field(default=None, exclude_if=_none)
    missing: MissingPlan | None = Field(default=None, exclude_if=_none)
    balance: Balance | None = Field(default=None, exclude_if=_none)
    e_value: EValuePlan | None = Field(default=None, exclude_if=_none)
    sample_size: SampleSize | None = Field(default=None, exclude_if=_none)
    subgroups: SubgroupPlan | None = Field(default=None, exclude_if=_none)
    tables: list[TablePlan] = Field(default=[], exclude_if=_empty)
    estimator: Estimator | None = Field(default=None, exclude_if=_none)
