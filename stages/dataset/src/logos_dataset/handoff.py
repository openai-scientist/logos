"""What the data stage hands the stages after it, in a form a machine reads.

- **Timing questions.** A column may be known only after the outcome (the length of the call that
  sold the deposit). ``timing_questions`` asks, for every column of the table but the outcome,
  whatever its p value, whether it is known before the outcome; the leakage check orders them,
  the strongest first. The answers are the statements of the project (``answers``); a column known
  only after the outcome is handed on as a ``forbidden_column`` constraint.
- **Purpose views** (layer 3): the columns and rows of a clean version chosen for one purpose,
  every row filter with why. A view that holds the outcome may not hold a forbidden column, and no
  filter reads the outcome.
- **Readiness**: exploration, analysis or confirmation, each level by conditions code checks; the
  level is the highest one every condition below it reaches, so the worst problem sets it. The
  conditions of analysis follow the Workspace's purpose: ``predict_or_test`` needs the outcome;
  ``describe`` (a population, maybe weighted) needs the unit settled and the weights checked;
  ``explore`` and ``prepare_for_others`` need the outcome's conditions only once one is declared. A
  check that did not run and a limitation of some columns are stated, and lower no level.
- **The label** counts the unknown findings that touch the views as they are now
  (``coverage.columns_in_use``), also those made after the verification.
- **Constraints from the roles**: a column of role ``unit`` hands on ``split_by_group``, one of role
  ``unit`` or ``identifier`` a ``forbidden_column`` (a name is no predictor), one of role
  ``time`` ``keep_row_order`` and ``time_index``, one of role ``weight`` ``weights`` and those of
  roles ``stratum`` and ``cluster`` ``survey_design``, whatever the seal; they follow the roles as
  they stand now, so a role changed hands on the new one only.
- **The handoff document**: the data version, the clean version, the constraints, the views, the
  readiness, the verification, the open timing questions and the candidate questions the
  patterns raised (each with its source, generated after looking), valid against ``SCHEMA``
  (versioned).
- **Progress**: the nine phases, each with its state and what it rests on.

Publishing a version (frozen) comes with the version lifecycle, not here."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Annotated, Any, Literal, get_args

import pandas as pd
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from logos_data.kinds import DOUBT, ERROR_LEFT, NOT_PROBLEMS, among, words
from logos_data.objects import (
    NO_REASON,
    CleanVersion,
    Column,
    Constraint,
    Coverage,
    Finding,
    Limitation,
    Look,
    Multiverse,
    Pattern,
    PhaseEntered,
    PhaseSummary,
    Prediction,
    PurposeView,
    RaisedQuestion,
    Seal,
    Step,
    Verification,
)
from logos_data.phase_plan import still_carried
from logos_data.product import HANDOFF_VERSIONS
from logos_data.reads import current as newest
from logos_data.reads import latest_meanings, lineage, sealing
from logos_data.statements import (
    KNOWN_LATE,
    NAMES_A_UNIT,
    SETTLED,
    Statement,
    before_outcome,
    known_of,
    timing,
)
from logos_dataset.cleaning import (
    AFTER_SEEING,
    KEPT_AS_IS,
    LATE_OUTCOME,
    PHASE_EXIT,
    Cleaning,
    CleaningError,
)
from logos_dataset.context import one_doubt
from logos_dataset.coverage import touches, unknown_findings
from logos_dataset.decisions import decisions, same_code, still_present
from logos_dataset.dictionary import (
    confirmed_roles,
    one_row_per_case,
    roles_of,
    unit_unknown,
)
from logos_dataset.eda import OUTCOME_LOOK
from logos_dataset.explain import finding as explained
from logos_dataset.explain import names
from logos_dataset.explore import AFTER_LOOKING, Exploration, claim_words
from logos_dataset.held_by import held_by
from logos_dataset.layers import frame_sha256
from logos_dataset.multiverse import MULTIVERSE_CAPPED
from logos_dataset.rebuild import recipe_sha256
from logos_dataset.recheck import recheck
from logos_dataset.seal import NOT_A_UNIT, SEAL_MIXES_PERIODS, UNITS_SPLIT, UNSEALED, order_declared
from logos_dataset.steps import STEP_WORDS, apply_recipe
from logos_dataset.suite import strengths

HANDOFF_VERSION = HANDOFF_VERSIONS[-1]
#: The images a mining run is recorded under: the data core's methods and the harness of the
#: agent's own mining code, under the module names they had before and after the move to
#: ``logos_dataset`` (older Study Records keep the old ones).
MINING_IMAGES = frozenset(
    {"logos_data", "logos_data.mining.harness", "logos_dataset", "logos_dataset.mining.harness"}
)
SCHEMA_ID = f"https://logos.local/schemas/data-handoff/{HANDOFF_VERSION}.json"
AFTER_OUTCOME = KNOWN_LATE
#: Why another column declared an outcome is handed on as a forbidden predictor.
OTHER_OUTCOME = "another outcome of the study"
WITHHELD = "withheld until the chart of the outcome is opened (eda/outcome)"

#: What each kind of constraint asks of the stages after this one.
RULES: dict[str, str] = {
    "outcome": "the column to explain or predict",
    "positive_class": "the class counted as positive",
    "forbidden_column": "never use as a predictor: " + AFTER_OUTCOME,
    "keep_row_order": "do not shuffle the rows: validate on later rows only",
    "split_by_group": "keep each group on one side of every split",
    "sealed_part": "the sealed rows are read once, for confirmation",
    "exploratory_only": "no rows are sealed: every result is exploratory",
    "learn_in_fold": "fit this step inside each fold, not on all rows",
    "weights": "weigh every estimate of the population by this column",
    "survey_design": "estimate variances with the survey's strata and clusters",
    "time_index": "the time of each row: order by it, and validate on later times",
}
#: Kinds the design stage must enforce; the others inform.
BINDING = {
    "outcome",
    "positive_class",
    "forbidden_column",
    "keep_row_order",
    "split_by_group",
    "sealed_part",
    "exploratory_only",
    "weights",
    "survey_design",
    "time_index",
}
#: The purposes of a Workspace whose analysis level the readiness reads differently.
PREDICT = "predict_or_test"
DESCRIBE = "describe"

PHASES = (
    ("choose", "Choose the data"),
    ("intake", "Intake"),
    ("understand", "Understand"),
    ("survey", "Survey"),
    ("diagnose", "Diagnose"),
    ("treat", "Treat"),
    ("explore", "Explore"),
    ("verify", "Verify"),
    ("handoff", "Hand off"),
)
#: What each phase is for, in one sentence.
GOALS: dict[str, str] = {
    "choose": "Choose the dataset version this Workspace studies.",
    "intake": "Take the data in as it is and decide what to seal for confirmation.",
    "understand": (
        "Know what each column means, where the data came from and what the research aims at: "
        "an outcome, or none yet."
    ),
    "survey": (
        "Run the checks over the whole table, then look past them with your own code: record "
        "what they missed as your findings."
    ),
    "diagnose": "Classify every problem the checks found: an error, a signal or unknown.",
    "treat": "Decide the cleaning steps, each with its reason and approval.",
    "explore": (
        "Explore and mine the data for patterns; look at an outcome only after stating what you "
        "expect to see."
    ),
    "verify": "Rebuild the clean version and verify it.",
    "handoff": "Hand the clean version, its constraints and its limits to the next stage.",
}
#: What each phase must show before it is done: (key, criterion). Code reads each from the record
#: as a state (``phase_plan.STATES``) with its reason and evidence; a criterion is met when it
#: passes or does not apply. No criterion counts actions: no finding after the checks, no step
#: when nothing needs one, no pattern when none holds, no outcome when the study has none are
#: each a result, not a gap.
EXITS: dict[str, tuple[tuple[str, str], ...]] = {
    "choose": (("data_version", "a data version is chosen"),),
    "intake": (
        ("layer_read", "the table is read as typed values that rebuild the file"),
        ("seal_decided", "the rows kept for confirmation are decided, when the aim needs them"),
    ),
    "understand": (
        ("columns_read", "every column has a meaning, quoted from a source where there is one"),
        ("unit_settled", "what one row is, is settled"),
        (
            "context_settled",
            "every topic of the data has a conclusion, and those of low confidence are named",
        ),
        ("outcome_decided", "the outcome is named, or the data is declared to have none yet"),
        ("timing_read", "each column a document times is known before the outcome, or is not"),
    ),
    "survey": (
        ("checks_ran", "the checks ran over the table"),
        ("coverage", "every kind of error was checked or does not apply"),
    ),
    "diagnose": (("classified", "every problem finding is classified with its evidence"),),
    "treat": (
        ("decided", "every error has a decision"),
        ("none_pending", "no step waits for the researcher"),
        ("rebuilt", "the recipe rebuilds from the original file and its steps hold"),
    ),
    "explore": (
        (
            "explored",
            "the data was looked at beyond the checks: a method, a pattern or the outcome",
        ),
        ("outcome_looked", "the outcome was looked at"),
        ("patterns_checked", "every pattern rests on a run checked against chance or corrected"),
        (
            "patterns_challenged",
            "what carries the outcome is handed on, each pattern tested against another "
            "explanation",
        ),
        ("patterns_assessed", "every pattern is assessed in the candidate registry"),
        ("metric_settled", "how a class outcome is scored, and against what, is settled"),
    ),
    "verify": (
        ("verified", "the current recipe is verified: it rebuilds and every step holds"),
        ("critique", "the independent review ended, or the version says that none ran"),
    ),
    "handoff": (("published", "a version made from this recipe is published"),),
}
#: The purpose of a Workspace whose study ends at Data: its table is made for others to use, so
#: nothing after it is reviewed, and the independent review is its own (the independent check).
ENDS_AT_DATA = "prepare_for_others"
#: Why a version goes on without a review elsewhere, by how the last one stands: a limitation.
UNREVIEWED = {
    None: "the cleaning of the data was not read by an independent reviewer",
    "stale": "not reviewed independently as it is now: the review read the table before it changed",
    "failed": "not reviewed independently: the review that was asked for did not finish",
}
#: A criterion's state: met, checked and not met, not enough evidence to say, or not for this
#: study. ``unknown`` never becomes ``pass``; ``na`` always says why.
#: The criteria whose failure is an error of integrity: the phase cannot be done with it.
INTEGRITY = ("layer_read", "verified", "critique")
#: The criteria that say whether what the data called for was decided (``decisions``): one still
#: open when a version is published is a limitation of it.
DECISION_EXITS = ("timing_read", "decided", "metric_settled")
#: Why the Verify phase is not done when no verification ran on the current recipe: with a
#: broken rebuild or step, the state of it that refuses a publication (a verification that found
#: the version unclean is a limitation on its label).
NOT_VERIFIED = "no verification of the current recipe yet"
#: The conditions of a verification that are integrity: the recipe rebuilds the same table, and
#: no step learns from the data or touches the outcome. A finding still open after the rerun, or
#: judged an error and left, is a limitation of the version, carried to the handoff.
VERIFY_INTEGRITY = ("rebuild", "steps")
#: Why the Verify phase is not done when the verification of the current recipe found its
#: integrity broken: with ``NOT_VERIFIED``, what refuses a publication
BROKEN = "integrity does not hold"
#: The phase a new Workspace starts in, and the one it is in once it has a data version.
FIRST, WITH_DATA = "choose", "intake"


Sha256 = Annotated[str, StringConstraints(pattern="^[0-9a-f]{64}$")]
ConstraintKind = Literal[
    "outcome",
    "positive_class",
    "forbidden_column",
    "keep_row_order",
    "split_by_group",
    "sealed_part",
    "exploratory_only",
    "learn_in_fold",
    "weights",
    "survey_design",
    "time_index",
]
Level = Literal["exploration", "analysis", "confirmation"]
Operator = Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "not_missing"]
OPERATORS: tuple[str, ...] = get_args(Operator)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HandedConstraint(_Strict):
    """A constraint as the stages after this one read it. ``settled_by``: who settled the answer
    it rests on (a column's timing or role), None when code set it; ``confirmed``: False while it
    rests on the agent's word only, so the next stage knows no person checked it."""

    kind: ConstraintKind
    columns: list[str]
    value: Any = None
    binding: bool
    rule: str = Field(min_length=1)
    based_on: list[str]
    settled_by: str | None = None
    confirmed: bool = True


class RowFilter(_Strict):
    column: str
    op: Operator
    value: Any = None
    reason: str = Field(min_length=1)


class HandedView(_Strict):
    id: str
    name: str
    purpose: str
    columns: list[str] = Field(min_length=1)
    filters: list[RowFilter]
    reason: str
    rows: int = Field(ge=0)
    tier3_sha256: Sha256


class Condition(_Strict):
    name: str
    holds: bool
    why: str


class LevelState(_Strict):
    level: Level
    reached: bool
    conditions: list[Condition]


class ScopedLevel(_Strict):
    """In a document already published: the columns a limitation held to a lower level."""

    columns: list[str]
    views: list[str]
    level: Level
    limitation: str
    why: str


class Readiness(_Strict):
    level: Level
    levels: list[LevelState]
    scoped: list[ScopedLevel] = []


class HandedDataVersion(_Strict):
    id: str
    raw_sha256: Sha256
    tier1_sha256: Sha256
    source: str
    rows: int = Field(ge=0)
    columns: int = Field(ge=0)


class HandedCleanVersion(_Strict):
    id: str
    number: int = Field(ge=1)
    branch: str
    tier2_sha256: Sha256
    recipe_sha256: Sha256
    rows: int = Field(ge=0)
    columns: int = Field(ge=0)
    steps: int = Field(ge=0)


class HandedVerification(_Strict):
    id: str
    clean: bool
    label: str
    limitations: list[dict[str, Any]]


class OpenQuestion(_Strict):
    id: str
    column: str
    question: str


class CandidateQuestion(_Strict):
    """An open question a pattern or a chart of the outcome raised, generated after looking,
    with its source: the pattern and its run, or the look and the prediction it came from."""

    text: str
    source: str
    run: str | None = None
    look: str | None = None
    prediction: str | None = None
    label: str
    claim: str
    runs: int = Field(ge=0)
    looks: int = Field(ge=0)


class HandedLimitation(_Strict):
    """A limit the data version carries: what kind, what it says and the columns it limits (the
    whole table when none): a criterion of a phase not met when the study moved on, a finding
    kept as it is by decision, a check that could not run. ``rows``: which rows a doubt is about,
    when its finding says it: those that meet every condition of any one list."""

    id: str
    kind: str
    text: str
    columns: list[str]
    rows: list[list[dict[str, Any]]] | None = Field(default=None, exclude_if=lambda v: v is None)


class HandedDecision(_Strict):
    """A decision the data called for (``decisions``): on what, whether it was made, how and why."""

    key: str
    phase: str
    state: Literal["open", "decided"]
    columns: list[str]
    findings: list[str]
    how: str
    reason: str


class HandedUnderstanding(_Strict):
    """The data context as settled (``DataContext``): the domain and whether a document or the
    researcher gave it or the agent inferred it, how certain, the datasheet, what stays unknown
    and what it implies, and what was done to the data before it came (``raw`` only on
    evidence, ``unknown`` without)."""

    context: str
    domain: str
    domain_source: Literal["documented", "inferred"]
    certainty: str
    datasheet: dict[str, str]
    unknowns: list[dict[str, str]]
    history: Literal["raw", "cleaned", "unknown"]
    prior_processing: list[dict[str, Any]]
    items: list[dict[str, Any]] = []


class HandedCandidate(_Strict):
    """A pattern in the registry of candidates, traced to the run that found it: its status, why
    and on what evidence, its claim against chance. ``opportunity`` marks one worth a research
    question; none is a research question by itself."""

    id: str
    description: str
    columns: list[str]
    run: str
    size: int = Field(ge=0)
    reads_outcome: bool
    claim: str
    status: str
    reason: str | None = None
    evidence: list[str] = []
    duplicate_of: str | None = None
    question: str | None = None


class Handoff(_Strict):
    """The handoff document, version ``HANDOFF_VERSION``."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, title="Data handoff", json_schema_extra={"$id": SCHEMA_ID}
    )

    schema_id: Literal[SCHEMA_ID] = Field(SCHEMA_ID, alias="schema")  # type: ignore[valid-type]
    schema_version: Literal[HANDOFF_VERSION] = HANDOFF_VERSION  # type: ignore[valid-type]
    suite_version: str
    dataset_version: HandedDataVersion
    clean_version: HandedCleanVersion
    outcome: str | None
    positive_class: Any = None
    constraints: list[HandedConstraint]
    views: list[HandedView]
    readiness: Readiness
    verification: HandedVerification | None
    open_questions: list[OpenQuestion]
    candidate_questions: list[CandidateQuestion]
    limitations: list[HandedLimitation]
    decisions: list[HandedDecision] = []
    understanding: HandedUnderstanding | None = None
    candidates: list[HandedCandidate] = []
    #: the candidates marked ``opportunity``, by id: the map of research directions the data
    #: opens, each traced to its pattern and run in ``candidates``. Leads, not questions.
    opportunities: list[str] = []


#: The JSON Schema of the handoff document, generated from ``Handoff``.
SCHEMA: dict[str, Any] = Handoff.model_json_schema(by_alias=True)
Draft202012Validator.check_schema(SCHEMA)
_VALIDATOR = Draft202012Validator(SCHEMA)


class HandoffError(CleaningError):
    """The request does not fit the handoff rules."""


def schema_errors(document: dict[str, Any]) -> list[str]:
    """Where ``document`` breaks ``SCHEMA``; empty when it is valid."""
    return [
        f"{'/'.join(str(p) for p in e.absolute_path) or '(root)'}: {e.message}"
        for e in _VALIDATOR.iter_errors(document)
    ]


# ---- the record ---------------------------------------------------------------------------------


def answers(cleaning: Cleaning) -> dict[str, Statement]:
    """What is known of when each column was measured, whoever said it and in which Workspace."""
    return {c: s for c, s in timing(known_of(cleaning.record)).items()
            if c in cleaning.frame.columns and c not in cleaning.protected}  # fmt: skip


def forbidden(cleaning: Cleaning) -> list[str]:
    return [c for c, s in answers(cleaning).items() if before_outcome(s.value) is False]


def outcome_open(cleaning: Cleaning) -> bool:
    """Whether the chart of the outcome was opened on the seal now (or with no seal, in a
    Workspace that goes without one): a ``Look`` of its gate based on a ``Prediction`` stated
    under that seal. Until then no column's relation to the outcome is named outside that chart."""
    key = UNSEALED if cleaning.seal is None else cleaning.seal.id
    stated = {x.id for x in cleaning.record.items(Prediction) if x.seal == key}  # type: ignore[attr-defined]
    return any(
        k.check == OUTCOME_LOOK and k.seal == key and stated & set(k.based_on)  # type: ignore[attr-defined]
        for k in cleaning.record.items(Look)
    )


#: findings that tell how columns relate to the outcome: shown only once it was opened
BEHIND_THE_GATE = ("outcome_association", "leakage_reference", "noise_reference",
                   "leakage_signal", "sorted_by_outcome")  # fmt: skip
#: the checks that read the outcome beside the other columns: what any of them gave, even that it
#: found nothing (a ``clear`` row order says the file is not sorted by the outcome), waits too
CHECKS_BEHIND_THE_GATE = ("outcome_relation", "leakage", "sorted_by_outcome")
#: what may show of the outcome before it is opened: how often each of its values comes
OF_THE_OUTCOME_ALONE = ("outcome_profile",)


def open_findings(cleaning: Cleaning) -> list[Finding]:
    """The findings as a reader may see them now: those that tell a column's relation to the
    outcome, by their kind or because they read the outcome beside another column (a finding of
    the assistant), only once its chart was opened (``outcome_open``)."""
    if outcome_open(cleaning):
        return list(cleaning.findings())
    hidden = set(cleaning.protected)
    return [f for f in cleaning.findings() if not _behind(f, hidden)]


def _behind(f: Finding, outcome: set[str]) -> bool:
    if f.kind in OF_THE_OUTCOME_ALONE:
        return False
    return (
        f.kind in BEHIND_THE_GATE
        or f.check in CHECKS_BEHIND_THE_GATE
        or _beside_the_outcome(set(f.columns), outcome)
    )


def withheld_ids(cleaning: Cleaning) -> set[str]:
    """The ids of the findings ``open_findings`` holds back now: nothing a reader is given may name
    them (an answer resting on one, a limitation it left), or which they are would show."""
    if outcome_open(cleaning):
        return set()
    hidden = set(cleaning.protected)
    every = list(cleaning.record.items(Finding))
    # every version of each: an earlier one names the same relation
    return {i for f in cleaning.findings() if _behind(f, hidden) for i in lineage(f, every)}


def _beside_the_outcome(columns: set[str], outcome: set[str]) -> bool:
    """A finding reads the outcome beside another column: what it says may be their relation. One
    that reads the outcome alone (its empty cells, its spellings) tells none."""
    return bool(columns & outcome) and bool(columns - outcome)


# ---- timing questions ---------------------------------------------------------------------------


def _question(column: str, outcome: str | None) -> str:
    return f"Is {column} known before {outcome or 'the outcome'} is observed?"


def _answered(answer: Statement) -> dict[str, Any] | None:
    """The answer to the question of a column; None while nobody could say: it stays open."""
    before = before_outcome(answer.value)
    return None if before is None else {
        "id": answer.id,
        "known_before": before,
        "reason": answer.words,
        "by": answer.by,
        "sure": answer.status in SETTLED,
    }  # fmt: skip


#: The kinds of finding that relate one column to the outcome.
RELATED = ("outcome_association", "leakage_signal")


def _why(column: str, outcome: str | None, related: list[Finding]) -> str:
    asked = (
        f"every column is asked whether it is known before {outcome or 'the outcome'}: a column "
        "measured after the outcome leaks it, whatever its p value"
    )
    shown = []
    for f in related:
        if f.kind == "outcome_association":
            shown.append(f"related above the noise bar (p = {f.statistics.get('p_value')})")
        for t in ("missing", "values"):
            test = f.statistics.get(t) if f.kind == "leakage_signal" else None
            if test:
                part = "holding a value" if t == "missing" else "its values"
                shown.append(
                    f"{part}: {test['effect']} = {test['value']} (adjusted p = "
                    f"{test.get('p_adjusted')})"
                )
    return f"{column}: " + ("; ".join(shown) + "; " if shown else "") + asked


def timing_questions(cleaning: Cleaning, *, gated: bool = False) -> list[dict[str, Any]]:
    """For every column but the outcome, whatever its p value: is it known before the outcome?
    They come in the order of the largest effect size the leakage check measured for each (an
    AUC or Cramér's V, never a p value), then the table's order. Each with its answer once
    given. ``gated``: until ``outcome_open``, only how many questions wait, one entry each with no
    column, no p value and no finding."""
    by_column: dict[str, list[Finding]] = {}
    for f in cleaning.findings():
        if f.kind in RELATED and f.columns and f.columns[0] not in cleaning.protected:
            by_column.setdefault(f.columns[0], []).append(f)
    names = [str(c) for c in cleaning.frame.columns if c not in cleaning.protected]
    order = {c: i for i, c in enumerate(names)}
    size = strengths(cleaning.findings())
    names.sort(key=lambda c: (-size.get(c, 0.0), order[c]))
    given = answers(cleaning)
    if gated and not outcome_open(cleaning):
        waiting = [c for c in names if c not in given or given[c].value is None]
        return [
            {
                "id": f"timing:withheld:{i}",
                "column": None,
                "question": None,
                "why": WITHHELD,
                "based_on": [],
                "answer": None,
                "withheld": True,
            }
            for i in range(1, len(waiting) + 1)
        ]
    out: list[dict[str, Any]] = []
    for column in names:
        answer = given.get(column)
        related = by_column.get(column, [])
        out.append(
            {
                "id": f"timing:{column}",
                "column": column,
                "question": _question(column, cleaning.outcome),
                "why": _why(column, cleaning.outcome, related),
                "based_on": [f.id for f in related],
                "answer": None if answer is None else _answered(answer),
                "withheld": False,
            }
        )
    return out


def ask_timing(cleaning: Cleaning, column: str) -> None:
    """Refused where nothing can be said of when ``column`` was measured: no such column, or the
    outcome itself."""
    if column not in cleaning.frame.columns:
        raise HandoffError(cleaning.no_column(column))
    if column in cleaning.protected:
        raise HandoffError("the outcome is not asked about")


# ---- purpose views (layer 3) --------------------------------------------------------------------


def _mask(frame: pd.DataFrame, f: dict[str, Any]) -> pd.Series:
    values = frame[f["column"]]
    op, value = f["op"], f.get("value")
    if op == "not_missing":
        return values.notna()
    if op in ("in", "not_in"):
        if not isinstance(value, list):
            raise HandoffError(f"{op} needs a list of values")
        inside = values.isin(value)
        return inside if op == "in" else ~inside & values.notna()
    if value is None:
        raise HandoffError(f"{op} needs a value")
    if op == "==":
        return values == value
    if op == "!=":
        return (values != value) & values.notna()
    numbers = pd.to_numeric(values, errors="coerce")
    try:
        bound = float(value)
    except (TypeError, ValueError) as error:
        raise HandoffError(f"{op} needs a number") from error
    return {"<": numbers < bound, "<=": numbers <= bound, ">": numbers > bound}.get(
        op, numbers >= bound
    )


def tier3(tier2: pd.DataFrame, columns: list[str], filters: list[dict[str, Any]]) -> pd.DataFrame:
    """The rows every filter keeps, then the columns asked for, in their order."""
    keep = pd.Series(True, index=tier2.index)
    for f in filters:
        keep &= _mask(tier2, f).fillna(False).astype(bool)
    return tier2.loc[keep, columns]


def purpose_view(
    cleaning: Cleaning,
    *,
    name: str,
    purpose: str,
    columns: list[str],
    reason: str,
    by: str,
    filters: list[dict[str, Any]] | None = None,
) -> PurposeView:
    """Layer 3 of the clean version for ``purpose``."""
    filters = [dict(f) for f in filters or []]
    version = cleaning.head()
    clean = apply_recipe(cleaning.frame, version.recipe, cleaning.protected)
    if not columns:
        raise HandoffError("a view needs at least one column")
    missing = [c for c in [*columns, *(f.get("column") for f in filters)] if c not in clean]
    if missing:
        raise HandoffError(f"no column {', '.join(str(c) for c in missing)}")
    for f in filters:
        if f.get("op") not in OPERATORS:
            raise HandoffError(f"filter operator one of {', '.join(OPERATORS)}")
        f["reason"] = str(f.get("reason") or "").strip() or NO_REASON
        if f["column"] in cleaning.protected:
            raise HandoffError("rows are not chosen by the outcome")
    if cleaning.outcome in columns:
        banned = [c for c in columns if c in forbidden(cleaning)]
        if banned:
            raise HandoffError(
                f"{', '.join(banned)} is {AFTER_OUTCOME}: not in a view that holds the outcome"
            )
    table = tier3(clean, columns, filters)
    view = PurposeView(
        clean_version=version.id,
        name=name,
        purpose=purpose,
        columns=list(columns),
        filters=filters,
        reason=reason.strip() or NO_REASON,
        by=by,
        rows=len(table),
        tier3_sha256=frame_sha256(table.reset_index(drop=True)),
        based_on=[version.id],
    )
    cleaning.record.append(view)
    return view


def views(cleaning: Cleaning, version: CleanVersion) -> list[PurposeView]:
    return [v for v in cleaning.record.items(PurposeView) if v.clean_version == version.id]  # type: ignore[misc,attr-defined]


# ---- readiness ----------------------------------------------------------------------------------


def _verification(cleaning: Cleaning, version: CleanVersion) -> Verification | None:
    found = [v for v in cleaning.record.items(Verification) if v.clean_version == version.id]  # type: ignore[attr-defined]
    return found[-1] if found else None  # type: ignore[return-value]


#: Cells the recipe takes out as missing for a reason not known: why they are missing is a limit of
#: its columns that the next stage reads.
CODE_MEANING_UNKNOWN = "code_meaning_unknown"


#: A step applied on an assumption (it cites no evidence): what it assumed is a limit of its
#: columns, however it was approved.
TREATED_ON_ASSUMPTION = "treated_on_assumption"
#: Values of the outcome emptied where another column meets a condition: they are missing by that
#: column, whatever approved it.
EMPTIED_BY_RULE = "emptied_by_rule"
#: Steps of the recipe somebody proposed once values of the outcome had been read: the answer
#: could have led to them, whatever reason approved them.
AFTER_OUTCOME = "proposed_after_outcome"
#: The limit a version published with timing questions still open carries: the stages after
#: this one leave those columns out of the main models of a prediction until they are answered.
TIMING_OPEN = "timing_open"


def recipe_limitations(cleaning: Cleaning, version: CleanVersion) -> list[dict[str, Any]]:
    """The limitations the steps of ``version``'s recipe carry, worked out from the steps so they
    hold exactly while the steps do: a code taken out for a reason not known
    (``unknown_codes``), the steps proposed once the outcome had been read, every step applied on
    an assumption, and every one that picked the rows it emptied by another column."""
    steps = {s.id: s for s in cleaning.steps()}
    assumed = [
        {
            "id": f"{TREATED_ON_ASSUMPTION}-{entry['step']}",
            "kind": TREATED_ON_ASSUMPTION,
            "text": f"{STEP_WORDS.get(entry['kind'], entry['kind'])} in "
            f"{', '.join(entry['columns'])}: rests on an assumption, "
            f"not on evidence: {steps[entry['step']].reason}",
            "columns": list(entry["columns"]),
        }
        for entry in version.recipe
        if entry["step"] in steps and steps[entry["step"]].basis == "assumption"
    ]
    picked = [
        {
            "id": f"{EMPTIED_BY_RULE}-{entry['step']}",
            "kind": EMPTIED_BY_RULE,
            "text": f"{', '.join(entry['columns'])} was emptied ({_emptied(entry['params'])}): by "
            "this rule how often it is missing differs with "
            f"{', '.join(w['column'] for w in entry['params']['where'])}, which a comparison "
            "across that column has to allow for",
            "columns": [*entry["columns"], *(w["column"] for w in entry["params"]["where"])],
        }
        for entry in version.recipe
        if entry["params"].get("where")
    ]
    late = [
        e for e in version.recipe if e["step"] in steps and steps[e["step"]].label == AFTER_SEEING
    ]
    seen = [
        {
            "id": f"{AFTER_OUTCOME}-{version.id}",
            "kind": AFTER_OUTCOME,
            "text": f"values of {cleaning.outcome} had been read when {len(late)} of the "
            f"{len(version.recipe)} cleaning steps in use were proposed ("
            + "; ".join(
                f"{STEP_WORDS.get(e['kind'], e['kind'])} in {names(e['columns'])}" for e in late
            )
            + "): the answer seen could have led to them, and nothing rules that out",
            "columns": [],
        }
    ] if late else []  # fmt: skip
    return unknown_codes(version) + seen + assumed + picked


def timing_open(cleaning: Cleaning, *, gated: bool = False) -> list[dict[str, Any]]:
    """The limitation the timing questions carry that are open, or that the agent filled in as
    known before without being sure: a version can be published with them, and the design says
    what it does with each such column."""
    columns = [
        q["column"]
        for q in timing_questions(cleaning, gated=gated)
        if not q["withheld"]
        and q.get("column")
        and (q["answer"] is None or (q["answer"]["known_before"] and not q["answer"]["sure"]))
    ]
    if not columns:
        return []
    return [
        {
            "id": f"{TIMING_OPEN}-{cleaning.head().id}",
            "kind": TIMING_OPEN,
            "text": f"Nobody said for sure when this was measured: {', '.join(columns)}",
            "columns": columns,
        }
    ]


def _only_open(checked: Verification | None) -> bool:
    """Whether all a verification missed is bookkeeping of findings: the version rebuilds and its
    steps hold; some findings were not checked again, were found again after the steps, or are
    errors left as they are. Said with the claim, that lowers no level."""
    missed = {c["name"] for c in checked.conditions if not c["holds"]} if checked else set()
    return bool(missed) and missed <= {"findings", "rerun"}


def errors_left(
    cleaning: Cleaning, version: CleanVersion, *, gated: bool = False
) -> list[dict[str, Any]]:
    """The limitation of each finding judged an error, also after the verification, that it saw
    neither fixed nor answered by a step it cannot check again, and that no one decided to keep:
    the outcome's first, then those of the columns in use."""
    checked = _verification(cleaning, version)
    if checked is None:
        return []
    held = next((c for c in checked.conditions if c["name"] == "findings"), {})
    done = {*cleaning.kept(), *held.get("fixed_ids", []), *held.get("not_rechecked", [])}
    done |= withheld_ids(cleaning) if gated else set()
    every, in_use = list(cleaning.record.items(Finding)), cleaning.columns_in_use(version)
    left = [
        f for f in one_doubt(cleaning.findings())
        if f.status == "error" and f.source != "rejected" and f.kind not in NOT_PROBLEMS
        and f.check not in CHECKS_BEHIND_THE_GATE and not lineage(f, every) & done
    ]  # fmt: skip
    left.sort(key=lambda f: not touches(f.columns, False, in_use))
    left.sort(key=lambda f: cleaning.outcome not in f.columns)
    return [
        {
            "id": f"{ERROR_LEFT}-{_first(f, every)}",
            "kind": ERROR_LEFT,
            "text": f"judged an error and {_still(f, held)} in "
            f"{names(f.columns) or 'the table'}: "
            + _with_groups(cleaning, version, f, explained(f).see),
            "columns": list(f.columns),
            **_in_doubt(f),
        }
        for f in left
    ]


def _still(f: Finding, held: dict[str, Any]) -> str:
    """How much of an error the recipe left, where its condition was counted again."""
    after = (held.get("rechecked") or {}).get(f.id)
    before = f.kind == "unit_scale" and f.counts.get("n_scaled")
    if after and before and after < before:
        return f"mended but for {after} of its {before} cells"
    return "left as it is"


def findings_open(
    cleaning: Cleaning, version: CleanVersion, *, gated: bool = False
) -> list[dict[str, Any]]:
    """Each finding nobody settled on a column in use, whole, that no step answered and no one
    decided to keep: the plan tries it, or says why not."""
    checked = _verification(cleaning, version)
    held = next((c for c in checked.conditions if c["name"] == "findings"), {}) if checked else {}
    done = {*cleaning.kept(), *held.get("fixed_ids", [])}
    done |= withheld_ids(cleaning) if gated else set()
    every, in_use = list(cleaning.record.items(Finding)), cleaning.columns_in_use(version)
    return [
        {"id": _first(f, every), "kind": DOUBT,
         "text": _with_groups(cleaning, version, f, _doubt(cleaning, version, f)),
         "columns": list(f.columns),
         **_in_doubt(f)}
        for f in unknown_findings(one_doubt(cleaning.findings()))
        if f.check not in CHECKS_BEHIND_THE_GATE and not lineage(f, every) & done
        and touches(f.columns, f.reads_outcome, in_use)
    ]  # fmt: skip


def doubts_by_group(cleaning: Cleaning, version: CleanVersion) -> list[str]:
    """Which group of the question holds the rows of each finding left in ``version``, kept ones
    too, the one of most rows first."""
    every, kept = list(cleaning.record.items(Finding)), cleaning.kept()
    handed = errors_left(cleaning, version, gated=True)
    handed += findings_open(cleaning, version, gated=True)
    left = {x["id"].removeprefix(f"{ERROR_LEFT}-") for x in handed}
    left |= kept - withheld_ids(cleaning)
    found = [
        (f, *held_by(cleaning, version, f)) for f in cleaning.findings() if lineage(f, every) & left
    ]
    found.sort(key=lambda x: -x[2])
    told = [f"{names(f.columns) or 'the table'}: {text}" for f, text, _ in found if text]
    return list(dict.fromkeys(told))  # two findings of the same rows say it once


def _with_groups(cleaning: Cleaning, version: CleanVersion, f: Finding, text: str) -> str:
    """``text`` of a finding left in the table, and which group holds its rows."""
    held, _ = held_by(cleaning, version, f)
    return f"{text.rstrip('. ')}. {held}" if held else text


def _in_doubt(f: Finding) -> dict[str, Any]:
    """The rows a finding is about, where it measured them by a value of its column."""
    s, column = f.statistics, next(iter(f.columns), None)
    marks = [[("<", s.get("low"))], [(">", s.get("high"))]]
    if s.get("bound") is not None:  # a unit is read on the values above 0
        marks = [[(">", s["bound"] if s.get("side") == "above" else 0)]]
        marks[0] += [("<", s["bound"])] * (s.get("side") != "above")
    rows = [[{"column": column, "op": op, "value": v} for op, v in each] for each in marks
            if all(v is not None for _, v in each)]  # fmt: skip
    return {"rows": rows} if column and rows else {}


def _first(f: Finding, every: list[Finding]) -> str:
    """The id a finding had when it was first recorded: judging it again gives it another one,
    and the plan's check of it must still find it."""
    mine = lineage(f, every)
    return next(x.id for x in every if x.id in mine)


def _doubt(cleaning: Cleaning, version: CleanVersion, f: Finding) -> str:
    """What was seen, in the words of whoever found it, with its numbers."""
    if f.source != "agent":
        return explained(f).see
    return f"{words(f.kind)} in {names(f.columns)}: {f.reason}{_numbers(cleaning, version, f)}"


def _numbers(cleaning: Cleaning, version: CleanVersion, f: Finding) -> str:
    """The numbers of a finding as it was made, and how many of its rows ``version`` still holds
    where a step changed its columns: counted on the rows it was made on, the explored ones."""
    numbers = ", ".join(
        f"{k.replace('_', ' ')} {v:,g}" if abs(v) < 1e6 else f"{k.replace('_', ' ')} {v:,.0f}"
        for k, v in {**f.counts, **f.statistics}.items()
        if isinstance(v, int | float) and not isinstance(v, bool)
    )
    if any(set(cleaning.step(e["step"]).columns) & set(f.columns) for e in version.recipe):
        left = recheck(cleaning.exploration(cleaning.tier2(version)), f)
        numbers += f"; after the cleaning {left:,} left" if left is not None else ""
    return f" ({numbers})" * bool(numbers)


def cleaning_capped(cleaning: Cleaning) -> list[dict[str, Any]]:
    """The limitation of each cleaning multiverse cut at its cap: how many combinations the
    treatments allow, how many were computed and kept, and how many nobody looked at. Runs with
    the same counts are said once."""
    counts: dict[tuple[int, int, int], str] = {}
    for made in cleaning.record.items(Multiverse):
        for x in made.limitations:
            if x.get("kind") == MULTIVERSE_CAPPED:
                kept = len({json.dumps(u["choice"], sort_keys=True) for u in made.universes})
                counts.setdefault((x["combinations"], x["computed"], kept), made.id)
    return [
        {
            "id": f"{MULTIVERSE_CAPPED}-{made}",
            "kind": MULTIVERSE_CAPPED,
            "text": f"{computed} of {possible} possible cleaning combinations were computed and "
            f"{kept} kept; the other {possible - computed} were not explored, so whether the "
            "numbers hold under them is not known",
            "columns": [],
        }
        for (possible, computed, kept), made in counts.items()
    ]


def _listed(values: list[Any] | None) -> str:
    return ", ".join(map(str, values or []))


def _emptied(params: dict[str, Any]) -> str:
    """The cells a ``to_missing`` step empties: its codes, and what lies beyond its bounds."""
    bounds = [f"less than {params['below']}"] if "below" in params else []
    bounds += [f"more than {params['above']}"] if "above" in params else []
    return _listed([*(params.get("values") or []), *bounds]) + among(params.get("where"))


def unknown_codes(version: CleanVersion) -> list[dict[str, Any]]:
    """The limitation each ``to_missing`` step of ``version``'s recipe carries when its reason is
    ``unknown``: worked out from the step, so it holds exactly while the step does."""
    return [
        {
            "id": f"{CODE_MEANING_UNKNOWN}-{entry['step']}",
            "kind": CODE_MEANING_UNKNOWN,
            "text": f"why the cells holding {_emptied(entry['params'])} in "
            f"{', '.join(entry['columns'])} are missing is not known: taken out as missing, "
            + (
                "with their rows counted"
                if entry.get("step_class") == "outcome"
                else "with a flag beside each column"
            ),  # fmt: skip
            "columns": list(entry["columns"]),
        }
        for entry in version.recipe
        if entry["kind"] == "to_missing" and entry["params"].get("reason") == "unknown"
    ]


def _limits(
    cleaning: Cleaning, version: CleanVersion, checked: Verification, gated: bool = False
) -> dict[str, Any]:
    """The limitations and label of ``checked`` for the views of ``version`` now: an unknown
    finding set aside then counts once a view holds its column, and the other way round.
    ``gated``: until ``outcome_open``, those of a finding ``open_findings`` holds back are left out,
    and the count with them."""
    cards = {c.id: c for c in cleaning.record.items(Coverage)}
    card = next((cards[i] for i in checked.based_on if i in cards), None)
    findings = {f.id: f for f in cleaning.record.items(Finding)}
    listed = [x for x in checked.limitations if x["kind"] == "finding"]
    listed += [{"kind": "finding", **e} for e in (card.see_also if card else [])]  # type: ignore[attr-defined]
    in_use = cleaning.columns_in_use(version)
    kept = [
        x
        for x in listed
        if "note" in x  # not checked again: a limitation whatever its columns
        or touches(x["columns"], findings[x["id"]].reads_outcome, in_use)  # type: ignore[attr-defined]
    ]
    limitations = kept + [x for x in checked.limitations if x["kind"] != "finding"]
    if gated:
        withheld = withheld_ids(cleaning)
        limitations = [
            x for x in limitations
            if x.get("id") not in withheld and x.get("check") not in CHECKS_BEHIND_THE_GATE
        ]  # fmt: skip
    label = checked.label.replace(
        f"{len(checked.limitations)} limitations left", f"{len(limitations)} limitations left"
    )
    return {"limitations": limitations, "label": label}


def _settled_apart(cleaning: Cleaning) -> list[str]:
    """Each unit candidate a decision set aside, with the decision and who made it: a repeated
    case set aside by mistake splits over the seal unseen, so a reader can check it."""
    meanings = latest_meanings(cleaning.record, cleaning.version.id)
    out = {}
    for f in cleaning.findings():
        if f.kind != "unit_candidate" or not f.columns:
            continue
        said = meanings.get(f.columns[0])
        if said is not None and said.role in NOT_A_UNIT:
            out[f.columns[0]] = (
                f"{f.columns[0]} ({said.role}, by {said.confirmed_by or said.proposed_by})"
            )
        elif f.source == "rejected":
            out[f.columns[0]] = f"{f.columns[0]} (rejected)"
    return [out[c] for c in sorted(out)]


def _described(cleaning: Cleaning, verified: dict[str, Any]) -> list[dict[str, Any]]:
    """The conditions of analysis for a description of a population: verified clean, the unit
    settled (a confirmed role ``unit``, or each row one case) and, with a weight, the weights
    checked."""
    version_id = cleaning.version.id
    units = [c for c, r in confirmed_roles(cleaning.record, version_id).items() if r == "unit"]
    single = one_row_per_case(cleaning.record, version_id)
    conditions = [
        verified,
        {
            "name": "unit_settled",
            "holds": bool(units) or single or unit_unknown(cleaning),
            "why": f"the unit is {', '.join(units)}"
            if units
            else "each row is one case"
            if single
            else "the unit cannot be established: rows may repeat a case (a limitation)"
            if unit_unknown(cleaning)
            else "no unit is settled, nor that each row is one case",
        },
    ]
    weights = [
        c for c, m in latest_meanings(cleaning.record, version_id).items() if m.role == "weight"
    ]
    if weights:
        ran = any(f.check == "weights" and f.kind != "skipped" for f in cleaning.findings())
        conditions.append(
            {
                "name": "weights_checked",
                "holds": ran,
                "why": f"the weights of {', '.join(weights)} were checked"
                if ran
                else f"the weights of {', '.join(weights)} are not checked yet",
            }
        )
    return conditions


def _raised(cleaning: Cleaning) -> list[dict[str, Any]]:
    """The questions the charts of the outcome raised, once each (the latest look that raised
    it), as candidate questions with the look and the prediction they came from."""
    latest: dict[str, RaisedQuestion] = {}
    for q in cleaning.record.items(RaisedQuestion):
        latest[q.text] = q  # type: ignore[index, attr-defined]
    return [
        {
            "text": q.text,
            "source": q.id,
            "look": q.look,
            "prediction": q.prediction,
            "label": AFTER_LOOKING,
            "claim": f"a lead raised by a look at the outcome on {q.part} rows, not tested",
            "runs": 0,
            "looks": 1,
        }
        for q in latest.values()
    ]


def carried_conditions(record: Any) -> list[str]:
    """The exit conditions the data Workspace's phases still carry to the handoff."""
    return still_carried(
        [s for s in record.items(PhaseSummary) if s.plan == "data"],  # type: ignore[attr-defined]
        [e for e in record.items(PhaseEntered) if e.plan == "data"],  # type: ignore[attr-defined]
        [k for k, _ in PHASES],
    )


def conditions_open(cleaning: Cleaning) -> list[str]:
    """The conditions a move left unmet (``carried_conditions``) that do not hold now either: work
    done after the study moved on takes its condition off the label."""
    left = carried_conditions(cleaning.record)
    if not left:
        return []
    now, names = _rows(cleaning, False, None), dict(PHASES)
    held = tuple(
        f"{names[phase]}: {text} ("
        for phase, (criteria, _, _) in now.items()
        for key, text in EXITS[phase]
        if criteria[key]["state"] in ("pass", "na")
    )
    return [text for text in left if not text.startswith(held)]


#: Conditions that weaken a claim without making it wrong: unmet, they are handed on as
#: limitations a conclusion states, and lower no level.
STATED = ("unit_known", "phase_exits_met", "outcome_checked", "leakage_checked")
#: The kind of the limitation a check of the outcome that did not run is handed on as.
CHECK_NOT_RUN = "check_not_run"


def checks_not_run(cleaning: Cleaning, ready: dict[str, Any]) -> list[dict[str, Any]]:
    """The limitation of each check of the outcome ``ready`` says did not run."""
    return [
        {
            "id": f"{CHECK_NOT_RUN}-{c['name']}-{cleaning.head().id}",
            "kind": CHECK_NOT_RUN,
            "text": c["why"],
            "columns": [],
        }
        for level in ready["levels"]
        for c in level["conditions"]
        if c["name"] in ("outcome_checked", "leakage_checked")
        and not c["holds"]
        and cleaning.outcome is not None
    ]


def readiness(
    cleaning: Cleaning, version: CleanVersion, purpose: str = PREDICT, gated: bool = False
) -> dict[str, Any]:
    """The levels the clean version reaches, each by its conditions; those of analysis by the
    Workspace's ``purpose``. An unmet condition of ``STATED`` lowers no level, nor do findings
    left open (``_only_open``)."""
    checked = _verification(cleaning, version)
    stated = {*STATED, *(("verified_clean",) if _only_open(checked) else ())}
    seal = cleaning.seal
    # the check of the relation to the outcome, run after the seal (or with no seal, in a
    # Workspace that goes without one: on every row, so exploration only)
    relation = [
        f
        for f in cleaning.findings()
        if f.check == "outcome_relation" and (seal is None or seal.id in f.based_on)
    ]
    checked_outcome = any(f.kind != "skipped" for f in relation)
    leakage = [
        f
        for f in cleaning.findings()
        if f.check == "leakage" and (seal is None or seal.id in f.based_on)
    ]
    checked_leakage = any(f.kind != "skipped" for f in leakage)
    roles = roles_of(cleaning.record, cleaning.version.id)
    units_split = [x for x in cleaning.limitations() if x.kind == UNITS_SPLIT]
    # only a unit someone declared lowers the level: one its values raise is told
    declared_split = any(roles.get(c) == "unit" for x in units_split for c in x.columns)
    # nothing names the case a row is about: a case seen twice cannot be found, so it is stated
    named = "unit" in roles.values() or one_row_per_case(cleaning.record, cleaning.version.id)
    apart = _settled_apart(cleaning)
    mixes = [x for x in cleaning.limitations() if x.kind == SEAL_MIXES_PERIODS]
    # only a random draw over rows in a declared order lowers the level: the rest is told
    ordered = order_declared(cleaning.record, cleaning.version.id)
    shuffled = ordered and seal is not None and seal.method == "random"
    late = [x for x in cleaning.limitations() if x.kind == LATE_OUTCOME]
    # an exit condition still unmet from a move forward is stated with every claim
    unmet = conditions_open(cleaning)
    phases_met = {
        "name": "phase_exits_met",
        "holds": not unmet,
        "why": f"{len(unmet)} phase conditions not met when the study moved on: {unmet[0]}"
        if unmet
        else "every phase was left with its conditions met",
    }
    # a read of the outcome before the seal saw rows the seal then kept: they no longer confirm
    # (one with no seal counts whenever it came: it may have read every row of another version)
    sealed = sealing(list(cleaning.record.items()), cleaning.version)
    before = {k.id for k in sealed.looks_before_seal}
    seen_first = [
        k for k in sealed.looks if sealed.held_out and (k.id in before or k.seal == UNSEALED)
    ]
    if checked_outcome:
        outcome_why = (
            "the relation to the outcome was checked after the seal"
            if seal is not None
            else "the relation to the outcome was checked on every row, with no seal"
        )
    else:
        outcome_why = (
            "how each column goes with the outcome was not checked"
            + (" since rows were set aside" if seal is not None and not relation else "")
            + ", so nothing here says which columns matter to it"
        )
    verified = {
        "name": "verified_clean",
        "holds": bool(checked and checked.clean),
        "why": _limits(cleaning, version, checked, gated)["label"]
        if checked
        else "this clean version is not verified",
    }
    levels = [
        {
            "level": "exploration",
            "conditions": [
                {
                    "name": "data_version",
                    "holds": True,
                    "why": f"layer 1 read and checked against {cleaning.version.tier1_sha256[:12]}",
                }
            ],
        },
        {
            "level": "analysis",
            "conditions": [
                {
                    "name": "outcome_named",
                    "holds": cleaning.outcome is not None,
                    "why": "an outcome is declared"
                    if cleaning.outcome
                    else "no outcome is declared",
                },
                verified,
                {
                    "name": "outcome_checked",
                    "holds": checked_outcome,
                    "why": outcome_why,
                },
                {
                    "name": "outcome_declared_first",
                    "holds": not late,
                    "why": late[0].text
                    if late
                    else "no code read the outcome before it was declared",
                },
                {
                    "name": "leakage_checked",
                    "holds": checked_leakage,
                    "why": "the leakage check ran on every column"
                    + ("" if seal is None else " after the seal")
                    if checked_leakage
                    else "leakage was not checked, so a column that gives the answer away may "
                    "still be among those used",
                },
                phases_met,
            ],
        },
        {
            "level": "confirmation",
            "conditions": [
                {
                    "name": "confirmatory_seal",
                    "holds": seal is not None and seal.label == "confirmatory",
                    "why": "no seal decision"
                    if seal is None
                    else f"seal {seal.method}, {seal.confirmation_rows} rows kept ({seal.label})",
                },
                {
                    "name": "seal_before_looks",
                    "holds": not seen_first,
                    "why": f"late seal: {len(seen_first)} looks at the outcome before the seal "
                    f"read up to {max(k.rows_read for k in seen_first)} rows"
                    if seen_first
                    else "no look at the outcome came before the seal; its spread over "
                    "every row, no group told apart, may have set the share",
                },
                {
                    "name": "unit_known",
                    "holds": not unit_unknown(cleaning),
                    "why": "the unit of observation is not established: rows may repeat a case"
                    if unit_unknown(cleaning)
                    else "the unit of observation is settled",
                },
                {
                    "name": "seal_fits_time_order",
                    "holds": not shuffled,
                    "why": mixes[0].text if mixes else "the seal keeps the order the data needs",
                },
                {
                    "name": "units_kept_together",
                    "holds": not declared_split,
                    "why": units_split[0].text
                    if units_split
                    else (
                        "no unit has rows on both sides of the seal"
                        if named
                        else "no column is known to have one unit on both sides of the seal, but "
                        "none is declared to name the case: a case on several rows cannot be "
                        "found, so the confirmation part counts rows, not independent cases"
                    )
                    + (f"; decided to name no case: {', '.join(apart)}" if apart else ""),
                },
            ],
        },
    ]
    if purpose == DESCRIBE:
        levels[1]["conditions"] = [*_described(cleaning, verified), phases_met]
    elif purpose != PREDICT and cleaning.outcome is None:
        levels[1]["conditions"] = [verified, phases_met]  # no outcome is asked for: none to check
    reached = "exploration"
    still = True
    for level in levels:
        level["reached"] = still and all(
            c["holds"] or c["name"] in stated for c in level["conditions"]
        )
        still = level["reached"]
        if still:
            reached = level["level"]
    return {"level": reached, "levels": levels}


# ---- the document -------------------------------------------------------------------------------


def constraints(cleaning: Cleaning, version: CleanVersion | None = None) -> list[dict[str, Any]]:
    """Every constraint on the data version and on the steps of ``version``'s recipe (the head
    by default), as the stages after this one read them. A step no longer in the Working Revision
    is not handed on."""
    given = answers(cleaning)
    version = version or cleaning.head()
    folded = {s.id for s in cleaning.steps() if s.state == "in_fold"}
    own = {cleaning.version.id, *(e["step"] for e in version.recipe), *folded}
    out: list[dict[str, Any]] = []
    # a seal changed before any look left what it asked: only the one in force is handed on
    replaced = {b for s in cleaning.record.items(Seal) for b in s.based_on}
    replaced &= {s.id for s in cleaning.record.items(Seal)}
    seen: set[str] = set()
    for c in cleaning.record.items(Constraint):
        if replaced & set(c.based_on):
            continue
        if not own & set(c.based_on):  # another data version's, or a step no longer approved
            continue
        if c.kind == "forbidden_column":  # of an older study: ``answers`` says what holds now
            continue
        if c.id in seen or c.kind not in RULES:
            continue
        seen.add(c.id)
        if c.kind == "outcome" and c.columns[:1] != [cleaning.outcome]:
            # another outcome: protected like the outcome, and never a predictor of it
            out.append(
                {
                    "kind": "forbidden_column",
                    "columns": list(c.columns),
                    "value": {"why": OTHER_OUTCOME, "outcome": cleaning.outcome},
                    "binding": True,
                    "rule": "never use as a predictor: " + OTHER_OUTCOME,
                    "based_on": list(c.based_on),
                }
            )
            continue
        value = c.value
        binding = c.kind in BINDING
        if c.kind == "learn_in_fold" and isinstance(value, dict):
            binding = bool(value.get("binding", False))
        out.append(
            {
                "kind": c.kind,
                "columns": list(c.columns),
                "value": value,
                "binding": binding,
                "rule": RULES[c.kind],
                "based_on": list(c.based_on),
                **_settled(None),
            }
        )
    out += [
        {
            "kind": "forbidden_column",
            "columns": [column],
            "value": {"why": AFTER_OUTCOME, "reason": given[column].words},
            "binding": True,
            "rule": RULES["forbidden_column"],
            "based_on": [cleaning.version.id, given[column].id],
            **_settled(given[column].by),
        }
        for column in forbidden(cleaning)
    ]
    # an order settled from the sources says why: the seal's own, with no word on it, adds nothing
    if any(_order_settled(c) for c in out):
        out = [c for c in out if c["kind"] != "keep_row_order" or c["columns"] or c["value"]]
    given_kinds = {(c["kind"], tuple(c["columns"])) for c in out}
    meant = latest_meanings(cleaning.record, cleaning.version.id)
    for kind, columns, value, based_on in _from_roles(cleaning):
        if (kind, tuple(columns)) in given_kinds:
            continue
        roles = [meant[c] for c in columns if c in meant]
        # a role a person confirmed settles it; else the word of whoever proposed it
        unconfirmed = [m.proposed_by for m in roles if not m.confirmed_by]
        out.append(
            {
                "kind": kind,
                "columns": columns,
                "value": value,
                "binding": kind in BINDING,
                "rule": "never use as a predictor: " + NAMES_A_UNIT
                if kind == "forbidden_column"
                else RULES[kind],
                "based_on": based_on,
                **_settled(
                    unconfirmed[0] if unconfirmed else (roles[0].confirmed_by if roles else None)
                ),  # fmt: skip
            }
        )
    return out


def _order_settled(constraint: Mapping[str, Any]) -> bool:
    return constraint["kind"] == "keep_row_order" and bool(constraint["value"])


def _settled(by: str | None) -> dict[str, Any]:
    """Who settled a constraint's answer, and whether a person did (an agent's word alone is not
    confirmed)."""
    return {"settled_by": by, "confirmed": by is None or not by.startswith("agent")}


def _from_roles(cleaning: Cleaning) -> list[tuple[str, list[str], Any, list[str]]]:
    """The constraints the roles of the columns hand on: (kind, columns, value, based on)."""
    meant = {
        c: m
        for c, m in latest_meanings(cleaning.record, cleaning.version.id).items()
        if c not in cleaning.protected and c in cleaning.frame.columns
    }
    order = [str(c) for c in cleaning.frame.columns]

    def having(*roles: str) -> list[str]:
        return [c for c in order if c in meant and meant[c].role in roles]

    def based(columns: list[str]) -> list[str]:
        return [cleaning.version.id, *(meant[c].id for c in columns)]

    out: list[tuple[str, list[str], Any, list[str]]] = []
    units, times, weights = having("unit"), having("time"), having("weight")
    strata, clusters = having("stratum"), having("cluster")
    if units:
        # one row to a unit: said, or a plan and its reviewer reckon with units that repeat
        held = cleaning.frame[units]
        single = not held.isna().any(axis=None) and not held.duplicated().any()
        out.append(("split_by_group", units, {"repeats": False} if single else None, based(units)))
    for column in having("unit", "identifier"):  # a name is no predictor, whatever the seal
        out.append(("forbidden_column", [column], {"why": NAMES_A_UNIT}, based([column])))
    if times:
        out.append(("keep_row_order", times[:1], None, based(times[:1])))
        out.append(("time_index", times, None, based(times)))
    if weights:
        out.append(("weights", weights, None, based(weights)))
    if strata or clusters:
        design = {"stratum": strata, "cluster": clusters}
        out.append(("survey_design", [*strata, *clusters], design, based([*strata, *clusters])))
    return out


def _as_it_stands(cleaning: Cleaning, version: CleanVersion, x: Limitation) -> str | None:
    """A limitation in its words; of a finding kept as it is, its numbers and which group holds
    its rows too, and None once the finding was set aside or another one tells of it."""
    every = list(cleaning.record.items(Finding))
    kept = [f for f in cleaning.findings() if lineage(f, every) & set(x.based_on)]
    if x.kind != KEPT_AS_IS or not kept:
        return x.text
    if kept[0].source == "rejected" or kept[0] not in one_doubt(cleaning.findings()):
        return None
    numbers = _numbers(cleaning, version, kept[0]) if kept[0].source == "agent" else ""
    return _with_groups(cleaning, version, kept[0], x.text.rstrip(". ") + numbers)


def handed_limitations(
    cleaning: Cleaning, version: CleanVersion, ready: dict[str, Any], gated: bool = False
) -> list[dict[str, Any]]:
    """Every limitation the clean version is handed on with, the errors left in it first."""
    return (
        errors_left(cleaning, version, gated=gated)
        + [
            # rows that may not be independent limit every result, whatever columns it uses
            {
                "id": x.id,
                "kind": x.kind,
                "text": text,
                "columns": [] if x.kind == UNITS_SPLIT else list(x.columns),
            }
            for x in cleaning.limitations()
            if (text := _as_it_stands(cleaning, version, x)) is not None
        ]  # fmt: skip
        + [
            {
                "id": f"{PHASE_EXIT}-{n}-{version.id}",
                "kind": PHASE_EXIT,
                "text": f"{text}, when the study moved on",
                "columns": [],
            }
            for n, text in enumerate(conditions_open(cleaning))
        ]  # fmt: skip
        + recipe_limitations(cleaning, version)
        + timing_open(cleaning, gated=gated)
        + checks_not_run(cleaning, ready)
        + findings_open(cleaning, version, gated=gated)
        + cleaning_capped(cleaning)
    )


def handoff(cleaning: Cleaning, *, gated: bool = False, purpose: str = PREDICT) -> dict[str, Any]:
    """The handoff document of the clean version now, valid against ``SCHEMA``.
    ``gated``: until ``outcome_open``, the open questions are left out (their number is in the
    readiness)."""
    version = cleaning.head()
    dv = cleaning.version
    checked = _verification(cleaning, version)
    ready = readiness(cleaning, version, purpose, gated)
    document = {
        "schema": SCHEMA_ID,
        "schema_version": HANDOFF_VERSION,
        "suite_version": version.suite_version,
        "dataset_version": {
            "id": dv.id,
            "raw_sha256": dv.raw_sha256,
            "tier1_sha256": dv.tier1_sha256,
            "source": dv.source,
            "rows": dv.rows,
            "columns": dv.columns,
        },
        "clean_version": {
            "id": version.id,
            "number": version.number,
            "branch": version.branch,
            "tier2_sha256": version.tier2_sha256,
            "recipe_sha256": version.recipe_sha256,
            "rows": version.rows,
            "columns": version.columns,
            "steps": len(version.recipe),
        },
        "outcome": cleaning.outcome,
        "positive_class": cleaning.positive(version.recipe),
        "constraints": constraints(cleaning, version),
        "views": [
            {
                "id": v.id,
                "name": v.name,
                "purpose": v.purpose,
                "columns": v.columns,
                "filters": v.filters,
                "reason": v.reason,
                "rows": v.rows,
                "tier3_sha256": v.tier3_sha256,
            }
            for v in views(cleaning, version)
        ],
        "readiness": ready,
        "limitations": handed_limitations(cleaning, version, ready, gated),
        "decisions": decisions(cleaning),
        "verification": None
        if checked is None
        else {
            "id": checked.id,
            "clean": checked.clean,
            **_limits(cleaning, version, checked, gated),
        },
        "open_questions": [
            {"id": q["id"], "column": q["column"], "question": q["question"]}
            for q in timing_questions(cleaning, gated=gated)
            if q["answer"] is None and not q["withheld"]
        ],
        "candidate_questions": [*Exploration(cleaning).questions(), *_raised(cleaning)],
        "understanding": understanding(cleaning),
        "candidates": [
            {
                "id": p.id,
                "description": p.description,
                "columns": list(p.columns),
                "run": p.run,
                "size": p.size,
                "reads_outcome": p.reads_outcome,
                "claim": claim_words(p),
                "status": p.status,
                "reason": p.status_reason,
                "evidence": list(p.status_evidence),
                "duplicate_of": p.duplicate_of,
                "question": p.question,
            }
            for p in Exploration(cleaning).patterns()
        ],  # fmt: skip
        "opportunities": [
            p.id for p in Exploration(cleaning).patterns() if p.status == "opportunity"
        ],
    }
    errors = schema_errors(document)
    if errors:  # a document of the core that breaks its own schema is a bug, not a refusal
        raise AssertionError("; ".join(errors))
    return document


def _rebuilt(
    cleaning: Cleaning, steps: list[Step], verifications: list[Verification]
) -> dict[str, Any]:
    """Whether the recipe the treatment left was built again from the original file and its
    steps hold (the ``rebuild`` and ``steps`` conditions of ``verify``), on the latest clean
    version; nothing to rebuild while no step is applied."""
    if not any(s.state == "approved" for s in steps):
        return _criterion("pass", "no step applied: nothing to rebuild")
    head = cleaning.head()
    checked = [v for v in verifications if v.clean_version == head.id]  # type: ignore[attr-defined]
    if not checked:
        return _criterion("unknown", "the latest recipe was not verified", clean_version=head.id)
    last = checked[-1]
    held = {c["name"]: c["holds"] for c in last.conditions}  # type: ignore[attr-defined]
    if held.get("rebuild") and held.get("steps"):
        return _criterion("pass", "the recipe rebuilds and its steps hold", verification=last.id)
    return _criterion(
        "fail", "the recipe does not rebuild or a step does not hold", verification=last.id
    )


def understanding(cleaning: Cleaning) -> dict[str, Any] | None:
    """The settled data context as the handoff carries it; None before one is settled."""
    from logos_dataset.context import context_of

    made = context_of(cleaning.record)
    if made is None:
        return None
    return {
        "context": made.id,
        "domain": made.domain,
        "domain_source": made.domain_source,
        "certainty": made.certainty,
        "datasheet": dict(made.datasheet),
        "unknowns": list(made.unknowns),
        "history": made.history,
        "prior_processing": list(made.prior_processing),
        "items": list(made.understanding),
    }


# ---- progress -----------------------------------------------------------------------------------


def _criterion(state: str, why: str, **evidence: Any) -> dict[str, Any]:
    return {"state": state, "why": why, "evidence": {k: v for k, v in evidence.items() if v}}


def _rows(
    cleaning: Cleaning, published: bool, critique: str | None
) -> dict[str, tuple[dict[str, dict[str, Any]], bool, dict[str, Any]]]:
    """Each phase's criteria (key -> state, reason, evidence), whether it started, and its
    counts. Every state is read from the record."""
    from logos_data.objects import Run
    from logos_dataset.context import context_of, understood
    from logos_dataset.coverage import unchecked
    from logos_dataset.dictionary import meanings, roles_of

    record = cleaning.record
    ends_here = getattr(record, "purpose", None) == ENDS_AT_DATA
    version_id = cleaning.version.id
    findings: list[Finding] = cleaning.findings()
    problems = [
        f for f in findings
        if f.kind not in NOT_PROBLEMS and not f.reads_outcome and f.source != "rejected"
    ]  # fmt: skip
    unclassified = [f for f in problems if f.status == "unknown" and not f.reason]
    steps: list[Step] = cleaning.steps()
    pending = [s for s in steps if s.state == "proposed"]
    columns = [c for c in record.items(Column) if version_id in c.based_on]
    clean_ids = {x.id for x in cleaning.versions()}
    verifications: list[Verification] = [
        v
        for v in record.items(Verification)
        if v.clean_version in clean_ids  # type: ignore[attr-defined]
    ]
    predictions = record.count(Prediction)
    outcome_looks = [k for k in record.items(Look) if k.check.startswith("eda_")]  # type: ignore[attr-defined]
    # a corrected pattern is a new version of it: the one it replaces is checked no more
    patterns = newest(list(record.items(Pattern)))
    runs = {r.id: r for r in record.items(Run)}
    mined = [r for r in runs.values() if str(getattr(r, "image", "")) in MINING_IMAGES]
    views_made = [v for v in record.items(PurposeView) if v.clean_version in clean_ids]  # type: ignore[attr-defined]
    given = answers(cleaning)
    open_questions = [q for q in timing_questions(cleaning) if q["answer"] is None]
    covered = any(True for _ in record.items(Coverage))
    sealed = cleaning.seal is not None
    no_outcome = cleaning.declared() and cleaning.outcome is None
    names = [str(c) for c in cleaning.frame.columns if c not in cleaning.protected]

    meant = {m.column: m for m in meanings(cleaning)}
    blank = [c for c in names if c not in meant]
    sourced = sum(1 for m in meant.values() if m.sourced)
    roles = roles_of(record, version_id)
    unit = [c for c, r in roles.items() if r == "unit"]
    one_row = one_row_per_case(record, version_id)
    context = context_of(record)
    unsure = [x["topic"] for x in (context.understanding if context else [])
              if x["confidence"] == "low"]  # fmt: skip

    ran = any(f.source == "library" for f in findings)
    gaps = unchecked(cleaning.coverage(keep=False)) if ran else []

    decided_steps = [s for s in steps if s.state in ("approved", "rejected")]
    approved_steps = [s for s in steps if s.state == "approved"]
    # a finding is decided by an approved step that names it or a decision to keep it as it is;
    # a rejected step decides nothing, nor does one that left on the clean table what it names:
    # the finding still waits for one
    kept = cleaning.kept()
    stepped, present = {f for s in approved_steps for f in s.findings}, still_present(cleaning)
    every = list(record.items(Finding))
    owed = decisions(cleaning)

    def settled(key: str, done: str, none: str) -> dict[str, Any]:
        """The criterion of the decisions of ``key``: none called for, all made, or which wait."""
        called = [d for d in owed if d["key"] == key]
        left = [d for d in called if d["state"] == "open"]
        if not called:
            return _criterion("na", none)
        if not left:
            return _criterion("pass", f"{done}: {called[-1]['how']}", decided=len(called))
        columns = [c for d in left for c in d["columns"]]
        return _criterion("unknown", f"not settled: {', '.join(columns)}", columns=columns)

    def decided(f: Finding) -> bool:  # a decision names one version of the finding
        ids = lineage(f, every)
        return bool(ids & kept) or bool(ids & stepped and not ids & present)

    # (a pile at an end that is a code's own rows waits with that code)
    errors = [
        f for f in problems
        if f.status == "error" and not decided(f)
        and same_code(f, problems) is None
    ]  # fmt: skip
    unchecked_patterns = [
        p for p in patterns
        if not p.correction and "tests" not in (getattr(runs.get(p.run), "output", None) or {})
    ]  # fmt: skip
    unchallenged = [p for p in patterns if p.reads_outcome and p.challenge_run is None]
    unassessed = [p for p in patterns if p.status == "pending"]
    outcome_read = bool(outcome_looks) or any(r.reads_outcome for r in runs.values())
    # the verification of the recipe now (an older pass says nothing of later steps); its
    # integrity is what blocks, the rest of it is carried to the handoff as limitations: no
    # data is clean on every check
    now = recipe_sha256(cleaning.recipe())
    current = {x.id for x in cleaning.versions() if x.recipe_sha256 == now}  # type: ignore[attr-defined]
    on_head = [v for v in verifications if v.clean_version in current]  # type: ignore[attr-defined]
    checked = on_head[-1] if on_head else None
    broken: list[str] = []
    if checked is not None:
        held_by = {c["name"]: c for c in checked.conditions}
        # integrity holds only where its conditions ran and hold
        broken = [n for n in VERIFY_INTEGRITY if not held_by.get(n, {}).get("holds")]

    rows: dict[str, tuple[dict[str, dict[str, Any]], bool, dict[str, Any]]] = {
        "choose": (
            {"data_version": _criterion("pass", "chosen", version=version_id)},
            True,
            {"data_version": version_id},
        ),
        "intake": (
            {
                "layer_read": _criterion(
                    "pass" if cleaning.version.tier1_sha256 else "fail",
                    "layer 1 rebuilds the file"
                    if cleaning.version.tier1_sha256
                    else "no typed layer was recorded",
                    tier1_sha256=cleaning.version.tier1_sha256,
                ),
                "seal_decided": (
                    _criterion("pass", "rows are sealed", seal=cleaning.seal.id)
                    if sealed
                    else _criterion("na", "no outcome: nothing to keep aside")
                    if no_outcome
                    else _criterion("unknown", "no seal yet: every claim stays exploratory")
                ),
            },
            True,
            {"sealed": sealed},
        ),
        "understand": (
            {
                "columns_read": (
                    _criterion(
                        "pass",
                        f"{sourced} of {len(meant)} meanings quote a source",
                        columns=len(names),
                        sourced=sourced,
                    )
                    if columns and not blank
                    else _criterion(
                        "unknown", f"{len(blank)} columns have no meaning yet", columns=blank
                    )
                ),  # fmt: skip
                "unit_settled": (
                    _criterion("pass", "the unit is a column", columns=unit)
                    if unit
                    else _criterion("pass", "each row is one case")
                    if one_row
                    # the sources do not say: settled as unknown, carried as a limitation
                    else _criterion("pass", "the unit cannot be established: a limitation")
                    if unit_unknown(cleaning)
                    else _criterion(
                        "unknown",
                        "; ".join(
                            ["what one row is, is not settled"]
                            + [x.text for x in cleaning.limitations() if x.kind == UNITS_SPLIT]
                        ),
                    )
                ),
                "context_settled": (
                    _criterion("unknown", "no data context yet")
                    if context is None
                    else _criterion(
                        "pass",
                        "every topic has a conclusion"
                        + (f"; of low confidence: {', '.join(unsure)}" if unsure else ""),
                        context=context.id,
                    )
                    if not (open_topics := understood(context))
                    else _criterion(
                        "unknown", f"not concluded on: {', '.join(open_topics)}", context=context.id
                    )
                ),
                "outcome_decided": (
                    _criterion("pass", f"the outcome is {cleaning.outcome}")
                    if cleaning.outcome is not None
                    else _criterion("pass", "declared: no outcome yet")
                    if no_outcome
                    else _criterion("unknown", "the aim is not settled")
                ),
                "timing_read": settled(
                    "timing",
                    "the columns a document times are settled",
                    "no document times a column",
                ),
            },
            bool(columns),
            {"columns": len(columns), "outcome": cleaning.outcome},
        ),
        "survey": (
            {
                "checks_ran": (
                    _criterion(
                        "pass",
                        f"the checks ran: {len(problems)} problems found",
                        problems=len(problems),
                    )
                    if ran
                    else _criterion("fail", "the checks did not run")
                ),  # fmt: skip
                "coverage": (
                    _criterion("pass", "every kind of error was checked or does not apply")
                    if ran and not gaps
                    else _criterion(
                        "unknown",
                        f"{len(gaps)} kinds of error not checked",
                        kinds=[e["kind"] for e in gaps],
                    )
                    if ran
                    else _criterion("unknown", "the checks did not run")
                ),  # fmt: skip
            },
            bool(columns),
            {"findings": len(findings)},
        ),
        "diagnose": (
            {
                "classified": (
                    _criterion(
                        "pass", f"{len(problems)} problems classified", problems=len(problems)
                    )
                    if ran and not unclassified
                    else _criterion(
                        "unknown",
                        f"{len(unclassified)} problems not classified",
                        findings=[f.id for f in unclassified],
                    )
                    if ran
                    else _criterion("unknown", "the checks did not run")
                ),  # fmt: skip
            },
            bool(findings),
            {
                "problems": len(problems),
                "unclassified": len(unclassified),
                "coverage_card": covered,
            },
        ),
        "treat": (
            {
                "decided": (
                    _criterion(
                        "pass",
                        f"{len(decided_steps)} steps decided; nothing else needs one",
                        steps=len(decided_steps),
                    )
                    if ran and not errors
                    else _criterion(
                        "unknown",
                        f"{len(errors)} errors have no decision",
                        findings=[f.id for f in errors],
                    )
                ),  # fmt: skip
                "rebuilt": _rebuilt(cleaning, steps, verifications),
                "none_pending": (
                    _criterion("pass", "no step waits")
                    if not pending
                    else _criterion(
                        "unknown",
                        f"{len(pending)} steps wait for the researcher",
                        steps=[s.id for s in pending],
                    )
                ),  # fmt: skip
            },
            bool(steps),
            {"steps": len(steps), "pending": len(pending), "clean_versions": len(clean_ids)},
        ),
        "explore": (
            {
                "explored": (
                    _criterion(
                        "pass",
                        f"looked at: methods run {len(mined)}, patterns noted {len(patterns)}, "
                        f"looks at the outcome {len(outcome_looks)}",
                        runs=len(mined),
                        patterns=len(patterns),
                        outcome_looks=len(outcome_looks),
                    )
                    if mined or patterns or outcome_looks
                    else _criterion("unknown", "no exploration recorded")
                ),  # fmt: skip
                "outcome_looked": (
                    _criterion("na", "the data has no outcome")
                    if cleaning.outcome is None
                    else _criterion(
                        "pass", "the outcome was looked at", outcome_looks=len(outcome_looks)
                    )
                    if outcome_looks
                    else _criterion("unknown", "no chart of the outcome was opened")
                ),  # fmt: skip
                "patterns_checked": (
                    _criterion("na", "no pattern recorded")
                    if not patterns
                    else _criterion("pass", f"{len(patterns)} patterns checked")
                    if not unchecked_patterns
                    else _criterion(
                        "unknown",
                        f"{len(unchecked_patterns)} patterns not checked against chance: "
                        + ", ".join(p.id for p in unchecked_patterns)
                        + " (data_pattern with a run that gives p values)",
                        patterns=[p.id for p in unchecked_patterns],
                    )
                ),  # fmt: skip
                "patterns_challenged": (
                    _criterion("na", "nothing of the outcome was read")
                    if not outcome_read
                    else _criterion(
                        "unknown",
                        "the outcome was looked at and nothing about it is handed on: what "
                        "carries it, or that nothing does, with the run that says so",
                    )
                    if not any(p.reads_outcome for p in patterns)
                    else _criterion("pass", "another explanation was tried for each")
                    if not unchallenged
                    else _criterion(
                        "unknown",
                        f"{len(unchallenged)} patterns about the outcome with no other "
                        "explanation tried",
                        patterns=[p.id for p in unchallenged],
                    )
                ),  # fmt: skip
                "patterns_assessed": (
                    _criterion("na", "no pattern recorded")
                    if not patterns
                    else _criterion("pass", f"{len(patterns)} patterns assessed")
                    if not unassessed
                    else _criterion(
                        "unknown",
                        f"{len(unassessed)} patterns still pending in the candidate registry: "
                        + ", ".join(p.id for p in unassessed),
                        patterns=[p.id for p in unassessed],
                    )
                ),  # fmt: skip
                "metric_settled": settled(
                    "class_metric",
                    "the score of the outcome is settled",
                    "no class outcome measured",
                ),
            },
            bool(predictions or outcome_looks or patterns or mined),
            {
                "predictions": predictions,
                "outcome_looks": len(outcome_looks),
                "patterns": len(patterns),
            },
        ),
        "verify": (
            {
                "verified": (
                    _criterion("unknown", NOT_VERIFIED)
                    if checked is None
                    else _criterion(
                        "fail",
                        f"{BROKEN}: " + "; ".join(broken),
                        verification=checked.id,
                    )
                    if broken
                    else _criterion(
                        "pass",
                        "it rebuilds and every step holds"
                        + ("" if checked.clean else "; what is not clean goes to the handoff"),
                        verification=checked.id,
                    )
                ),  # fmt: skip
                "critique": (
                    _criterion("pass", "the independent critique is done")
                    if critique == "done"
                    else _criterion(
                        "na", "no independent model is set: a limitation, not a critique"
                    )
                    if critique == "not_independent"
                    else _criterion("na", "the critique failed again: carried as a limitation")
                    if critique == "unavailable"
                    else _criterion("unknown", f"the critique is {critique or 'not run'}")
                    if critique == "running" or ends_here
                    else _criterion("na", UNREVIEWED[critique])
                ),
            },
            bool(verifications) or critique is not None,
            {"verifications": len(verifications), "critique": critique},
        ),
        "handoff": (
            {
                "published": (
                    _criterion("pass", "published")
                    if published
                    else _criterion("unknown", "not published")
                ),
            },
            published or bool(views_made or given),
            {
                "views": len(views_made),
                "answers": len(given),
                "open": len(open_questions),
                "published": published,
            },
        ),
    }
    return rows


def readings(
    cleaning: Cleaning | None,
    published: bool = False,
    critique: str | None = None,
    *,
    chosen: bool = False,
) -> dict[str, tuple[dict[str, dict[str, Any]], bool, dict[str, Any]]]:
    """Each phase's exit conditions read from the record (state, why, evidence), whether its
    work started and its counts: what the platform's phase engine shows (``logos_dataset.phases``).
    ``cleaning``: None for a Workspace the core holds no data version of yet: it is choosing one,
    or took one in (``chosen``) and has not read it. ``published``: a version published from the
    Workspace's recipe is active (the platform knows, not the core record). ``critique``: the
    state of the independent critique of the current data version and revision (``done``,
    ``not_independent``, ``running``, ``stale``, ``failed``, ``unavailable``, None when there is
    none); the verification is
    done only with a clean verification and a critique that ended
    (``logos_data.review.COMPLETE``)."""
    if cleaning is not None:
        return _rows(cleaning, published, critique)
    waiting = _criterion("unknown", "no data version is read yet")
    rows = {key: ({k: waiting for k, _ in EXITS[key]}, False, {}) for key, _ in PHASES}
    rows[FIRST] = ({"data_version": _criterion("pass", "chosen") if chosen else waiting}, True, {})
    return rows
