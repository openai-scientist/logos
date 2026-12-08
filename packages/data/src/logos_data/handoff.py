"""Phase 8: what the data stage hands the stages after it, in a form a machine reads.

- **Timing questions.** A column may be known only after the outcome (the length of the call that
  sold the deposit). ``timing_questions`` asks, for every column of the table but the outcome,
  whatever its p value, whether it is known before the outcome; the leakage check orders them,
  the strongest first. ``answer_timing`` records the answer, and a column known only after the
  outcome becomes a ``forbidden_column`` constraint.
- **Purpose views** (layer 3): the columns and rows of a clean version chosen for one purpose,
  every row filter with why. A view that holds the outcome may not hold a forbidden column, and no
  filter reads the outcome.
- **Readiness**: exploration, analysis or confirmation, each level by conditions code checks; the
  level is the highest one every condition below it reaches, so the worst problem sets it. The
  conditions of analysis follow the Workspace's purpose: ``predict_or_test`` needs the outcome;
  ``describe`` (a population, maybe weighted) needs the unit settled and the weights checked;
  ``explore`` and ``prepare_for_others`` need the outcome's conditions only once one is declared. A
  limitation of some columns (an unknown the researcher could not answer about them) lowers only
  those columns, and the purpose views that hold them, to exploration (``scoped``).
- **The label** counts the unknown findings that touch the views as they are now
  (``coverage.columns_in_use``), also those made after the verification.
- **Constraints from the roles**: a column of role ``unit`` hands on ``split_by_group``, one of role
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

from typing import Annotated, Any, Literal, get_args

import pandas as pd
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from logos_data.cleaning import LATE_OUTCOME, Cleaning, CleaningError
from logos_data.coverage import touches
from logos_data.dictionary import confirmed_roles, one_row_per_case, role_meanings
from logos_data.eda import OUTCOME_LOOK
from logos_data.explore import Exploration
from logos_data.layers import frame_sha256
from logos_data.objects import (
    CleanVersion,
    Column,
    Constraint,
    Coverage,
    Finding,
    Limitation,
    Look,
    PhaseEntered,
    PhaseSummary,
    Prediction,
    PurposeView,
    Step,
    TimingAnswer,
    Verification,
)
from logos_data.seal import UNITS_SPLIT, UNSEALED
from logos_data.steps import apply_recipe
from logos_data.suite import strengths

HANDOFF_VERSION = "1.2"  # 1.1: candidate_questions; 1.2: readiness.scoped
SCHEMA_ID = f"https://logos.local/schemas/data-handoff/{HANDOFF_VERSION}.json"
AFTER_OUTCOME = "known only after the outcome"
WITHHELD = "withheld until a prediction opens the chart of the outcome (eda/outcome)"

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
    ("choose", "Chọn dữ liệu"),
    ("intake", "Tiếp nhận"),
    ("understand", "Hiểu"),
    ("survey", "Khảo sát"),
    ("diagnose", "Chẩn đoán"),
    ("treat", "Xử lý"),
    ("explore", "Khám phá"),
    ("verify", "Kiểm chứng"),
    ("handoff", "Bàn giao"),
)
#: What each phase is for, in one sentence.
GOALS: dict[str, str] = {
    "choose": "Choose the dataset version this Workspace studies.",
    "intake": "Take the data in as it is and decide what to seal for confirmation.",
    "understand": "Know what each column means, where the data came from and what the outcome is.",
    "survey": "Run the checks over the whole table and see what they find.",
    "diagnose": "Classify every problem the checks found: an error, a signal or unknown.",
    "treat": "Decide the cleaning steps, each with its reason and approval.",
    "explore": "Look at the outcome only after stating what you expect to see.",
    "verify": "Rebuild the clean version, verify it and have it critiqued independently.",
    "handoff": "Hand the clean version, its constraints and its limits to the next stage.",
}
#: What code checks before a phase is done: (key, condition), every one must hold.
EXITS: dict[str, tuple[tuple[str, str], ...]] = {
    "choose": (("data_version", "a data version is chosen"),),
    "intake": (("seal_decided", "the seal is decided (rows sealed, or no seal by choice)"),),
    "understand": (
        ("columns_read", "the columns of the data version are read"),
        ("outcome_named", "the outcome is named"),
    ),
    "survey": (("findings", "the checks ran and gave findings"),),
    "diagnose": (("classified", "every problem finding is classified, none left unknown"),),
    "treat": (
        ("steps", "the cleaning steps are proposed"),
        ("none_pending", "no step waits for a decision"),
    ),
    "explore": (("outcome_looked", "the outcome was looked at after a prediction"),),
    "verify": (
        ("verified_clean", "a clean version passed the verification"),
        ("critique", "the independent critique is done, or no independent model is set"),
    ),
    "handoff": (("published", "a version made from this recipe is published"),),
}
#: Who does each kind of item of a phase's list of work (``_work``): ``system`` (code does it),
#: ``agent`` (a judgment from the documents, the data and the Skills) or ``researcher`` (only the
#: researcher knows or decides it). Every exit condition is a kind too: the item for an exit
#: condition no finer item serves. One source: the agent's questions and the cards follow it.
DOERS: dict[str, str] = {
    # exit conditions
    "data_version": "researcher",  # which data the study is about: theirs to choose
    "seal_decided": "researcher",
    "columns_read": "system",
    "outcome_named": "researcher",
    "findings": "system",
    "classified": "agent",
    "steps": "agent",
    "none_pending": "researcher",
    "outcome_looked": "agent",
    "verified_clean": "system",
    "critique": "system",
    "published": "researcher",
    # finer items
    "meaning": "agent",  # what a column means, from the documents and the data
    "outcome": "researcher",  # what to predict, and at what moment: the purpose
    "timing": "agent",  # whether a column is known before the outcome, from the documents
    "timing_suspected": "researcher",  # the same, for a column the data put in doubt
    "classify": "agent",  # an unknown finding: an error, a signal or unknown
    "answer_error": "agent",  # an error no step answers yet
    "decide_step": "researcher",  # a step waiting: on its own approval card
    "prediction": "researcher",  # what they expect of the outcome, in their words
    "outcome_look": "agent",  # the chart of the outcome, after the prediction
    "verify": "system",
    "entry_failed": "agent",  # the work of entering a phase failed: see why, do it again
}
#: The researcher's items an agent's question may serve; the others have their own card (a step's
#: approval, the seal, a change of phase, the publication).
ASKED = ("data_version", "outcome", "outcome_named", "timing_suspected", "prediction")

#: The kind of the limitation an exit condition not met at a move forward becomes.
PHASE_EXIT = "phase_exit_unmet"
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
    """A constraint as the stages after this one read it."""

    kind: ConstraintKind
    columns: list[str]
    value: Any = None
    binding: bool
    rule: str = Field(min_length=1)
    based_on: list[str]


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
    """A part of the data a limitation holds to a lower level than the rest: some columns, and the
    purpose views that hold them."""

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
    """An open question a pattern raised, generated after looking, with its source."""

    text: str
    source: str
    run: str
    label: str
    claim: str
    runs: int = Field(ge=0)
    looks: int = Field(ge=0)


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


def _mine(cleaning: Cleaning, kind: type) -> list[Any]:
    """The items of ``kind`` that rest on the data version (directly, or on its clean versions)."""
    own = {cleaning.version.id, *(v.id for v in cleaning.versions())}
    return [x for x in cleaning.record.items(kind) if own & set(x.based_on)]


def answers(cleaning: Cleaning) -> dict[str, TimingAnswer]:
    """The latest answer on each column."""
    out: dict[str, TimingAnswer] = {}
    for a in _mine(cleaning, TimingAnswer):
        out[a.column] = a
    return out


def _positive(cleaning: Cleaning) -> Any:
    for c in cleaning.record.items(Constraint):
        if c.kind == "positive_class" and cleaning.version.id in c.based_on:  # type: ignore[attr-defined]
            return c.value  # type: ignore[attr-defined]
    return None


def forbidden(cleaning: Cleaning) -> list[str]:
    return [c for c, a in answers(cleaning).items() if not a.known_before]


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


# ---- timing questions ---------------------------------------------------------------------------


def _question(column: str, outcome: str | None) -> str:
    return f"Is {column} known before {outcome or 'the outcome'} is observed?"


def _answered(answer: TimingAnswer) -> dict[str, Any]:
    return {"id": answer.id, "known_before": answer.known_before, "reason": answer.reason}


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
        if f.kind in RELATED and f.columns and f.columns[0] != cleaning.outcome:
            by_column.setdefault(f.columns[0], []).append(f)
    names = [str(c) for c in cleaning.frame.columns if c != cleaning.outcome]
    order = {c: i for i, c in enumerate(names)}
    size = strengths(cleaning.findings())
    names.sort(key=lambda c: (-size.get(c, 0.0), order[c]))
    given = answers(cleaning)
    if gated and not outcome_open(cleaning):
        waiting = [c for c in names if c not in given]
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


def answer_timing(
    cleaning: Cleaning, column: str, known_before: bool, reason: str, by: str
) -> tuple[TimingAnswer, Constraint | None]:
    """Record whether ``column`` is known before the outcome; a column known only after it is
    handed on as a forbidden predictor."""
    if column not in cleaning.frame.columns:
        raise HandoffError(f"no column {column}")
    if column == cleaning.outcome:
        raise HandoffError("the outcome is not asked about")
    if not reason.strip():
        raise HandoffError("an answer needs a reason")
    asked = [f.id for f in cleaning.findings() if f.kind in RELATED and f.columns[:1] == [column]]
    before = answers(cleaning).get(column)
    answer = TimingAnswer(
        column=column,
        known_before=known_before,
        reason=reason.strip(),
        by=by,
        version=1 if before is None else before.version + 1,
        based_on=[cleaning.version.id, *asked, *([before.id] if before else [])],
    )
    cleaning.record.append(answer)
    constraint = None
    if not known_before:
        constraint = Constraint(
            kind="forbidden_column",
            columns=[column],
            value={"why": AFTER_OUTCOME, "reason": answer.reason},
            based_on=[cleaning.version.id, answer.id],
        )
        cleaning.record.append(constraint)
    return answer, constraint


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
    clean = apply_recipe(cleaning.frame, version.recipe, cleaning.outcome)
    if not columns:
        raise HandoffError("a view needs at least one column")
    missing = [c for c in [*columns, *(f.get("column") for f in filters)] if c not in clean]
    if missing:
        raise HandoffError(f"no column {', '.join(str(c) for c in missing)}")
    if not reason.strip():
        raise HandoffError("a view needs a reason")
    for f in filters:
        if f.get("op") not in OPERATORS:
            raise HandoffError(f"filter operator one of {', '.join(OPERATORS)}")
        if not str(f.get("reason") or "").strip():
            raise HandoffError(f"the filter on {f['column']} needs a reason")
        if f["column"] == cleaning.outcome:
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
        reason=reason.strip(),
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


def _limits(cleaning: Cleaning, version: CleanVersion, checked: Verification) -> dict[str, Any]:
    """The limitations and label of ``checked`` for the views of ``version`` now: an unknown
    finding set aside then counts once a view holds its column, and the other way round."""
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
    label = checked.label.replace(
        f"còn {len(checked.limitations)} giới hạn", f"còn {len(limitations)} giới hạn"
    )
    return {"limitations": limitations, "label": label}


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
            "holds": bool(units) or single,
            "why": f"the unit is {', '.join(units)}"
            if units
            else "each row is one case"
            if single
            else "no unit is settled, nor that each row is one case",
        },
    ]
    weights = [
        c for c, m in role_meanings(cleaning.record, version_id).items() if m.role == "weight"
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


def readiness(cleaning: Cleaning, version: CleanVersion, purpose: str = PREDICT) -> dict[str, Any]:
    """The levels the clean version reaches, each by its conditions; those of analysis by the
    Workspace's ``purpose``."""
    checked = _verification(cleaning, version)
    open_questions = [q for q in timing_questions(cleaning) if q["answer"] is None]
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
    units_split = [x for x in cleaning.limitations() if x.kind == UNITS_SPLIT]
    late = [x for x in cleaning.limitations() if x.kind == LATE_OUTCOME]
    if checked_outcome:
        outcome_why = (
            "the relation to the outcome was checked after the seal"
            if seal is not None
            else "the relation to the outcome was checked on every row, with no seal"
        )
    elif seal is not None and not relation:
        outcome_why = "the relation to the outcome was not checked again since the seal"
    else:
        outcome_why = "the check of the relation to the outcome was skipped"
    verified = {
        "name": "verified_clean",
        "holds": bool(checked and checked.clean),
        "why": _limits(cleaning, version, checked)["label"]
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
                    else "leakage is not checked: no analysis rests on columns that may leak",
                },
                {
                    "name": "timing_answered",
                    "holds": not open_questions,
                    "why": "every timing question is answered"
                    if not open_questions
                    else f"{len(open_questions)} timing questions open"
                    + ("" if outcome_open(cleaning) else f", {WITHHELD}"),
                },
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
                    "name": "units_kept_together",
                    "holds": not units_split,
                    "why": units_split[0].text
                    if units_split
                    else "no unit has rows on both sides of the seal",
                },
            ],
        },
    ]
    if purpose == DESCRIBE:
        levels[1]["conditions"] = _described(cleaning, verified)
    elif purpose != PREDICT and cleaning.outcome is None:
        levels[1]["conditions"] = [verified]  # no outcome is asked for: none to check
    reached = "exploration"
    still = True
    for level in levels:
        level["reached"] = still and all(c["holds"] for c in level["conditions"])
        still = level["reached"]
        if still:
            reached = level["level"]
    scoped = [
        {
            "columns": list(x.columns),
            "views": [v.id for v in views(cleaning, version) if set(v.columns) & set(x.columns)],
            "level": "exploration",
            "limitation": x.id,
            "why": x.text,
        }
        for x in cleaning.limitations()
        if x.columns and x.kind != UNITS_SPLIT
    ]
    return {"level": reached, "levels": levels, "scoped": scoped}


# ---- the document -------------------------------------------------------------------------------


def constraints(cleaning: Cleaning, version: CleanVersion | None = None) -> list[dict[str, Any]]:
    """Every constraint on the data version and on the steps of ``version``'s recipe (the head
    by default), as the stages after this one read them. A forbidden column whose latest answer
    changed, or a step no longer in the Working Revision, is not handed on."""
    given = answers(cleaning)
    version = version or cleaning.head()
    folded = {s.id for s in cleaning.steps() if s.state == "in_fold"}
    own = {cleaning.version.id, *(e["step"] for e in version.recipe), *folded}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in cleaning.record.items(Constraint):
        if not own & set(c.based_on):  # another data version's, or a step no longer approved
            continue
        if c.kind == "forbidden_column":
            latest = given.get(c.columns[0])
            if latest is None or latest.known_before or latest.id not in c.based_on:
                continue
        if c.id in seen or c.kind not in RULES:
            continue
        seen.add(c.id)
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
            }
        )
    given_kinds = {(c["kind"], tuple(c["columns"])) for c in out}
    for kind, columns, value, based_on in _from_roles(cleaning):
        if (kind, tuple(columns)) in given_kinds:
            continue
        out.append(
            {
                "kind": kind,
                "columns": columns,
                "value": value,
                "binding": kind in BINDING,
                "rule": RULES[kind],
                "based_on": based_on,
            }
        )
    return out


def _from_roles(cleaning: Cleaning) -> list[tuple[str, list[str], Any, list[str]]]:
    """The constraints the roles of the columns hand on: (kind, columns, value, based on)."""
    meant = {
        c: m
        for c, m in role_meanings(cleaning.record, cleaning.version.id).items()
        if c != cleaning.outcome and c in cleaning.frame.columns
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
        out.append(("split_by_group", units, None, based(units)))
    if times:
        out.append(("keep_row_order", times[:1], None, based(times[:1])))
        out.append(("time_index", times, None, based(times)))
    if weights:
        out.append(("weights", weights, None, based(weights)))
    if strata or clusters:
        design = {"stratum": strata, "cluster": clusters}
        out.append(("survey_design", [*strata, *clusters], design, based([*strata, *clusters])))
    return out


def handoff(cleaning: Cleaning, *, gated: bool = False, purpose: str = PREDICT) -> dict[str, Any]:
    """The handoff document of the clean version now, valid against ``SCHEMA``.
    ``gated``: until ``outcome_open``, the open questions are left out (their number is in the
    readiness)."""
    version = cleaning.head()
    dv = cleaning.version
    checked = _verification(cleaning, version)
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
        "positive_class": _positive(cleaning),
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
        "readiness": readiness(cleaning, version, purpose),
        "verification": None
        if checked is None
        else {
            "id": checked.id,
            "clean": checked.clean,
            **_limits(cleaning, version, checked),
        },
        "open_questions": [
            {"id": q["id"], "column": q["column"], "question": q["question"]}
            for q in timing_questions(cleaning, gated=gated)
            if q["answer"] is None and not q["withheld"]
        ],
        "candidate_questions": Exploration(cleaning).questions(),
    }
    errors = schema_errors(document)
    if errors:  # a document of the core that breaks its own schema is a bug, not a refusal
        raise AssertionError("; ".join(errors))
    return document


# ---- progress -----------------------------------------------------------------------------------


def _state(done: bool, started: bool) -> str:
    return "done" if done else ("in_progress" if started else "not_started")


#: The states of the independent critique a verification needs (the platform keeps it): run on
#: this data version and revision, or not run because no independent model is set
#: ("chưa phản biện độc lập", a limitation). Missing or stale, the verification is not done.
CRITIQUE_DONE = ("done", "not_independent")


def current_phase(record: Any, *, has_data: bool = True) -> str:
    """The phase of the last ``PhaseEntered``; with none, ``WITH_DATA`` once there is a data
    version, else ``FIRST``."""
    entered: list[PhaseEntered] = list(record.items(PhaseEntered)) if record is not None else []
    if entered:
        return entered[-1].phase
    return WITH_DATA if has_data else FIRST


def _rows(
    cleaning: Cleaning, published: bool, critique: str | None
) -> dict[str, tuple[dict[str, bool], bool, dict[str, Any]]]:
    """Each phase's exit conditions (key -> holds), whether it started, and its counts."""
    record = cleaning.record
    findings: list[Finding] = cleaning.findings()
    problems = [f for f in findings if f.kind not in ("clear", "skipped") and not f.reads_outcome]
    unknown = [f for f in problems if f.status == "unknown"]
    steps: list[Step] = cleaning.steps()
    pending = [s for s in steps if s.state == "proposed"]
    columns = [c for c in record.items(Column) if cleaning.version.id in c.based_on]
    clean_ids = {x.id for x in cleaning.versions()}
    verifications: list[Verification] = [
        v
        for v in record.items(Verification)
        if v.clean_version in clean_ids  # type: ignore[attr-defined]
    ]
    predictions = record.count(Prediction)
    outcome_looks = [k for k in record.items(Look) if k.check.startswith("eda_")]  # type: ignore[attr-defined]
    views_made = [v for v in record.items(PurposeView) if v.clean_version in clean_ids]  # type: ignore[attr-defined]
    given = answers(cleaning)
    open_questions = [q for q in timing_questions(cleaning) if q["answer"] is None]
    covered = any(True for _ in record.items(Coverage))
    sealed = cleaning.seal is not None
    return {
        "choose": ({"data_version": True}, True, {"data_version": cleaning.version.id}),
        "intake": ({"seal_decided": sealed}, True, {"sealed": sealed}),
        "understand": (
            {"columns_read": bool(columns), "outcome_named": cleaning.outcome is not None},
            bool(columns),
            {"columns": len(columns), "outcome": cleaning.outcome},
        ),
        "survey": ({"findings": bool(findings)}, bool(columns), {"findings": len(findings)}),
        "diagnose": (
            {"classified": bool(findings) and not unknown},
            bool(findings),
            {"problems": len(problems), "unclassified": len(unknown), "coverage_card": covered},
        ),
        "treat": (
            {"steps": bool(steps), "none_pending": not pending},
            bool(steps),
            {"steps": len(steps), "pending": len(pending), "clean_versions": len(clean_ids)},
        ),
        "explore": (
            {"outcome_looked": bool(outcome_looks)},
            bool(predictions or outcome_looks),
            {"predictions": predictions, "outcome_looks": len(outcome_looks)},
        ),
        "verify": (
            {
                "verified_clean": any(v.clean for v in verifications),
                "critique": critique in CRITIQUE_DONE,
            },
            bool(verifications) or critique is not None,
            {"verifications": len(verifications), "critique": critique},
        ),
        "handoff": (
            {"published": published},
            published or bool(views_made or given),
            {
                "views": len(views_made),
                "answers": len(given),
                "open": len(open_questions),
                "published": published,
            },
        ),
    }


def _item(kind: str, id_: str, exit_: str | None, text: str, **more: Any) -> dict[str, Any]:
    return {"id": id_, "kind": kind, "doer": DOERS[kind], "exit": exit_, "text": text, **more}


def _work(
    cleaning: Cleaning, met: dict[str, dict[str, bool]], critique: str | None
) -> dict[str, list[dict[str, Any]]]:
    """What each phase still needs, item by item, each with the id the agent's tools take, in
    the order the items depend on each other (a column's meaning before the outcome, the outcome
    before the timing of the columns). ``exit``: the exit condition an item serves, None for the
    judgment a phase asks besides its exit conditions. An exit condition not met that no item
    here names gets one from its text (``progress``)."""
    record = cleaning.record
    out: dict[str, list[dict[str, Any]]] = {key: [] for key, _ in PHASES}
    columns = [str(c) for c in cleaning.frame.columns]
    meant = role_meanings(record, cleaning.version.id)
    for column in columns:
        if column not in meant:
            out["understand"].append(_item(
                "meaning", f"meaning:{column}", None,
                f"say what column {column} means, with its role (data_propose_meaning)",
                column=column,
            ))  # fmt: skip
    if cleaning.outcome is None:
        out["understand"].append(_item(
            "outcome", "outcome", "outcome_named",
            "the researcher's purpose: what to predict and at what moment; then settle the role "
            "outcome of its column once it has a meaning (data_confirm_role), or declare that "
            "the data has none",
        ))  # fmt: skip
    else:
        given = answers(cleaning)
        doubted = {f.columns[0] for f in cleaning.findings() if f.kind in RELATED and f.columns}
        for column in columns:  # the table's order: the order of the leakage check reads y
            if column != cleaning.outcome and column not in given:
                kind = "timing_suspected" if column in doubted else "timing"
                out["understand"].append(_item(
                    kind, f"timing:{column}", None,
                    f"settle whether {column} is known before the outcome (data_settle_timing)"
                    + ("; the data put it in doubt: ask the researcher" if column in doubted
                       else ", from the documents"),
                    column=column,
                ))  # fmt: skip
    findings: list[Finding] = cleaning.findings()
    problems = [f for f in findings if f.kind not in ("clear", "skipped") and not f.reads_outcome]
    for f in problems:
        if f.status == "unknown":
            out["diagnose"].append(_item(
                "classify", f.id, "classified",
                f"classify finding {f.id} ({f.kind} on {', '.join(f.columns) or 'the table'}): "
                "an error, a signal or unknown",
                finding_kind=f.kind, columns=list(f.columns),
            ))  # fmt: skip
    steps: list[Step] = cleaning.steps()
    answered = {fid for s in steps if s.state != "rejected" for fid in s.findings}
    for f in problems:
        if f.status == "error" and f.id not in answered and not set(f.based_on) & answered:
            out["treat"].append(_item(
                "answer_error", f.id, None,
                f"propose a step that answers the error {f.id} ({f.kind} on "
                f"{', '.join(f.columns) or 'the table'}), or say why none",
                finding_kind=f.kind, columns=list(f.columns),
            ))  # fmt: skip
    for step in steps:
        if step.state == "proposed":
            out["treat"].append(_item(
                "decide_step", step.id, "none_pending",
                f"step {step.id} ({step.kind} on {', '.join(step.columns) or 'no column'}) waits "
                "for the researcher's decision",
                step_kind=step.kind, columns=list(step.columns),
            ))  # fmt: skip
    if not met["explore"]["outcome_looked"]:
        if not stated(record):
            out["explore"].append(_item(
                "prediction", "prediction", "outcome_looked",
                "state what you expect to see of the outcome before any chart of it",
            ))  # fmt: skip
        out["explore"].append(_item(
            "outcome_look", "outcome_look", "outcome_looked",
            "look at the outcome after the prediction",
        ))  # fmt: skip
    # a step left waiting shows again before the handoff: publishing waits on it
    out["handoff"].extend(i for i in out["treat"] if i["kind"] == "decide_step")
    if not met["verify"]["verified_clean"]:
        out["verify"].append(_item(
            "verify", "verify", "verified_clean",
            "rebuild the clean version and verify it (data_verify)",
        ))  # fmt: skip
    if not met["verify"]["critique"]:
        out["verify"].append(_item(
            "critique", "critique", "critique",
            f"the independent critique is {critique or 'not run'}: it runs after a verification",
            state=critique,
        ))  # fmt: skip
    return out


def stated(record: Any) -> bool:
    """Whether a prediction with content (columns expected or the researcher's words) is
    recorded: one with neither states nothing."""
    return any(
        p.expected or p.note.strip()  # type: ignore[attr-defined]
        for p in record.items(Prediction)
    )


def _completed(work: list[dict[str, Any]], key: str, met: dict[str, bool]) -> list[dict[str, Any]]:
    """``work`` with one item for each exit condition not met that no item of it serves."""
    served = {i["exit"] for i in work}
    own = [_item(k, k, k, text) for k, text in EXITS[key] if not met[k] and k not in served]
    return [*work, *own]


def progress(
    cleaning: Cleaning | None,
    published: bool = False,
    critique: str | None = None,
    *,
    chosen: bool = False,
    failed: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """The nine phases, each with its goal, its exit conditions (each with whether it holds),
    its state, whether it is the current phase and the counts it rests on. A phase is done when
    every exit condition holds. ``cleaning``: None for a Workspace the core holds no data
    version of yet: it is choosing one, or took one in (``chosen``) and has not read it.
    ``published``: a version published from the Workspace's recipe is active
    (the platform knows, not the core record); the handoff is done while it is. ``critique``:
    the state of the independent critique of the current data version and revision (``done``,
    ``not_independent``, ``running``, ``stale``, None when there is none); the verification is
    done only with a clean verification and a critique in ``CRITIQUE_DONE``.

    Each phase carries its list of work (``todo``, see ``_work``): empty only when its exit
    conditions hold and the judgment it asks is done. ``failed``: the work code did on entering
    a phase that failed (phase -> why), an item of that phase's list."""
    if cleaning is None:
        rows = {key: ({k: False for k, _ in EXITS[key]}, False, {}) for key, _ in PHASES}
        rows[FIRST] = ({"data_version": chosen}, True, {})
        now = WITH_DATA if chosen else FIRST
        work: dict[str, list[dict[str, Any]]] = {key: [] for key, _ in PHASES}
    else:
        rows = _rows(cleaning, published, critique)
        now = current_phase(cleaning.record)
        work = _work(cleaning, {k: v[0] for k, v in rows.items()}, critique)
    for phase, why in (failed or {}).items():
        work[phase].insert(0, _item(
            "entry_failed", f"entry:{phase}", None,
            f"the work code does on entering this phase failed: {why}", reason=why,
        ))  # fmt: skip
    out = []
    for number, (key, name) in enumerate(PHASES):
        met, started, counts = rows[key]
        done = all(met.values())
        out.append(
            {
                "phase": number,
                "key": key,
                "name": name,
                "goal": GOALS[key],
                "state": _state(done, started or key == now),
                "current": key == now,
                "exit": [{"key": k, "text": text, "met": met[k]} for k, text in EXITS[key]],
                "todo": _completed(work[key], key, met),
                **counts,
            }
        )
    return out


_NOT_COUNTS = {"phase", "key", "name", "goal", "state", "current", "exit", "todo"}


def _open(phase: dict[str, Any]) -> list[str]:
    return [c["text"] for c in phase["exit"] if not c["met"]]


def phase_change(
    cleaning: Cleaning, to: str, *, published: bool = False, critique: str | None = None
) -> dict[str, Any]:
    """What moving to ``to`` would record, written nowhere: the phase left, the direction, the
    counts of the phase left and the exit conditions not met (of the phase left and of every
    phase moved past going forward, each to become a limitation)."""
    keys = [key for key, _ in PHASES]
    if to not in keys:
        raise CleaningError(f"no phase {to!r}: one of {', '.join(keys)}")
    phases = progress(cleaning, published, critique)
    now = next(p for p in phases if p["current"])
    if to == now["key"]:
        raise CleaningError(f"the study is in phase {to} already")
    back = keys.index(to) < now["phase"]
    passed = [now] if back else phases[now["phase"] : keys.index(to)]
    unmet = [f"{p['name']}: {text}" for p in passed for text in _open(p)]
    return {
        "from": now["key"],
        "to": to,
        "back": back,
        "counts": {k: v for k, v in now.items() if k not in _NOT_COUNTS},
        "open": unmet,
        "carried": [] if back else unmet,
    }


def change_phase(
    cleaning: Cleaning,
    to: str,
    *,
    by: str,
    summary: str,
    reason: str | None = None,
    published: bool = False,
    critique: str | None = None,
) -> tuple[PhaseSummary, PhaseEntered, list[Limitation]]:
    """Move the study to phase ``to``: a ``PhaseSummary`` of the phase left (``summary``, in
    plain words, with the counts and the open conditions code adds) and a ``PhaseEntered``.
    Going back needs a ``reason``. Going forward with exit conditions not met is allowed: each
    becomes a limitation of the data version, carried to the handoff."""
    if not summary.strip():
        raise CleaningError("a change of phase needs a summary of what was done")
    plan = phase_change(cleaning, to, published=published, critique=critique)
    reason = (reason or "").strip() or None
    if plan["back"] and reason is None:
        raise CleaningError("going back to an earlier phase needs a reason")
    number = cleaning.record.count(PhaseEntered) + 1
    target = dict(PHASES)[to]
    limits = [
        cleaning.add_limitation(PHASE_EXIT, f"{text} (not met when the study moved to {target})")
        for text in plan["carried"]
    ]
    done = PhaseSummary(
        phase=plan["from"],
        text=summary.strip(),
        open=plan["open"],
        counts=plan["counts"],
        by=by,
        number=number,
        based_on=[cleaning.version.id],
    )
    cleaning.record.append(done)
    entered = PhaseEntered(
        phase=to, from_phase=plan["from"], reason=reason, by=by, number=number,
        based_on=[cleaning.version.id, done.id],
    )  # fmt: skip
    cleaning.record.append(entered)
    return done, entered, limits
