"""One record of a scientific decision, written once by the stage that makes it and read by every
later stage from the hand-off objects.

A ``Decision`` says what was decided (``kind``, ``subject``, ``value``), who decided it and why
(``by``, ``reason``, ``evidence_refs``) and how far it stands (``status``). A later decider with
more authority does not erase an earlier record: the earlier one stays, ``overruled``, and names
the record that replaced it. Authority runs researcher over agent over code.

- ``proposed``: offered, and nobody stands behind it yet (a code default resting only on a rule,
  a one-shot model reading).
- ``standing``: an agent stated it with a reason, or code derived it from a confirmed fact, and
  the researcher has not objected. An agent's premise of a claim (the order of a column, the role
  of a third column, the adjustment set) stands only on evidence code can check: a passage of a
  file the stage read, or an earlier answer of the researcher.
- ``confirmed``: the researcher said so.
- ``overruled``: a later decider with more authority replaced it.

Each hand-off object carries the records as they stand when it is published: the records of the
objects it was built on, with their present status, and its own after them."""

from collections.abc import Iterable, Sequence
from typing import Any, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from logos_contract.base import ContractModel

__all__ = [
    "ADJUSTMENT_SET",
    "ANSWER_SELECTED",
    "AUTHORITY",
    "CLAIM",
    "EXPOSURE_FORM",
    "FAMILY",
    "NEXT_STEP",
    "ROWS_KEPT",
    "COLUMN_MEANING",
    "COLUMN_MEASURE",
    "COLUMN_ROLE",
    "COLUMN_TIME",
    "COLUMN_TYPE",
    "COLUMN_UNIT",
    "COVARIATE_ROLE",
    "COVARIATE_ROLES",
    "DERIVED_ROLES",
    "DIRECTION",
    "ROLE_PARTS",
    "Challenge",
    "Decision",
    "RolePart",
    "RoleParts",
    "RoleReading",
    "TimePart",
    "differing_parts",
    "missing_parts",
    "part_words",
    "parts_words",
    "role_of",
    "DecisionBy",
    "DecisionStatus",
    "FITNESS",
    "GAP",
    "HYPOTHESIS_AIM",
    "MARGIN",
    "MECHANISM",
    "ORIGIN_PART",
    "QUESTION_COLUMN",
    "SENSITIVE",
    "STATUS_RANK",
    "in_force",
    "of_kind",
    "role_subject",
]

DecisionBy = Literal["code", "agent", "researcher"]
DecisionStatus = Literal["proposed", "standing", "confirmed", "overruled"]
#: Who outranks whom: a higher number may overrule a lower one.
AUTHORITY: dict[str, int] = {"code": 0, "agent": 1, "researcher": 2}

# The kinds a stage writes. The subject of a column kind is the column name.
#: What a column holds, in words.
COLUMN_MEANING = "column_meaning"
#: The unit of a numeric column.
COLUMN_UNIT = "column_unit"
#: The storage type of a column.
COLUMN_TYPE = "column_type"
#: How a column measures (nominal, ordinal, count, scale), whole numbers among them.
COLUMN_MEASURE = "column_measure"
#: The role of a column in the question (exposure, outcome, covariate, filter, key, other).
COLUMN_ROLE = "column_role"
#: When a column was fixed, as a tier of the timeline: before, concurrent, after or unknown.
COLUMN_TIME = "column_time"
#: Which column covers one requirement of the question; the subject is ``<kind>:<requirement>``.
QUESTION_COLUMN = "question_column"
#: The kind of sensitive attribute a column holds, or None when it holds none.
SENSITIVE = "sensitive"
#: The verdict of the table for the question; the subject is ``table``.
FITNESS = "fitness"
#: One part of where the data came from (created_by, collected_when, ...); the subject is the part.
ORIGIN_PART = "origin_part"
#: Why a hypothesis is proposed: ``new``, ``replicate`` or ``sharpen``; the subject is its id.
HYPOTHESIS_AIM = "hypothesis_aim"
#: The predicted direction of a hypothesis (``> 0``, ``< 0``, ``!= 0``, ``≈ 0``); subject its id.
DIRECTION = "direction"
#: How the exposure of a hypothesis would change its outcome; the subject is its id.
MECHANISM = "mechanism"
#: What a third column is to the pair of a hypothesis; the subject is ``role_subject(...)``.
COVARIATE_ROLE = "covariate_role"
#: The gaps of the evidence map the review works on; the subject is ``gaps``.
GAP = "gap"
#: The smallest effect of interest a hypothesis suggests; the subject is its id.
MARGIN = "margin"
# The kinds the design and execution stages write; the subject is a hypothesis id.
#: The columns the main program adjusts for, a sorted list.
ADJUSTMENT_SET = "adjustment_set"
#: How the main program enters the exposure (``linear``, ``categorical``, a transform's name).
EXPOSURE_FORM = "exposure_form"
#: Which rows the main program keeps: ``{"filters": [...], "population": [...]}``.
ROWS_KEPT = "rows_kept"
#: The family of the main program (``ols``, ``logit``, ...).
FAMILY = "family"
#: The claim the result allows (``supported``, ``conditional``, ...).
CLAIM = "claim"
#: The next step the result calls for (``NextStepKind``).
NEXT_STEP = "next_step"
#: Which locked answer of a conditional claim the researcher selected, with the order of the
#: columns it rests on: ``{"experiment_id", "columns", "order"}``.
ANSWER_SELECTED = "answer_selected"

#: The values of a ``covariate_role``. ``cannot_tell``: the parts stated leave the role open.
#: ``contested``: two independent readings of the parts give two roles (``Decision.readings``).
COVARIATE_ROLES = (
    "common_cause",
    "mediator",
    "collider",
    "not_a_cause",
    "cannot_tell",
    "contested",
)
#: The roles the parts can give.
DERIVED_ROLES = COVARIATE_ROLES[:5]


def role_subject(exposure: str, outcome: str, column: str) -> str:
    """The subject of a ``covariate_role``: what ``column`` is to the pair exposure, outcome."""
    return f"{exposure}->{outcome}:{column}"


class RolePart(ContractModel):
    """One part of the role of a third column: the answer, one sentence on why, and where it is
    known from (an evidence ref such as ``card:c3`` or ``passage:document:p4``); an empty
    ``source`` means the part is assumed."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    answer: Literal["yes", "no", "cannot_tell"]
    sentence: str = Field(min_length=1, description="One sentence on why.")
    source: str = Field(
        "",
        description="Where it is known from: the evidence ref you read (card:<id>, "
        "passage:<kind>:<locator>); empty when you assume it.",
    )


class TimePart(ContractModel):
    """When the column is fixed relative to the exposure, with the same sentence and source."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    answer: Literal["before", "same_time", "after", "cannot_tell"]
    sentence: str = Field(min_length=1, description="One sentence on why.")
    source: str = Field(
        "",
        description="Where it is known from: the evidence ref you read; empty when you assume it.",
    )


#: The parts of a role, in the order a reader asks them.
ROLE_PARTS = (
    "exposure_changes_it",
    "outcome_changes_it",
    "it_changes_exposure",
    "it_changes_outcome",
    "fixed",
)


class RoleParts(ContractModel):
    """The parts a role of a third column is derived from (``role_of``)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    exposure_changes_it: RolePart = Field(description="Can the exposure change this column?")
    outcome_changes_it: RolePart = Field(description="Can the outcome change this column?")
    it_changes_exposure: RolePart = Field(description="Can this column change the exposure?")
    it_changes_outcome: RolePart = Field(description="Can this column change the outcome?")
    fixed: TimePart = Field(
        description="When is this column fixed relative to the exposure: before, at the same "
        "time, after, or cannot tell?"
    )


class RoleReading(ContractModel):
    """One reading of the parts of a column: the proposal of the stage's agent, or the
    independent reading of a second call that never saw the proposal (``challenge``)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    by: Literal["proposal", "challenge"]
    role: str
    parts: RoleParts
    #: The record the reading comes from, when it is one.
    record_id: str | None = None


class Challenge(ContractModel):
    """A confirmed review finding about one record, attached to it. It is ``open`` until the
    deciding agent answers: it changed the record (``changed``), or kept it with a reason that
    names the finding (``kept``)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    id: str = Field(min_length=1)
    #: The stage whose review raised it.
    stage: str = Field(min_length=1)
    severity: str = ""
    issue: str
    state: Literal["open", "kept", "changed"] = "open"
    answer: str = ""


def _completions(answers: dict[str, str]) -> list[dict[str, bool]]:
    """Every way of reading the ``cannot_tell`` parts as yes or no."""
    found: list[dict[str, bool]] = [{}]
    for key, answer in answers.items():
        values = (True, False) if answer == "cannot_tell" else (answer == "yes",)
        found = [{**f, key: v} for f in found for v in values]
    return found


def _role_of_complete(p: dict[str, bool]) -> str | None:
    """The role of a column whose four parts are each yes or no; None for a feedback loop (the
    exposure changes it and it changes the exposure, or the same with the outcome), which the
    parts cannot place."""
    if (p["exposure_changes_it"] and p["it_changes_exposure"]) or (
        p["outcome_changes_it"] and p["it_changes_outcome"]
    ):
        return None
    if p["exposure_changes_it"] and p["outcome_changes_it"]:
        return "collider"
    if p["exposure_changes_it"] and p["it_changes_outcome"]:
        return "mediator"
    if p["it_changes_exposure"] and p["it_changes_outcome"]:
        return "common_cause"
    return "not_a_cause"


def role_of(parts: RoleParts) -> str:
    """The role the parts give, by the definitions: a common cause changes the exposure and the
    outcome and is changed by neither; a mediator is changed by the exposure and changes the
    outcome; a collider is changed by the exposure and by the outcome; any other column is
    ``not_a_cause``. When it is fixed says what can change it: a column fixed before the
    exposure is changed by neither the exposure nor the outcome, and a column fixed after the
    exposure does not change it. A part left ``cannot_tell`` is read both ways; the role is
    ``cannot_tell`` unless every reading gives the same one, and parts that contradict the time
    (or form a loop) give ``cannot_tell``."""
    answers = {key: getattr(parts, key).answer for key in ROLE_PARTS[:4]}
    fixed = parts.fixed.answer
    fixed_by_time = []
    if fixed == "before":
        fixed_by_time = ["exposure_changes_it", "outcome_changes_it"]
    elif fixed == "after":
        fixed_by_time = ["it_changes_exposure"]
    for key in fixed_by_time:
        if answers[key] == "yes":
            return "cannot_tell"
        answers[key] = "no"
    roles = {_role_of_complete(p) for p in _completions(answers)}
    return roles.pop() if len(roles) == 1 and None not in roles else "cannot_tell"


_PART_WORDS = {
    "exposure_changes_it": "the exposure changes it",
    "outcome_changes_it": "the outcome changes it",
    "it_changes_exposure": "it changes the exposure",
    "it_changes_outcome": "it changes the outcome",
    "fixed": "fixed relative to the exposure",
}


def part_words(key: str, part: RolePart | TimePart) -> str:
    """One part in words: the question, the answer, the sentence and where it is known from."""
    known = f"from {part.source}" if part.source else "assumed"
    return f"{_PART_WORDS[key]}: {part.answer.replace('_', ' ')} ({known}): {part.sentence}"


def parts_words(parts: RoleParts) -> str:
    """Every part in words, the reason of a role derived from them."""
    return "; ".join(part_words(key, getattr(parts, key)) for key in ROLE_PARTS)


def differing_parts(first: RoleParts, second: RoleParts) -> list[str]:
    """The parts whose answers differ between two readings."""
    return [k for k in ROLE_PARTS if getattr(first, k).answer != getattr(second, k).answer]


def missing_parts(given: Any) -> list[str]:
    """The parts a stated role lacks: every part of ``ROLE_PARTS`` absent from ``given`` (a dict
    of parts, or None for a role given as a bare word)."""
    given = given if isinstance(given, dict) else {}
    return [key for key in ROLE_PARTS if not given.get(key)]


class Decision(ContractModel):
    """One decision, with who made it, why, on what evidence and how far it stands."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    #: What it is about: a column, a pair (``role_subject``), a hypothesis id, ``table``, ``plan``.
    subject: str = Field(min_length=1)
    value: Any = None
    by: DecisionBy
    reason: str = ""
    #: What it rests on, each ``<kind>:<id>`` (``card:c3``, ``adjustment_evidence:H1/age``,
    #: ``codebook:page 4``, ``file:label``).
    evidence_refs: list[str] = Field(default_factory=list)
    status: DecisionStatus
    overruled_by: str | None = None
    #: The stage that wrote it: dataset, hypothesis, experiment_design, execution.
    stage: str = Field(min_length=1)
    at: str = Field(min_length=1)  # ISO 8601
    #: For a ``covariate_role``: the parts its role is derived from (``role_of``).
    parts: RoleParts | None = Field(default=None, exclude_if=lambda value: value is None)
    #: For a ``contested`` role: the two readings that disagree, the proposal first.
    readings: list[RoleReading] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: Confirmed review findings about this record and how the deciding agent answered each.
    challenges: list[Challenge] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _honest(self) -> Self:
        if (self.status == "overruled") != (self.overruled_by is not None):
            raise ValueError("an overruled decision names the decision that replaced it")
        if self.status == "confirmed" and self.by != "researcher":
            raise ValueError("only the researcher confirms a decision")
        if self.by == "researcher" and self.status in ("proposed", "standing"):
            raise ValueError("a researcher's decision is confirmed or overruled")
        if self.status == "standing" and self.by == "agent" and not self.reason.strip():
            raise ValueError("an agent's decision stands only on a stated reason")
        return self


#: How strong a status is, for the record in force.
STATUS_RANK = {"overruled": 0, "proposed": 1, "standing": 2, "confirmed": 3}


def of_kind(records: Iterable[Decision], kind: str, subject: str | None = None) -> list[Decision]:
    """The records of ``kind`` (on ``subject`` when given), in order of writing."""
    return [r for r in records if r.kind == kind and (subject is None or r.subject == subject)]


def in_force(records: Sequence[Decision], kind: str, subject: str) -> Decision | None:
    """The record of ``kind`` on ``subject`` a reader acts on: of the records not overruled, the
    one with the strongest status, then the most authority, then the latest. None when there is
    none. Every reader uses this rule; the engine's ``decisions`` module is the one writer."""
    found = [
        (r, i)
        for i, r in enumerate(records)
        if r.kind == kind and r.subject == subject and r.status != "overruled"
    ]
    if not found:
        return None
    return max(found, key=lambda p: (STATUS_RANK[p[0].status], AUTHORITY[p[0].by], p[1]))[0]
