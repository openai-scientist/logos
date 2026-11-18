"""One record of a scientific decision, written once by the stage that makes it and read by every
later stage from the hand-off objects.

A ``Decision`` says what was decided (``kind``, ``subject``, ``value``), who decided it and why
(``by``, ``reason``, ``evidence_refs``) and how far it stands (``status``). A later decider with
more authority does not erase an earlier record: the earlier one stays, ``overruled``, and names
the record that replaced it. Authority runs researcher over agent over code.

- ``proposed``: offered, and nobody stands behind it yet (a code default resting only on a rule,
  a one-shot model reading).
- ``standing``: an agent stated it with a reason, or code derived it from a confirmed fact, and
  the researcher has not objected.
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
    "DIRECTION",
    "Decision",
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
    "TIER_OF_ROLE",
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

#: The values of a ``covariate_role``.
COVARIATE_ROLES = ("common_cause", "mediator", "collider", "not_a_cause")
#: The tier of the timeline a role of a third column implies: a common cause is fixed before the
#: exposure, a mediator after the exposure acts and before the outcome, a collider after both.
TIER_OF_ROLE: dict[str, str] = {
    "common_cause": "before",
    "mediator": "concurrent",
    "collider": "after",
}


def role_subject(exposure: str, outcome: str, column: str) -> str:
    """The subject of a ``covariate_role``: what ``column`` is to the pair exposure, outcome."""
    return f"{exposure}->{outcome}:{column}"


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
