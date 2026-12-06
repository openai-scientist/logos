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

import hashlib
from collections.abc import Iterable, Sequence
from typing import Any, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from logos_contract.base import ContractModel

__all__ = [
    "ADJUSTMENT_SET",
    "ANY_VALUE",
    "RESEARCHER_DECISIONS",
    "RESEARCHER_OBJECTS",
    "ANSWER_SELECTED",
    "ASSIGNMENT",
    "ASSIGNMENTS",
    "ASSIGNMENT_BY_MEASURED",
    "AUTHORITY",
    "EXPLORATION_SEEN",
    "REVIEW_FINDING",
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
    "CLAIM_PART",
    "COVARIATE_ROLE",
    "COVARIATE_ROLES",
    "DERIVED_ROLES",
    "DIRECTION",
    "ROLE_PARTS",
    "Challenge",
    "Decision",
    "IMPLICATIONS",
    "LedgerEntry",
    "IMPLICATION_ASSUMES",
    "IMPLICATION_OF_ROLE",
    "ImplicationTest",
    "RELATED_GIVEN_PAIR",
    "Refutation",
    "TimeReading",
    "implication_of",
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
    "PRIOR_LOOK",
    "PRIOR_LOOK_SUBJECT",
    "QUESTION_COLUMN",
    "QUESTION_KIND",
    "QUESTION_KINDS",
    "RELATIVE_TIME",
    "RIVAL",
    "FORK",
    "RIVAL_JUDGEMENT",
    "SEALED_KINDS",
    "EarlierJudgement",
    "SENSITIVE",
    "STATUS_RANK",
    "STUDENT_FORECAST",
    "TIME_TIERS",
    "UNMEASURED_CAUSE",
    "ground_words",
    "grounded_time",
    "held_rivals",
    "in_force",
    "of_kind",
    "rival_subject",
    "role_subject",
    "settled_order",
    "unmeasured_causes",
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
#: When a column was recorded against one other column the researcher named: before, concurrent,
#: after or unknown; the subject is ``<column>@<reference>``.
RELATIVE_TIME = "relative_time"
#: Which column covers one requirement of the question; the subject is ``<kind>:<requirement>``.
QUESTION_COLUMN = "question_column"
#: One part of the claim the researcher stated (``question``, ``exposure`` or ``outcome``, the
#: subject); the value is their words or the column. A part taken from the data step cites that
#: step's record in ``evidence_refs``; a part they typed cites nothing.
CLAIM_PART = "claim_part"
#: The kind of sensitive attribute a column holds, or None when it holds none.
SENSITIVE = "sensitive"
#: The verdict of the table for the question; the subject is ``table``.
FITNESS = "fitness"
#: One part of where the data came from (created_by, collected_when, ...); the subject is the part.
ORIGIN_PART = "origin_part"
#: Why a hypothesis is proposed: ``new``, ``replicate`` or ``sharpen``; the subject is its id.
HYPOTHESIS_AIM = "hypothesis_aim"
#: What the question of a hypothesis asks (``QUESTION_KINDS``); the subject is its id. Its
#: ``evidence_refs`` name the passages that state how the exposure was assigned, when an effect
#: claim rests on that assignment.
QUESTION_KIND = "question_kind"
#: The values of a ``question_kind``: describe a quantity, compare groups, an association, an
#: effect of the exposure.
QUESTION_KINDS = ("describe", "compare", "associate", "effect")
#: How the exposure of a hypothesis was assigned, when a document or the researcher states it
#: (``ASSIGNMENTS``); the subject is its id. Its ``reason`` is the words that say it and its
#: ``evidence_refs`` the passages (``passage:...``) that hold them. It stands only on a passage
#: code found in the documents the snapshot holds, or on the researcher's word.
ASSIGNMENT = "assignment"
#: The values of an ``assignment``: nobody and nothing chose who got the exposure (a lottery, a
#: random draw, a coin flip).
ASSIGNMENTS = ("random",)
#: The other value of an ``assignment``: the researcher states that who got the exposure was
#: decided only by things the table measures. It is not a random assignment (it is not in
#: ``ASSIGNMENTS``); it counts only with the researcher's own confirmation.
ASSIGNMENT_BY_MEASURED = "by_measured"
#: The predicted direction of a hypothesis (``> 0``, ``< 0``, ``!= 0``, ``≈ 0``); subject its id.
DIRECTION = "direction"
#: How the exposure of a hypothesis would change its outcome; the subject is its id.
MECHANISM = "mechanism"
#: What a third column is to the pair of a hypothesis; the subject is ``role_subject(...)``.
COVARIATE_ROLE = "covariate_role"
#: A cause of both the exposure and the outcome that no column measures, named in words (the
#: value); the subject is ``role_subject(exposure, outcome, name)``.
UNMEASURED_CAUSE = "unmeasured_cause"
#: A rival explanation of a hypothesis that a person or code adds beside the ones the hypothesis
#: stage named: the value is ``{"kind", "statement", "columns", "card_ids"}`` (``RivalKind``), the
#: subject ``rival_subject(hypothesis id, statement)``. The plan merges each record in force into
#: the rivals of its hypothesis, with who wrote it.
RIVAL = "rival"
#: A comparison design the agent made for a hypothesis (a fork): the value is ``{"name",
#: "change", "overrides", "rival"?}``, the subject ``<hypothesis id>:<name>``. A removed fork is
#: the same subject with ``{"removed": true}``.
FORK = "fork"
#: What the agent judged of how a rival of a hypothesis is told from it: the value is
#: ``{"statement", "test"}`` where ``test`` is ``{"fork": name}`` for a design that tells it, or
#: ``{"none": reason}`` when the table cannot; the subject is ``rival_subject(hypothesis id,
#: statement)``. A withdrawn judgement is the same subject with ``{"removed": true}``.
RIVAL_JUDGEMENT = "rival_judgement"
#: The gaps of the evidence map the review works on; the subject is ``gaps``.
GAP = "gap"
#: The smallest effect of interest a hypothesis suggests; the subject is its id.
MARGIN = "margin"
#: The probability the student gave, before the lock, that the verdict of a hypothesis will be
#: ``supported``; the subject is its id. Only the researcher writes it.
STUDENT_FORECAST = "student_forecast"
#: That the researcher has already seen data or results of this file before the lock (an earlier
#: run's result, a table, a chart); the subject is ``PRIOR_LOOK_SUBJECT``, the value ``seen`` and
#: the reason their words. Only the researcher writes it.
PRIOR_LOOK = "prior_look"
PRIOR_LOOK_SUBJECT = "data"
# The kinds the design and execution stages write; the subject is a hypothesis id.
#: The columns the main program adjusts for, a sorted list.
ADJUSTMENT_SET = "adjustment_set"
CHOSEN_EXPLORATION_ONLY = "chosen_exploration_only"
#: The ending of the subject of the ``adjustment_set`` record of the columns code added to the set
#: the researcher approved (``H1:+code``): code's, resting on the researcher's record of the set.
CODE_ADDED_SUFFIX = ":+code"


def code_added_subject(hypothesis_id: str) -> str:
    return f"{hypothesis_id}{CODE_ADDED_SUFFIX}"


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
#: Which objects holding exploration estimates of a hypothesis's pair the agent had been served
#: before it formed the hypothesis, written by code (a sorted list; empty when none); the subject
#: is the hypothesis id.
EXPLORATION_SEEN = "exploration_seen"
#: A confirmed finding of a stage's review that names no record, written by code with what was
#: done about it: ``{"severity", "issue", "target", "outcome"}``; the subject is its challenge id.
REVIEW_FINDING = "review_finding"
#: The subject kinds of a ledger entry that rest on a confirmatory result: a claim, a next step, a
#: selected answer and a finding. No reader sees one before a valid Unseal.
SEALED_KINDS = frozenset({CLAIM, NEXT_STEP, ANSWER_SELECTED, "finding"})

#: The decisions the researcher may own, by kind, each with why it is theirs. A record
#: ``by="researcher"`` of any other kind is not written as theirs: the agent or code records it and
#: cites the researcher's answer in ``evidence_refs``. ``goal``: what the research asks. ``plan``:
#: what the Lock approves. ``claim``: the final claim and the acceptance of a stage's result (the
#: table's verdict is code's until they accept it).
#: ``premise``: a premise of a claim that only their word grounds. ``data``: what the table holds
#: and means, which only they may change. ``statement``: a fact about themselves or their own
#: words, which no one else can give. What the code or the agent derives (the rows a seen result
#: touched, a finding of a review) is never on the list.
RESEARCHER_DECISIONS: dict[str, str] = {
    "claim_part": "goal",
    "question_kind": "goal",
    "hypothesis_aim": "goal",
    "direction": "goal",
    "mechanism": "goal",
    "margin": "goal",
    "gap": "goal",
    "rival": "goal",
    "adjustment_set": "plan",
    "rows_kept": "plan",
    "exposure_form": "plan",
    "family": "plan",
    CHOSEN_EXPLORATION_ONLY: "plan",
    "claim": "claim",
    "answer_selected": "claim",
    "next_step": "claim",
    "fitness": "claim",
    "column_time": "premise",
    "relative_time": "premise",
    "covariate_role": "premise",
    "unmeasured_cause": "premise",
    "assignment": "premise",
    "column_meaning": "data",
    "column_unit": "data",
    "column_type": "data",
    "column_measure": "data",
    "column_role": "data",
    "question_column": "data",
    "sensitive": "data",
    "origin_part": "statement",
    "prior_look": "statement",
    "student_forecast": "statement",
}
#: The workspace objects only the researcher may write (``Actor.user``), by name, with why; any
#: other object is written by the agent or code with the researcher's answer in its evidence.
RESEARCHER_OBJECTS: dict[str, str] = {
    "lock": "plan",
    "floor_choices": "plan",
    "finding_choice": "plan",
    "claim_acceptances": "claim",
    "claim_rejections": "claim",
    "student_claim": "goal",
    "selected_set": "goal",
    "selected_gaps": "goal",
    "hypotheses": "goal",
    "dictionary": "data",
    "cross_rules": "data",
    "source_attributes": "data",
    "question_map": "data",
    "population_answer": "data",
    "survey_design": "data",
    "anomalies": "data",
    "confirmations": "data",
    "fitness": "data",
    "provenance": "statement",
    "prior_knowledge": "statement",
    "student_forecasts": "statement",
    "researcher_notes": "statement",
    "timing": "premise",
}
#: The value (or subject) of an option's ``sets`` entry that stands for whatever the shown
#: deliverable holds there: a plan a lock approves, the roles a researcher confirms as they stand.
ANY_VALUE = "*"

#: The values of a ``covariate_role``. ``cannot_tell``: the parts stated leave the role open.
#: ``contested``: two independent readings of the parts give two roles (``Decision.readings``), or
#: the exploration rows do not fit what the parts imply (``Decision.refutations``).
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


def rival_subject(hid: str, statement: str) -> str:
    """The subject of a ``rival``: the hypothesis and the words of the rival, so the same words
    for the same hypothesis are one record."""
    digest = hashlib.sha256(" ".join(statement.split()).casefold().encode()).hexdigest()[:10]
    return f"{hid}:{digest}"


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
    """A confirmed review finding, or an earlier judgment (an independent reading that disagrees,
    a test on the exploration rows the record does not fit), about one record, attached to it. It
    is ``open`` until the deciding agent answers: it changed the record (``changed``), or kept it
    with a reason that states the fact of the challenge it rejects (``kept``)."""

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


#: What a role stated in parts implies on the table, for a third column W and an anchor A (a
#: column the records place before the exposure that is related to the outcome given the
#: exposure): ``related_given_pair``, W changes the outcome and neither the exposure nor the
#: outcome changes it, so W and A, two causes of the outcome, are related given the exposure and
#: the outcome, their common effect. The converse (a column that changes neither end is
#: unrelated to A given the two) is no implication code tests: it fails whenever an early cause
#: of the column is related to an anchor, as early columns usually are.
RELATED_GIVEN_PAIR = "related_given_pair"
IMPLICATIONS = (RELATED_GIVEN_PAIR,)
#: What each implication assumes beyond the parts, said with every test of it.
IMPLICATION_ASSUMES = {
    RELATED_GIVEN_PAIR: (
        "the anchor is fixed before the exposure as its record says and changes the outcome; "
        "the column and the anchor do not change each other and are unrelated given the "
        "exposure, which sets the size of the relation the role implies; their two effects on "
        "the outcome "
        "do not cancel, and a fit of up to third powers of the exposure and the outcome "
        "captures how they act; a weak effect on the outcome may not show on the exploration "
        "rows"
    ),
}
#: The implication of a role given as a bare word (a researcher's confounder, an older record).
IMPLICATION_OF_ROLE = {"common_cause": RELATED_GIVEN_PAIR}


def implication_of(parts: RoleParts) -> str | None:
    """The implication on the table (``IMPLICATIONS``) of the parts of a third column, with the
    time part applied as in ``role_of``; None when the parts imply none (it does not change the
    outcome, the exposure or the outcome changes it, a part left ``cannot_tell`` decides it, or
    the parts contradict the time)."""
    answers = {key: getattr(parts, key).answer for key in ROLE_PARTS[:4]}
    by_time = {
        "before": ["exposure_changes_it", "outcome_changes_it"],
        "after": ["it_changes_exposure"],
    }.get(parts.fixed.answer, [])
    for key in by_time:
        if answers[key] == "yes":
            return None
        answers[key] = "no"
    if answers["it_changes_outcome"] == "yes" and (
        answers["exposure_changes_it"] == answers["outcome_changes_it"] == "no"
    ):
        return RELATED_GIVEN_PAIR
    return None


class ImplicationTest(ContractModel):
    """One computed test of an implication with one anchor, on the exploration rows: the F test
    of the column added to a least-squares fit on the given columns (``partial_association``)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    anchor: str
    rows: int
    partial_r2: float
    statistic: float
    df: int
    df_resid: int
    p_value: float
    #: The partial R squared the role implies for this test, and the test's power against it.
    implied_r2: float | None = None
    power: float | None = None


class Refutation(ContractModel):
    """What the exploration rows say of one implication of a record (``IMPLICATIONS``): ``fits``
    is False when the rows do not fit it, True when they do (which confirms nothing), None when
    it could not be tested (no anchor, or the read failed) or the test was not informative (too
    little power to see the relation the role implies); ``words`` says which, with the numbers
    and ``assumes``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    id: str = Field(min_length=1)
    #: One of ``IMPLICATIONS``, derived by code; or ``chosen_related`` / ``chosen_unrelated``,
    #: a test an agent chose, which shows beside the record and contests nothing.
    implication: str = Field(min_length=1)
    column: str
    given: list[str] = Field(default_factory=list)
    fits: bool | None = None
    tests: list[ImplicationTest] = Field(default_factory=list)
    #: The level a p value is read at, after Holm's adjustment over the anchors.
    level: float
    #: The power a test needs against the relation the role implies before seeing no relation
    #: counts against the role.
    power: float | None = None
    assumes: str = ""
    words: str = ""
    #: The stage that computed it.
    stage: str = Field(min_length=1)


class TimeReading(ContractModel):
    """An independent reading of the passage an agent's ``column_time`` cites: the tier the
    passage alone gives the column, read by a second model that saw the passage, the column's
    name and the exposure's passage, never the agent's tier or reason. The agent's tier stands on
    the passage only when the two agree (``agrees``); both stay on the record either way.

    A reading may answer two questions apart, each with the sentence it rests on: when the
    column is fixed relative to the exposure (``exposure_answer``, ``sentence``) and whether it
    is recorded before, at the occasion of, after or from the outcome (``outcome_answer``,
    ``outcome_sentence``). ``tier`` is then the tier both answers allow, and ``agrees`` says the
    agent's tier is one of those. An answer not asked (the exposure's own, the outcome's own) is
    None."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    ref: str = Field(min_length=1)
    tier: Literal["before", "concurrent", "after", "unknown"]
    sentence: str = ""
    agrees: bool
    exposure_answer: Literal["fixed", "before", "after", "unknown"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    outcome_answer: Literal["before", "at", "after", "from", "unknown"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    outcome_sentence: str = Field(default="", exclude_if=lambda value: not value)
    #: The passage says the value was written down at the outcome's occasion or later although it
    #: refers to an earlier time (``recorded_sentence``): a limit of the column, not of its tier.
    recorded_later: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    recorded_sentence: str = Field(default="", exclude_if=lambda value: not value)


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
    #: What the exploration rows say of what the record implies, when they do not fit it: on a
    #: ``contested`` role the reason it is contested; on a researcher's record, beside it, for
    #: the researcher to weigh. It changes no status by itself.
    refutations: list[Refutation] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: For an agent's ``column_time`` citing a passage: the independent reading of that passage.
    time_reading: TimeReading | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The ids of the records it rests on. It stands only while each of them stands or is
    #: confirmed: a record resting on a proposed or overruled one is proposed itself.
    rests_on: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: Who first offered the value when another decided it (an agent's proposal the researcher
    #: confirmed, a code default an agent took); None when ``by`` is also the proposer.
    proposed_by: DecisionBy | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The explicit researcher answer that stands behind the record: an answer id, or
    #: ``quote:<ref>`` for their words verbatim. A new researcher record is written with one
    #: (the write path refuses it otherwise); a record stored before the field existed has none
    #: and still loads.
    answer_ref: str | None = Field(default=None, exclude_if=lambda value: value is None)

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


LedgerKind = Literal[
    "fact", "decision", "open_question", "limit", "words", "hypothesis", "finding", "question"
]
LedgerSource = Literal["data", "document", "student", "agent"]
LedgerState = Literal["confirmed", "suggested", "none"]


class LedgerEntry(ContractModel):
    """One line of the research ledger a stage hands to the next, so a later stage does not ask
    again what an earlier one learned. It is a view over the stage's records, never a second
    source: a fact or a decision is a ``Decision`` read in other words, a ``words`` entry is what
    the researcher typed, an ``open_question`` a request not yet done, a ``limit`` a limit of the
    data, a ``hypothesis`` a node of the question's tree (``parent``), a ``finding`` an answer that
    points to its computations. Entries are only added; one that replaces another names it in
    ``supersedes``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)
    id: str = Field(min_length=1)
    kind: LedgerKind
    #: What it is about: ``<decision kind>:<decision subject>`` for a fact or a decision.
    subject: str = Field(min_length=1)
    value: Any = None
    source: LedgerSource
    #: ``confirmed``: the researcher said it or a document states it; ``suggested``: nobody stands
    #: behind it yet; ``none``: no claim of truth (a question, a limit, a replaced entry).
    state: LedgerState
    by: DecisionBy
    at: str = ""  # ISO 8601
    supersedes: str | None = None
    #: The researcher's words, verbatim, when the entry is theirs.
    quote: str | None = None
    stage: str = ""
    #: For a ``hypothesis``: the id of the entry it descends from; None for a root of the tree.
    parent: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: For a ``finding``: the ids of the computations it rests on, never a number a model wrote.
    computation_ids: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: For a ``finding``: the envelope entries that hold those computations' results.
    envelope_refs: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: For an ``open_question`` that is a request of the researcher: where it stands (``open``,
    #: ``done``, ``recorded`` or ``declined``), the reason the agent gave for declining or
    #: recording it, and the action that did it or the id of the record that holds it.
    request_state: str | None = Field(default=None, exclude_if=lambda value: value is None)
    request_reason: str | None = Field(default=None, exclude_if=lambda value: value is None)
    request_entry: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: For a ``fork`` or a ``rival_judgement``: why the agent made it, in its words.
    reason: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: For an entry of an earlier try of the same stage in this run: which iteration made it, and
    #: the send-back note or finding that ended that try, when there was one.
    iteration: int | None = Field(default=None, exclude_if=lambda value: value is None)
    sent_back: str | None = Field(default=None, exclude_if=lambda value: value is None)


class EarlierJudgement(ContractModel):
    """What a redo did with one judgement of an earlier try of its stage (a ``LedgerEntry`` of the
    redo's own ledger by ``entry_id``): ``kept`` as it was, ``revised`` to another value, or
    ``not_kept``, with the agent's reason when it gave one. Read from the records the redo wrote."""

    entry_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    iteration: int
    status: Literal["kept", "revised", "not_kept"]
    reason: str | None = Field(default=None, exclude_if=lambda value: value is None)


#: How strong a status is, for the record in force.
STATUS_RANK = {"overruled": 0, "proposed": 1, "standing": 2, "confirmed": 3}


def of_kind(records: Iterable[Decision], kind: str, subject: str | None = None) -> list[Decision]:
    """The records of ``kind`` (on ``subject`` when given), in order of writing."""
    return [r for r in records if r.kind == kind and (subject is None or r.subject == subject)]


def in_force(records: Sequence[Decision], kind: str, subject: str) -> Decision | None:
    """The record of ``kind`` on ``subject`` a reader acts on: of the records not overruled, the
    one with the strongest status, then the most authority, then the latest. None when there is
    none. A ``column_time`` that names no tier (unknown, cannot tell) is never a position, so only
    the records with a tier take part: the order an agent argued stays in force beside it. Every
    reader uses this rule; the engine's ``decisions`` module is the one writer."""
    found = [
        (r, i)
        for i, r in enumerate(records)
        if r.kind == kind
        and r.subject == subject
        and r.status != "overruled"
        and (kind != COLUMN_TIME or r.value in TIME_TIERS)
    ]
    if not found:
        return None
    return max(found, key=lambda p: (STATUS_RANK[p[0].status], AUTHORITY[p[0].by], p[1]))[0]


#: The tiers of a ``column_time``, earliest first: fixed before the exposure, during it, after it.
TIME_TIERS = ("before", "concurrent", "after")


def grounded_time(records: Sequence[Decision], column: str) -> Decision | None:
    """The ``column_time`` in force of ``column`` when a reader can see its ground: the
    researcher said it, or it stands on a passage whose independent reading agrees."""
    found = in_force(records, COLUMN_TIME, column)
    if found is None or found.value not in TIME_TIERS:
        return None
    if found.status == "confirmed":
        return found
    reading = found.time_reading
    if found.status == "standing" and reading is not None and reading.agrees:
        return found
    return None


def settled_order(records: Sequence[Decision], exposure: str, outcome: str) -> Decision | None:
    """The record that settles that ``exposure`` came before ``outcome``, or None. The outcome's
    order in force is ``after`` on a ground a reader can see (``grounded_time``), and the
    exposure's, when it has one on such a ground, is earlier. Every stage reads the order of a
    pair with this rule, so an order settled once is not asked or listed as open again."""
    late = grounded_time(records, outcome)
    if late is None or late.value != "after":
        return None
    early = grounded_time(records, exposure)
    if early is not None and TIME_TIERS.index(early.value) >= TIME_TIERS.index("after"):
        return None
    return late


def ground_words(record: Decision) -> str:
    """The ground of a record in one line: the researcher's words, or the passage and the
    independent reading that agrees with it."""
    if record.by == "researcher":
        said = f': "{record.reason}"' if record.reason else ""
        return f"you said so{said}"
    reading = record.time_reading
    if reading is not None and reading.sentence:
        return f'a document of this run says "{reading.sentence}"; an independent reading agrees'
    who = "the assistant" if record.by == "agent" else "an automatic check"
    said = f", based on: {record.reason}" if record.reason else ""
    return f"{who} said so{said}"


def unmeasured_causes(records: Sequence[Decision], exposure: str, outcome: str) -> list[Decision]:
    """The causes of both ``exposure`` and ``outcome`` that no column measures, as the records in
    force name them, in order of writing."""
    prefix = role_subject(exposure, outcome, "")
    subjects = dict.fromkeys(
        r.subject for r in records if r.kind == UNMEASURED_CAUSE and r.subject.startswith(prefix)
    )
    return [r for s in subjects if (r := in_force(records, UNMEASURED_CAUSE, s)) is not None]


def held_rivals(records: Sequence[Decision], hid: str) -> list[Decision]:
    """The ``rival`` records in force for hypothesis ``hid``, in order of writing."""
    prefix = f"{hid}:"
    subjects = dict.fromkeys(
        r.subject for r in records if r.kind == RIVAL and r.subject.startswith(prefix)
    )
    return [r for s in subjects if (r := in_force(records, RIVAL, s)) is not None]
