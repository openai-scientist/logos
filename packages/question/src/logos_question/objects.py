"""The objects of the question core, kept in the same study record as the data core's.

Each is a ``Stored`` of the data core: an identifier from its content, a version and the objects it
is based on. A new version of a question is a new entry based on the one before; nothing is
rewritten. The kinds are registered in the data core's ``KINDS`` at import, so one record reads
the objects of both cores.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from logos_data.objects import KINDS, Stored
from logos_data.review import Severity
from logos_question.families import Claim, Family

#: Who wrote the question's words: the researcher, the researcher editing a proposal, the
#: researcher keeping a proposal as it was, or an agent whose proposal no person has taken yet.
QuestionSource = Literal["researcher", "researcher_edited", "proposal_kept", "agent"]
#: Whether a hypothesis was stated before its columns were looked at, or after.
Look = Literal["before", "after"]
#: The sign of the effect a hypothesis predicts: up, down, some change, or none that matters.
Prediction = Literal["> 0", "< 0", "!= 0", "≈ 0"]


class Chain(BaseModel):
    """The reasoning a hypothesis is the last link of: a general ``theory`` with its checked
    sources (``theory_grounds``: kept cards), the ``mechanism`` by which it works here, and the
    ``secondary`` predictions the theory also makes and nobody looked at yet."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    theory: str = Field(min_length=1)
    theory_grounds: list[str] = []
    mechanism: str = Field(min_length=1)
    secondary: list[str] = []


class Sesoi(BaseModel):
    """The smallest effect of interest: ``value`` in ``metric``, and where it comes from
    (``source``: the decision it serves, or a published effect)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(gt=0)
    metric: str = Field(min_length=1)
    source: str = Field(min_length=1)


class Question(Stored):
    """A question of the study: what it asks, why it matters, what answers it and how far its
    answer may go. ``targets`` names the columns by role (``families.REQUIRED_ROLES``); a question
    without data names none. ``ceiling`` is the one code computed, never one an agent sets."""

    text: str = Field(min_length=1)
    source: QuestionSource
    why_it_matters: str = ""
    kind: str = Field(min_length=1)
    family: Family
    unit: str = ""
    population: str = ""
    targets: dict[str, list[str]] = {}
    done_when: str = ""
    ceiling: Claim
    ceiling_reasons: list[str] = []
    threats: list[str] = []
    rivals: list[str] = []
    measurement_validity: dict[str, str] = {}
    main: bool = False
    proposed_by: str
    chosen_by: str | None = None


class Hypothesis(Stored):
    """An answer the question expects, with how it could be refuted. ``look`` is computed from the
    look ledger, never declared: ``after`` names the looks of its columns in ``looked``. With a
    ``prediction`` on a pair of columns, code writes ``refuted_if``, its ``zone`` and ``unit``
    (``falsification``). A ``rival`` says how its prediction differs (``rival_prediction``)."""

    question: str = Field(min_length=1)
    form: str = Field(min_length=1)
    reasoning: list[str] = []
    statement: str = Field(min_length=1)
    refuted_if: str = Field(min_length=1)
    chain: Chain | None = None
    prediction: Prediction | None = None
    sesoi: Sesoi | None = None
    zone: list[float | None] = []
    unit: str = ""
    rival: bool = False
    rival_prediction: str = ""
    columns: dict[str, list[str]] = {}
    look: Look
    looked: list[str] = []
    grounds: list[str] = []
    dag_reviewed_by: str | None = None
    limits: list[str] = []
    proposed_by: str


class Decision(Stored):
    """What a person decided at a stop of the stage: which stop, what, in their words. A stop
    answered "I do not know" is a decision too; ``known`` is then False."""

    stop: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    choice: str
    reason: str = ""
    known: bool = True
    by: str = Field(min_length=1)


#: Whether a study goes with the expected answer, against it, both, or says nothing of it.
Stance = Literal["supports", "against", "mixed", "neutral", ""]
#: The five kinds of gap of the design: context, conflict, method, measurement, new.
GapKind = Literal["context", "conflict", "method", "measurement", "new"]


class SourceCard(Stored):
    """A study the review kept or set aside, with the passage it rests on. ``quote_checked``: code
    found the quote in the source's text; an unchecked card is never cited."""

    title: str = Field(min_length=1)
    doi: str | None = None
    quote: str = ""
    quote_checked: bool = False
    included: bool
    reason: str = Field(min_length=1)
    #: The protocol's criterion the screening applied: one of its include or exclude lines.
    criterion: str = ""
    #: What kind of work it is, as its source says (``journal-article``, ``preprint``,
    #: ``review``, ``proceedings-article``) or a person says; empty when nobody said.
    doc_type: str = ""
    #: Whether the study goes with or against the answer the question expects, read from its
    #: quote; empty when not said. A review that keeps only ``supports`` shows it.
    stance: Stance = ""
    proposed_by: str


class Protocol(Stored):
    """The review's criteria, written before the first study is screened: what a study must be
    to be kept (``include``), what sets it aside (``exclude``) and the ``queries`` searched. A
    later version is a change of protocol, kept on the record with its ``reason``."""

    include: list[str] = Field(min_length=1)
    exclude: list[str] = []
    queries: list[str] = []
    by: str = Field(min_length=1)
    reason: str = ""


class SearchRun(Stored):
    """One search: its ``queries``, the records the sources returned (``found``) and the unique
    papers left after removing duplicates (``papers``), with the sources that failed."""

    queries: list[str] = Field(min_length=1)
    found: int = Field(ge=0)
    papers: list[str] = []
    errors: list[str] = []
    #: The sources searched (their names), so the scope of the search is public; ``errors``
    #: names those that could not be reached.
    sources: list[str] = []
    by: str = Field(min_length=1)


#: The risk of bias of a study, in the words of RoB 2 and ROBINS-I.
RiskOfBias = Literal["low", "some concerns", "high", "unclear"]
#: Whether a study's population and setting fit this study's data.
Applies = Literal["yes", "partly", "no", "unclear"]


class Appraisal(Stored):
    """How far a kept study can be trusted and carried over (``based_on``: its card): its
    ``design``, its ``risk_of_bias``, whether it ``applies`` to this data, and why. An agent's
    appraisal is a proposal until a person confirms it (``confirmed_by``, a later version)."""

    card: str = Field(min_length=1)
    design: str = Field(min_length=1)
    risk_of_bias: RiskOfBias
    applies: Applies
    why: str = Field(min_length=1)
    proposed_by: str
    confirmed_by: str | None = None


class Gap(Stored):
    """What the literature has not answered, from the cards it cites (``based_on``). ``scope``:
    where and up to when it was searched, so the gap claims no more than "not found within this
    scope"; a ``new`` gap, resting on absence, is refused without it."""

    kind: GapKind
    text: str = Field(min_length=1)
    scope: str = ""
    proposed_by: str


class Intake(Stored):
    """What the researcher brings to the study before any phase: the ``problem`` in their words,
    the project documents to read first (``documents``, by sha256), the papers to read first
    (``papers``, DOIs or titles), and the ``scope`` (what the study covers and leaves out). A
    later version replaces it; code checks every document and paper named is read or says why
    not."""

    problem: str = ""
    documents: list[str] = []
    papers: list[str] = []
    scope: str = ""
    by: str = Field(min_length=1)


#: What the researcher did about an objection: changed the work, carried it as a limitation, or
#: disagreed with a reason.
Outcome = Literal["fixed", "limitation", "disagree", "confirmed"]


class Resolution(Stored):
    """The researcher's answer to objection number ``objection`` of ``critique``: what was done
    (``outcome``) and why. The critic changes nothing; this is the record that each objection was
    answered."""

    critique: str = Field(min_length=1)
    objection: int = Field(ge=0)
    outcome: Outcome
    why: str = Field(min_length=1)
    by: str = Field(min_length=1)
    evidence: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)


#: The checklist the critic scores against, so it judges each point instead of agreeing:
#: ``support`` (do the cited studies say what the claim says), ``chain`` (does the mechanism follow
#: from the theory and the prediction from the mechanism), ``refutable``, ``confounder`` (a
#: confounder or rival not named), ``claim`` (above what the design allows), ``measure`` (a column
#: that does not measure the concept), ``feasible`` (the data cannot answer it), ``other``.
CriticCheck = Literal[
    "support", "chain", "refutable", "confounder", "claim", "measure", "feasible", "other"
]


class Objection(BaseModel):
    """One objection of the critique: what it is about (a question or a hypothesis id), which
    point of the checklist it fails, and why."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str = Field(min_length=1)
    check: CriticCheck = "other"
    text: str = Field(min_length=1)
    severity: Severity = Field(default="high", exclude_if=lambda value: value == "high")
    blocking: bool = Field(default=True, exclude_if=lambda value: value is True)
    clear_when: str = Field(default="", exclude_if=lambda value: not value)


class Critique(Stored):
    """The independent critique of the questions and hypotheses in ``on`` (their ids when it
    ran): ``done`` by a model other than the assistant's, or ``not_independent`` (no critic model,
    or the assistant's own) with its ``reason``. It changes nothing: the researcher decides on each
    objection. Once a question or a hypothesis changes, ``on`` no longer matches and it is stale."""

    state: Literal["done", "not_independent", "failed"]
    model: str | None = None
    reason: str = ""
    on: list[str]
    objections: list[Objection] = []
    text: str = ""
    basis_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)


class Purpose(Stored):
    """What the answer is for: what it serves (``use``), who uses it, and what answer A and
    answer B would each lead to. Two answers leading to the same action make the question carry
    no information; ``same_action`` says so, and the stage tells the researcher."""

    use: str = Field(min_length=1)
    users: str = ""
    if_a: str = Field(min_length=1)
    if_b: str = Field(min_length=1)
    same_action: bool = False
    by: str = Field(min_length=1)


class Edge(BaseModel):
    """One arrow of a causal sketch: ``cause`` -> ``effect``, with the citable card it rests on,
    or ``None`` for "no source yet"."""

    model_config = ConfigDict(extra="forbid")

    cause: str = Field(min_length=1)
    effect: str = Field(min_length=1)
    source: str | None = None


class CausalSketch(Stored):
    """The causal graph (DAG) of an effect question: every arrow sourced or marked unsourced."""

    question: str = Field(min_length=1)
    edges: list[Edge] = Field(min_length=1)
    by: str = Field(min_length=1)


class Stopped(Stored):
    """The researcher ended the stage without a question to hand on: the data cannot answer what
    they care about (``why``), and what would let it (``needs``). A valid result, not a failure;
    a main question chosen later replaces it."""

    why: str = Field(min_length=1)
    needs: list[str] = []
    by: str = Field(min_length=1)


class DataHandoffRef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    workspace_id: str
    object_id: str
    version: int


class Handed(Stored):
    """A published snapshot. Older records contain only its hash."""

    question: str = Field(min_length=1)
    document_sha256: str = Field(min_length=64, max_length=64)
    by: str = Field(min_length=1)
    run_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    basis_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)
    document: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    data_handoff: DataHandoffRef | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )


for _cls in (
    Question,
    Hypothesis,
    Decision,
    SourceCard,
    Protocol,
    SearchRun,
    Appraisal,
    Gap,
    Critique,
    Stopped,
    Purpose,
    CausalSketch,
    Handed,
    Intake,
    Resolution,
):
    KINDS.setdefault(_cls.__name__, _cls)
