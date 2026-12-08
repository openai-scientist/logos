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
    proposed_by: str


class Gap(Stored):
    """What the literature has not answered, from the cards it cites (``based_on``)."""

    kind: GapKind
    text: str = Field(min_length=1)
    proposed_by: str


class QuestionPhaseEntered(Stored):
    """The stage entered a phase (keys of ``phases.PHASES``). A kind of its own, so the phase of
    the data stage, read from its own ``PhaseEntered``, never moves with this one."""

    phase: str
    from_phase: str | None
    reason: str | None = None
    by: str
    number: int


class QuestionPhaseSummary(Stored):
    """What the phase left (``phase``) did and leaves open at a change of phase: the words of
    who moved (``text``), the exit conditions not met (``open``), those of them carried to the
    handoff as limitations (``carried``: going forward only) and the counts of the phase left."""

    phase: str
    text: str = Field(min_length=1)
    open: list[str]
    carried: list[str]
    counts: dict[str, Any]
    by: str
    number: int


class Objection(BaseModel):
    """One objection of the critique: what it is about (a question or a hypothesis id) and why."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str = Field(min_length=1)
    text: str = Field(min_length=1)


class Critique(Stored):
    """The independent critique of the questions and hypotheses in ``on`` (their ids when it
    ran): ``done`` by a model other than the assistant's, or ``not_independent`` (no critic model,
    or the assistant's own) with its ``reason``. It changes nothing: the researcher decides on each
    objection. Once a question or a hypothesis changes, ``on`` no longer matches and it is stale."""

    state: Literal["done", "not_independent"]
    model: str | None = None
    reason: str = ""
    on: list[str]
    objections: list[Objection] = []
    text: str = ""


class Stopped(Stored):
    """The researcher ended the stage without a question to hand on: the data cannot answer what
    they care about (``why``), and what would let it (``needs``). A valid result, not a failure;
    a main question chosen later replaces it."""

    why: str = Field(min_length=1)
    needs: list[str] = []
    by: str = Field(min_length=1)


class Handed(Stored):
    """The stage handed the chosen ``question`` to the design stage: the document's sha256."""

    question: str = Field(min_length=1)
    document_sha256: str = Field(min_length=64, max_length=64)
    by: str = Field(min_length=1)


for _cls in (
    Question,
    Hypothesis,
    Decision,
    SourceCard,
    Gap,
    QuestionPhaseEntered,
    QuestionPhaseSummary,
    Critique,
    Stopped,
    Handed,
):
    KINDS.setdefault(_cls.__name__, _cls)
