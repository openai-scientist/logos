"""The objects of the question core, kept in the same study record as the data core's.

Each is a ``Stored`` of the data core: an identifier from its content, a version and the objects it
is based on. A new version of a question is a new entry based on the one before; nothing is
rewritten. The kinds are registered in the data core's ``KINDS`` at import, so one record reads
the objects of both cores.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
    #: Where the question comes from (``sources``): the purpose, findings of the data stage,
    #: columns, kept studies or gaps it rests on, each found on the record by code.
    sources: list[str] = []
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
    #: Where each threat or rival comes from: its words -> the sources it rests on
    #: (``sources``: a column, a finding of the data stage, a kept study...).
    threat_sources: dict[str, list[str]] = {}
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


class DecisionOption(BaseModel):
    """An offered answer, its consequence, and whether the agent recommends it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    consequence: str
    recommended: bool


class Decision(Stored):
    """A final response at a stop. ``known=False`` also records handing the choice over.

    ``reason`` keeps its legacy meaning: some writers put the agent's question there, others
    the person's reason. New writers use ``asked`` and ``own_reason`` to distinguish them;
    defaults leave that distinction unknown on old records.
    """

    stop: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    choice: str
    reason: str = ""
    known: bool = True
    #: The sources the question asked rested on (``sources``): the gaps, studies or findings its
    #: options came from, each found on the record when it was asked.
    sources: list[str] = []
    by: str = Field(min_length=1)
    phase: str | None = None
    asked: str = ""
    options: list[DecisionOption] = Field(default_factory=list)
    recommended: str | None = None
    explanation: str = ""
    safe_default: str = ""
    response: Literal["choose", "answer", "delegate"] | None = None
    own_reason: str = ""
    followed_recommendation: bool | None = None
    call_key: str | None = Field(default=None, min_length=1)
    kind: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    #: Only user-supplied reasons for other candidates at this selection.
    rejection_reasons: dict[str, str] = Field(default_factory=dict)
    #: Server-bound versions for review decisions; absent on old records.
    reviewed_question: str | None = None
    reviewed_purpose: str | None = None
    reviewed_sketch: str | None = None


class QuestionInteraction(Stored):
    """An offered prompt or a non-final response; it never satisfies a Decision-based gate.

    ``asked`` is an event, not proof the session is still waiting. ``by`` identifies the agent
    for a prompt and the person for a clarification or deferral. ``call_key`` identifies the
    original runtime call across reloads, independently of its wording.
    """

    state: Literal["asked", "clarify", "defer"]
    response: Literal["clarify", "defer"] | None = None
    stop: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    by: str = Field(min_length=1)
    call_key: str = Field(min_length=1)
    phase: str | None = None
    asked: str = ""
    options: list[DecisionOption] = Field(default_factory=list)
    recommended: str | None = None
    explanation: str = ""
    safe_default: str = ""
    kind: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)
    text: str = ""
    own_reason: str = ""
    #: Review versions at the moment the researcher saw this prompt.
    reviewed_question: str | None = None
    reviewed_purpose: str | None = None
    reviewed_sketch: str | None = None

    @model_validator(mode="after")
    def response_matches_state(self) -> QuestionInteraction:
        expected = None if self.state == "asked" else self.state
        if self.response != expected:
            raise ValueError("an interaction's response must match its state")
        return self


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
    #: The file of the project's library the study was read from, None when a search found it.
    file: str | None = None
    #: The search result actually screened, and its verified library seed cards.
    paper_id: str | None = None
    related_to_library: list[str] = Field(default_factory=list)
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
    #: Each criterion/query -> the kept library cards that support it.
    library_sources: dict[str, list[str]] = Field(default_factory=dict)
    library_fallback: str = ""
    library_snapshot: list[str] = Field(default_factory=list)
    library_cards_snapshot: list[str] = Field(default_factory=list)


class SearchRun(Stored):
    """One search: its ``queries``, the records the sources returned (``found``) and the unique
    papers left after removing duplicates (``papers``), with the sources that failed."""

    queries: list[str] = Field(min_length=1)
    found: int = Field(ge=0)
    papers: list[str] = []
    errors: list[str] = []
    by: str = Field(min_length=1)
    origin: Literal["search", "related"] = "search"
    seed_cards: list[str] = Field(default_factory=list)
    #: Only seeds whose individual chase query actually returned each paper.
    paper_seeds: dict[str, list[str]] = Field(default_factory=dict)


class LibraryExclusion(Stored):
    """A project PDF with no extractable text, explicitly set aside with a reason."""

    file: str = Field(min_length=1)
    reason: str = Field(min_length=1)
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
    #: What the phase produced when it was left (``outputs.output``), so a later rework of it
    #: can be read against what the next phases were built on.
    output: dict[str, Any] = {}
    by: str
    number: int


#: The checklist the critic scores against, so it judges each point instead of agreeing:
#: ``support`` (do the cited studies say what the claim says), ``chain`` (does the mechanism follow
#: from the theory and the prediction from the mechanism), ``refutable``, ``confounder`` (a
#: confounder or rival not named), ``claim`` (above what the design allows), ``measure`` (a column
#: that does not measure the concept), ``feasible`` (the data cannot answer it), ``other``.
CriticCheck = Literal[
    "support", "chain", "refutable", "confounder", "claim", "measure", "feasible", "purpose",
    "other"
]


class Objection(BaseModel):
    """One objection of the critique: what it is about (a question or a hypothesis id), which
    point of the checklist it fails, and why."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str = Field(min_length=1)
    check: CriticCheck = "other"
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
    #: The exact record input the critic read. Old critiques have no fingerprint and cannot
    #: certify a new handoff without another independent review.
    input_sha256: str | None = None


class Purpose(Stored):
    """What the answer is for: what it serves (``use``), who uses it, and what answer A and
    answer B would each lead to. A and B are empty until the researcher can say them: the handoff
    form asks only for the use, and the stage teaches A and B once a question exists. Two answers
    leading to the same action make the question carry no information; ``same_action`` says so,
    and the stage tells the researcher."""

    use: str = Field(min_length=1)
    users: str = ""
    if_a: str = ""
    if_b: str = ""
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


class Handed(Stored):
    """The stage handed the chosen ``question`` to the design stage: the document's sha256."""

    question: str = Field(min_length=1)
    document_sha256: str = Field(min_length=64, max_length=64)
    by: str = Field(min_length=1)


for _cls in (
    Question,
    Hypothesis,
    Decision,
    QuestionInteraction,
    SourceCard,
    LibraryExclusion,
    Protocol,
    SearchRun,
    Appraisal,
    Gap,
    QuestionPhaseEntered,
    QuestionPhaseSummary,
    Critique,
    Stopped,
    Purpose,
    CausalSketch,
    Handed,
):
    KINDS.setdefault(_cls.__name__, _cls)
