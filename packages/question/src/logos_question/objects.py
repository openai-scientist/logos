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
#: Whether a hypothesis was stated before its relation was looked at, or after.
Look = Literal["before", "after"]
#: The sign of the effect a hypothesis predicts: up, down, some change, or none that matters.
#: ``< size`` and ``> -size``: short of the size that matters, whatever the side of zero ("the gain
#: is less than what it costs")
Prediction = Literal["> 0", "< 0", "!= 0", "≈ 0", "< size", "> -size"]


class Chain(BaseModel):
    """The reasoning a hypothesis is the last link of: a general ``theory`` with its checked
    sources (``theory_grounds``: kept cards), the ``mechanism`` by which it works here, and the
    ``secondary`` predictions the theory also makes and nobody looked at yet. A theory or a
    mechanism left empty is said in the hypothesis's limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    theory: str = ""
    theory_grounds: list[str] = []
    mechanism: str = ""
    secondary: list[str] = []


class Sesoi(BaseModel):
    """The smallest effect of interest: ``value`` in ``metric``, and where it comes from
    (``source``: the decision it serves, or a published effect). ``as_recorded``: the amount is a
    difference in the very unit the outcome's column holds, in whatever words ``metric`` says it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(gt=0)
    metric: str = Field(min_length=1)
    source: str = Field(min_length=1)
    as_recorded: bool = Field(
        default=False,
        exclude_if=lambda value: not value,
        description="true when the amount is a difference in the very unit the outcome's column "
        "is recorded in; false when it would first be converted, or is a percentage",
    )


class Expected(BaseModel):
    """What the study's own analysis puts the tested quantity at: the ``estimate`` with its interval
    (``low`` to ``high``), in the unit of the size that matters, and the run it comes from. Where
    an amount is compared, ``step``: how much more of it the three numbers are for. One more of it
    is seldom what the decision would change: give them for a change that could come about, or for
    the distance from the first to the third quarter of its values, as the design stage does."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    estimate: float
    low: float
    high: float
    run: str = Field(min_length=1)
    step: float | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)


class ColumnSet(BaseModel):
    """Columns a smaller version of the main model reads, which the main one must do better than:
    a rival that says those columns are enough."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    label: str = Field(min_length=1, max_length=80)
    columns: list[str] = Field(min_length=1)


class TestPlan(BaseModel):
    """How the design stage tests a hypothesis as handed, in the shape its question takes (an
    effect, a comparison of methods, a structure, a description): what is computed to judge it
    (``quantity``: a contrast, a model's score on held-out rows, a cluster's stability, a rate),
    what one independent unit is and how rows group (``unit``), which rows test it and whether
    the split allows it (``rows``), what result supports it, refutes it or leaves it undecided,
    and what each changes for the purpose. ``direction``: which way ``quantity`` is predicted to
    go, for a hypothesis whose question has no pair of columns a ``prediction`` reads (a model
    against a baseline: "> 0" on the difference of their scores). ``expected``: where the study's
    own analysis puts ``quantity``. ``needs_new_data``: no row of this study can test it.
    ``against``: for a model, the smaller sets of columns it must also do better than, smallest
    first, each held by the next and the last by the hypothesis's own predictors."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    quantity: str = Field(min_length=1)
    unit: str = Field(min_length=1)
    rows: str = Field(min_length=1)
    supports: str = Field(min_length=1)
    refutes: str = Field(min_length=1)
    undecided: str = Field(min_length=1)
    decision: str = ""
    direction: Prediction | None = None
    expected: Expected | None = Field(default=None, exclude_if=lambda value: value is None)
    needs_new_data: bool = Field(default=False, exclude_if=lambda value: not value)
    against: list[ColumnSet] = Field(default=[], exclude_if=lambda value: not value)


class Question(Stored):
    """A question of the study: what it asks, why it matters, what answers it and how far its
    answer may go. ``targets`` names the columns by role; a question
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
    #: the source's words on how the exposure was assigned, and whether the assistant reads them as
    #: saying that the units were drawn at random (``rules.randomised``)
    assigned: str = Field(default="", exclude_if=lambda value: not value)
    drawn: bool = Field(default=False, exclude_if=lambda value: not value)
    #: what opened the question: items of the data handoff, this study's own analyses, cards
    refs: list[str] = Field(default=[], exclude_if=lambda value: not value)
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
    look ledger, never declared: ``after`` when the relation itself was looked at. ``looked`` names
    every look at any of its columns. With a ``prediction`` on a pair of columns and no
    ``refuted_if`` of its writer, code writes it, with its ``zone`` and ``unit``
    (``falsification``). A ``rival`` says how its prediction differs (``rival_prediction``)."""

    question: str = Field(min_length=1)
    #: this and ``refuted_if`` are empty when nobody said it, which ``limits`` then says
    form: str
    reasoning: list[str] = []
    statement: str = Field(min_length=1)
    refuted_if: str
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
    test: TestPlan | None = Field(default=None, exclude_if=lambda value: value is None)
    limits: list[str] = []
    proposed_by: str


class HypothesisCandidate(Stored):
    """An exploratory possible answer, separate from a formal, refutable Hypothesis.
    ``question``: empty for an idea that came before its question."""

    question: str = ""
    statement: str = Field(min_length=1, max_length=4000)
    distinguishes: str = Field(default="", max_length=4000)
    mechanism: str = Field(default="", max_length=4000)
    #: read from drafts made while these were asked for too
    expected_observation: str = Field(default="", exclude_if=lambda value: not value)
    check: str = Field(default="", exclude_if=lambda value: not value)
    refs: list[str] = Field(default_factory=list, max_length=100)
    columns: dict[str, list[str]] = Field(default_factory=dict)
    look: Look
    looked: list[str] = Field(default_factory=list)
    assurance: Literal["exploratory"] = "exploratory"
    proposed_by: str = Field(min_length=1)


#: what an answer to a yes-or-no stop means; ``open``: it settles nothing
Meaning = Literal["yes", "no", "open"]


class Decision(Stored):
    """What was decided at a stop of the stage: which stop, what, in the person's words. Where
    nobody confirmed it, it is the assistant's reading: ``known`` is then False, ``by`` is the
    assistant and ``reason`` says why it reads it so."""

    stop: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    choice: str
    reason: str = ""
    known: bool = True
    by: str = Field(min_length=1)
    #: at a yes-or-no stop, what the answer means: the option says it, or the assistant who read
    #: the words in their context; code never works it out from them
    reads_as: Meaning | None = Field(default=None, exclude_if=lambda value: value is None)
    approval_key: str = Field(default="", exclude_if=lambda value: not value)
    #: the smallest difference that matters, when it was settled with the choice of the question
    size: Sesoi | None = Field(default=None, exclude_if=lambda value: value is None)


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
    #: The found paper it was made from (``FoundPaper.id``); empty for a study a person read.
    paper: str = Field(default="", exclude_if=lambda value: not value)
    protocol_id: str = Field(default="", exclude_if=lambda value: not value)
    evidence_depth: str = Field(default="", exclude_if=lambda value: not value)


#: The kinds of literature review a purpose may call for.
ReviewKind = Literal["scoping", "rapid", "systematic", "exploratory", ""]


class Protocol(Stored):
    """The review's criteria: what a study must be to be kept (``include``), what sets it aside
    (``exclude``) and the ``queries`` searched. A later version is a change of protocol, kept on
    the record with its ``reason``; the decisions made before it stand."""

    include: list[str] = []
    exclude: list[str] = []
    queries: list[str] = []
    by: str = Field(min_length=1)
    reason: str = ""
    #: The kind of review the purpose calls for (``scoping``, ``rapid``, ``systematic``) and why:
    #: the method follows what the answer is for, never a form; empty when nobody said.
    review: ReviewKind = Field(default="", exclude_if=lambda value: not value)
    review_why: str = Field(default="", exclude_if=lambda value: not value)
    stopping_rule: str = Field(default="", exclude_if=lambda value: not value)
    staged: bool = Field(default=False, exclude_if=lambda value: not value)


class FoundPaper(BaseModel):
    """A paper a search returned, as its source gave it: what a card is made from and what the
    independent reviewer screens again. Its title and abstract are text from outside."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    doi: str = ""
    arxiv_id: str = Field(default="", exclude_if=lambda value: not value)
    year: int = 0
    abstract: str = ""
    pub_type: str = ""
    retracted: bool = False
    providers: list[str] = []
    authors: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    source_records: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: Where its sources say an open-access copy can be read (a PDF first); empty when none does.
    oa_url: str = Field(default="", exclude_if=lambda value: not value)
    #: The other addresses of an open copy, tried after ``oa_url``.
    oa_more: list[str] = Field(default=[], exclude_if=lambda value: not value)

    @property
    def open_at(self) -> list[str]:
        """Every address of an open copy, in the order to try them."""
        return [self.oa_url, *self.oa_more] if self.oa_url else []


class FullText(Stored):
    """The whole open-access full text of a found paper, as read under the
    network guards (``literature.fulltext``): text from outside, kept so a quote is checked
    against it and the agent and the reviewer read the same words."""

    paper: str = Field(min_length=1)
    url: str = Field(min_length=1)
    text: str = Field(min_length=1)
    by: str = Field(min_length=1)
    #: fetched beside the abstracts and opened by nobody yet: no decision or quote rests on it
    ahead: bool = Field(default=False, exclude_if=lambda v: not v)


class UnreadText(Stored):
    """A paper whose full text could not be read, with what each open address answered."""

    paper: str = Field(min_length=1)
    why: str = Field(min_length=1)
    by: str = Field(min_length=1)


ScreeningRound = Literal["title", "abstract", "full_text"]
ScreeningOutcome = Literal["pass", "exclude", "pending", "unavailable"]


class ScreeningDecision(Stored):
    paper_id: str
    protocol_id: str
    round: ScreeningRound
    outcome: ScreeningOutcome
    criterion: str
    reason: str = Field(min_length=1)
    locator: str = ""
    by: str


class SearchRun(Stored):
    """One search: its ``queries``, the records the sources returned (``found``) and the unique
    papers left after removing duplicates (``papers``, each kept in ``records``), with the sources
    that failed. Only a paper that was read owes a decision; the others count as found, not read
    (``review``: ``not_screened``)."""

    queries: list[str] = Field(min_length=1)
    found: int = Field(ge=0)
    papers: list[str] = []
    errors: list[str] = []
    #: The sources searched (their names), so the scope of the search is public; ``errors``
    #: names those that could not be reached.
    sources: list[str] = []
    by: str = Field(min_length=1)
    records: list[FoundPaper] = Field(default_factory=list, exclude_if=lambda value: not value)
    trace: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda value: not value)


class ProposedSources(Stored):
    """Search hits awaiting permission to enter a Run's evidence corpus."""

    queries: list[str]
    found: int
    records: list[FoundPaper]
    errors: list[str]
    sources: list[str]
    trace: dict[str, Any] = Field(default_factory=dict)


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


class GapJustification(BaseModel):
    known: str = Field(min_length=1)
    established_by: list[str] = Field(min_length=1)
    open_problem: str = Field(min_length=1)
    supporting_evidence: list[str] = Field(min_length=1)
    contribution: str = Field(min_length=1)


class StudyGroup(Stored):
    reports: list[str] = Field(min_length=2)
    reason: str = Field(min_length=1)
    by: str


class Bearing(BaseModel):
    """What a paper's own results say about one possible answer of an open question
    (``candidate``, its id: hypothesiscandidate-...), in the passage quoted; ``not_tested``: the
    paper reports no such result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate: str = Field(min_length=1)
    direction: Literal["supports", "against", "mixed", "null", "not_tested", "unclear"]
    quote: str = ""
    effect: str = ""


#: What a study needs of earlier work, each used later: the closest study says what is new here,
#: a published size is what the plan and the result are read beside, and what explains the outcome
#: names the mechanism and what must be held equal.
Need = Literal["closest", "size", "explains"]


class EvidenceFinding(Stored):
    claim: str = Field(min_length=1)
    card: str
    population: str
    study_design: str
    measure: str
    direction: Literal["supports", "against", "mixed", "null", "not_tested", "unclear"]
    effect: str = ""
    uncertainty: str = ""
    locator: str = Field(min_length=1)
    applicability: str = ""
    by: str
    passage: str = Field(default="", exclude_if=lambda value: not value)
    evidence_depth: Literal["", "abstract", "full_text"] = Field(
        default="", exclude_if=lambda value: not value
    )
    source_version: str = Field(default="", exclude_if=lambda value: not value)
    bears_on: list[Bearing] = Field(default_factory=list, exclude_if=lambda value: not value)
    answers: list[Need] = Field(default_factory=list, exclude_if=lambda value: not value)


class EvidenceComparison(Stored):
    """A comparison of findings that preserves their design and interpretation limits."""

    focus: str = Field(min_length=1, max_length=4000)
    findings: list[str] = Field(min_length=2, max_length=100)
    relationship: Literal[
        "agreement", "different_results", "different_designs", "insufficient_overlap"
    ]
    differences: str = Field(min_length=1, max_length=4000)
    limits: str = Field(min_length=1, max_length=4000)
    next_step: str = Field(min_length=1, max_length=4000)
    by: str = Field(min_length=1, max_length=200)


class ExtractionLimit(Stored):
    paper: str
    assessment: str
    source_version: str
    reason: str = Field(min_length=1)
    by: str


class PublishedSize(BaseModel):
    """The size one earlier study found, put in this study's own unit by arithmetic code computed
    again (``low_from``, ``high_from``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding: str
    study: str
    low: float
    high: float
    low_from: str
    high_from: str
    how: str = ""


class TriedOpening(BaseModel):
    """Something earlier studies seemed to leave open, after a search that tried to answer it.
    ``gap``: the gap written from what was left, empty when none was (``why``). ``status``:
    answered by a study that was read, standing, given up (dropped), not tested since nobody could
    look, or unfinished since a step gave no answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    first: str
    gap: str = ""
    question: str = ""
    columns: list[str] = []
    if_yes: str = ""
    if_no: str = ""
    why: str = ""
    status: Literal["answered", "stands", "dropped", "untested", "unfinished"]
    names_tried: list[str] = []
    against: list[str] = []


class Survey(Stored):
    """What the literature survey code ran adds up to for one question: which study came nearest,
    what is settled and what is not, the size to expect in the outcome's own unit, and what is left
    open once somebody tried to answer it. Each statement names findings the record holds."""

    #: the study's question as it was worded when the survey was made, and as the survey put it
    asked: str = Field(min_length=1)
    question: str = Field(min_length=1)
    #: the question it was made for, with its outcome and what it compares: a survey speaks for a
    #: question of the same columns, however it is worded
    of: str = ""
    outcome: list[str] = []
    compared: list[str] = []
    practice: str = ""
    names: list[str] = []
    closest: str = ""
    settled: str = ""
    unsettled: str = ""
    unit: str = ""
    sizes: list[PublishedSize] = []
    #: sizes that looked usable and were not used, each with why
    left_out: list[str] = []
    #: what a size above zero means, naming both groups
    above_zero: str = ""
    #: the smallest difference that matters as it stood then (``amount``, ``unit``; empty: none was
    #: given; None: an older survey, which did not note it), and the data
    mattered: dict[str, Any] | None = None
    data: str = ""
    against_what_matters: str = ""
    trust: Literal["good", "fair", "weak", "none"] = "none"
    trust_why: str = ""
    openings: list[TriedOpening] = []
    #: papers found, opened, read whole, read in part, read by their abstract and kept, those no
    #: text could be had of, searches of the web, and the studies a referee who saw nothing of the
    #: review named, with how many of them it held already
    counts: dict[str, int] = {}
    #: papers that matter most and that nobody could open: the person may hold them
    closed: list[str] = []
    #: the documents of the study it was given, by the id each is read at
    documents: list[str] = []
    limits: list[str] = []
    by: str = Field(min_length=1)


class Gap(Stored):
    """What the literature has not answered, from the cards it cites (``based_on``). ``scope``:
    where and up to when it was searched, so the gap claims no more than "not found within this
    scope"; a ``new`` gap, resting on absence, is refused without it."""

    kind: GapKind
    text: str = Field(min_length=1)
    scope: str = ""
    proposed_by: str
    justification: GapJustification | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    corpus: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    replaces: str = Field(default="", exclude_if=lambda value: not value)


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


#: The answer to an objection (``logos_data.review.Answer``); the last two are older records'
#: words for a limit (``phases.resolutions``).
Outcome = Literal["fixed", "limit", "disagree", "limitation", "confirmed"]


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
    #: of an older record: what a confirmed objection waits for; empty: still to repair
    needs: str = Field(default="", exclude_if=lambda value: not value)


#: The checklist the critic scores against, so it judges each point instead of agreeing:
#: ``support`` (do the cited studies say what the claim says), ``chain`` (does the mechanism follow
#: from the theory and the prediction from the mechanism), ``refutable``, ``confounder`` (a
#: confounder or rival not named), ``claim`` (above what the design allows), ``measure`` (a column
#: that does not measure the concept), ``feasible`` (the data cannot answer it), ``other``.
#: Code adds ``screening`` (a study the reviewer screened the other way); ``missed_study`` stands
#: in older records, from before the survey looked for them.
CriticCheck = Literal[
    "support",
    "chain",
    "refutable",
    "confounder",
    "claim",
    "measure",
    "feasible",
    "other",
    "missed_study",
    "screening",
]


#: The integrity rules a finding about a study's framing may name: ``provenance`` (a quote or a
#: number nobody can trace), ``no_peeking`` (the sealed rows or the outcome chose the question or
#: its test), ``full_denominator`` (what was left out is not said), ``claim_above_evidence``,
#: ``meaning`` (what the researcher asked was changed without them).
IntegrityRule = Literal[
    "provenance", "no_peeking", "full_denominator", "claim_above_evidence", "meaning"
]


class Objection(BaseModel):
    """One finding of the review: what it is about (an id of the record: a question, a
    hypothesis, a card, the protocol), which point of the checklist it fails, why, and the ids it
    rests on (``evidence``). Code adjudicates what can be checked: a finding whose evidence is not
    on the record is ``rejected`` with why, shown but never in the way; ``code`` says what code's
    own check found. ``by``: the critic, or code (a fact it counted, such as a missed study)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str = Field(min_length=1)
    check: CriticCheck = "other"
    text: str = Field(min_length=1)
    #: what a reader would then believe or decide wrongly
    harm: str = Field(default="", exclude_if=lambda value: not value)
    severity: Severity = Field(default="high", exclude_if=lambda value: value == "high")
    blocking: bool = Field(default=True, exclude_if=lambda value: value is True)
    #: the integrity rule it breaks: only a finding that names one stops a handoff
    rule: IntegrityRule | None = Field(default=None, exclude_if=lambda value: value is None)
    clear_when: str = Field(default="", exclude_if=lambda value: not value)
    evidence: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    status: Literal["open", "rejected"] = Field(
        default="open", exclude_if=lambda value: value == "open"
    )
    rejected_why: str = Field(default="", exclude_if=lambda value: not value)
    code: str = Field(default="", exclude_if=lambda value: not value)
    by: Literal["critic", "code"] = Field(default="critic", exclude_if=lambda v: v == "critic")


class ExpectedStudy(BaseModel):
    """Older records: a study the reviewer expected any review of this question to hold,
    and why: the paper as its source gave it, never a title recalled."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    paper: FoundPaper
    why: str = Field(min_length=1)


class BlindScreen(BaseModel):
    """The reviewer's own screening of a paper the review screened, on the review's criteria,
    without its decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    paper: str = Field(min_length=1)
    included: bool
    criterion: str = ""
    reason: str = Field(min_length=1)


class BlindReview(Stored):
    """What the reviewer found before it read the assistant's work, committed (its id is the
    digest of its content) before the comparison: the questions it would ask of this data for this
    purpose, what the data cannot answer, the rival explanations it expects named, and its
    screening of a sample of the review's papers. ``basis_sha256``: the
    research basis it was made on; ``brief_sha256`` and
    ``sample``: the brief it read and the papers it was given to screen, what it saw of the
    study; a later round on the same brief reuses it."""

    model: str = Field(min_length=1)
    basis_sha256: str = Field(min_length=1)
    brief_sha256: str = ""
    sample: list[str] = []
    questions: list[str] = []
    out_of_reach: list[str] = []
    rivals: list[str] = []
    expected: list[ExpectedStudy] = []
    screened: list[BlindScreen] = []
    searches: list[str] = []
    notes: list[str] = []


class Agreement(BaseModel):
    """How the reviewer's blind screening agrees with the review's on the same papers: ``n``
    papers, ``agreed``, Cohen's ``kappa`` (None under two papers or when chance agreement is
    complete) and the papers screened the other way."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n: int = Field(ge=0)
    agreed: int = Field(ge=0)
    kappa: float | None = None
    disagreed: list[str] = []


class ChallengePoint(BaseModel):
    """One point of a ``Challenge``: the id it is on, what is wrong or missing, the ids of the
    record it rests on, and what the work should change."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    on: str = Field(min_length=1)
    text: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)
    change: str = ""
    severity: Severity = Field(default="high", exclude_if=lambda value: value == "high")


class Challenge(Stored):
    """How the first reading of the review (``Critique.early``) was recorded before it was one;
    ``phases`` reads it as one, and nothing writes it."""

    stage: Literal["questions", "hypotheses"] = "hypotheses"
    state: Literal["done", "not_independent", "failed"]
    model: str | None = None
    reason: str = ""
    on: list[str]
    points: list[ChallengePoint] = []
    #: read from records made while the reviewer also scored each item 1 to 10
    scores: list[dict[str, Any]] = Field(default=[], exclude_if=lambda value: not value)
    set_aside: list[str] = []
    text: str = ""


class CheckVerdict(BaseModel):
    """The reviewer's verdict on the answer to one point of a ``Challenge``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    resolved: bool
    reason: str = Field(min_length=1)
    evidence: list[str] = []


class ChallengeCheck(Stored):
    """What the reviewer of a ``Challenge`` found when it reread the answers; none is made now."""

    challenge: str
    state: Literal["done", "not_independent", "failed"]
    model: str | None = None
    reason: str = ""
    answers: dict[str, str] = {}
    verdicts: list[CheckVerdict] = []
    text: str = ""


class Critique(Stored):
    """The independent review of the questions and hypotheses in ``on`` (their ids when it ran):
    ``done`` by a model other than the assistant's, or ``not_independent`` (no critic model, or
    the assistant's own) with its ``reason``. ``blind``: the reviewer's blind analysis, committed
    first; ``agreement``: its screening against the review's. It changes nothing: each finding is
    rechecked and answered. Once the research basis changes, it is stale. ``early``: the first
    reading, of the open questions while they are easy to change, which no handoff waits for.
    ``goes_on``: the reading before, whose points stay in the review; ``checks``: what this one
    says of those still standing, by their number in the whole review. ``failed``: one attempt,
    which the platform counts; ``unavailable``: no review can be had (the Run's rounds are spent;
    in an older record, it failed again), so the study goes on without one, a limitation."""

    state: Literal["done", "not_independent", "failed", "unavailable"]
    model: str | None = None
    reason: str = ""
    on: list[str]
    objections: list[Objection] = []
    text: str = ""
    basis_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)
    blind: str | None = Field(default=None, exclude_if=lambda value: value is None)
    agreement: Agreement | None = Field(default=None, exclude_if=lambda value: value is None)
    early: bool = Field(default=False, exclude_if=lambda value: not value)
    goes_on: str | None = Field(default=None, exclude_if=lambda value: value is None)
    checks: dict[str, dict[str, Any]] = Field(default={}, exclude_if=lambda value: not value)


#: what a study may answer of a hypothesis (``logos_execution.decide.Kind``)
StudyAnswer = Literal["yes", "more_unclear_size", "no", "inconclusive", "not_answerable"]


class Purpose(Stored):
    """What the answer is for: what it serves (``use``), who uses it, and what answer A and
    answer B would each lead to, blank while nobody said. Two answers leading to the same action
    make the question carry no information; ``same_action`` says so, and the stage tells the
    researcher. ``a_when`` and ``b_when``: the answers the person tied each action to, so
    the report can print the one that applies; left out while nobody tied them. They answer what
    the person asks: "yes" is that the difference they ask about is there and big enough to
    matter, "no" that it is not, whichever way a hypothesis is written later."""

    use: str = Field(min_length=1)
    users: str = ""
    if_a: str = ""
    if_b: str = ""
    a_when: list[StudyAnswer] = Field(default=[], exclude_if=lambda value: not value)
    b_when: list[StudyAnswer] = Field(default=[], exclude_if=lambda value: not value)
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
    product_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)


class Handed(Stored):
    """A published snapshot. Older records contain only its hash."""

    question: str = Field(min_length=1)
    document_sha256: str = Field(min_length=64, max_length=64)
    by: str = Field(min_length=1)
    run_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    basis_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)
    document: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    data_handoff: DataHandoffRef | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


for _cls in (
    Question,
    Hypothesis,
    HypothesisCandidate,
    Decision,
    SourceCard,
    Protocol,
    SearchRun,
    ProposedSources,
    Appraisal,
    Gap,
    StudyGroup,
    EvidenceFinding,
    EvidenceComparison,
    ExtractionLimit,
    Critique,
    Challenge,
    ChallengeCheck,
    BlindReview,
    Stopped,
    Purpose,
    CausalSketch,
    Handed,
    Intake,
    Resolution,
    FullText,
    UnreadText,
    Survey,
    ScreeningDecision,
):
    KINDS.setdefault(_cls.__name__, _cls)
