"""What the question stage hands the design stage, in a form a machine reads.

- **The question** (required): the one the researcher chose as main, with its kind, family,
  columns by role, unit, population, the criterion of "done", the ceiling and why it is not
  higher, its threats and rivals, and the measurement validity of its columns.
- **The hypotheses** (0..n): those of the main question; a describe or structure question hands
  none. Each says whether it was stated before or after its relation was looked at.
- **The denominator**: every question and hypothesis considered, the dropped ones too, so the
  design stage can correct for the comparisons the study made.
- **Requests back**: what the data stage was asked for (a variable, the source of the data).
- **Evidence**: the studies read (kept or set aside, each quote checked or not) and the gaps
  named on them, conflicts among them: what the field said before this study.
- **Ethics**: the five questions of the checklist with the researcher's answers, and what code
  warned of (small groups, a causal claim on an attribute).
- **Limitations**: every exit condition left unmet when the researcher moved on past a phase.

The outcome is ``handed`` (a question) or ``stopped``: "this data cannot answer the question you
care about, because ..., it needs ..." is a valid result, handed on as such.

Nothing is handed before a person chose the main question; the stage refuses instead.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field

from logos_data.objects import Run
from logos_data.record import StudyRecord
from logos_data.review import COMPLETE
from logos_question import challenge, ethics, framing, hypothesis_candidates, review, synthesis
from logos_question.cards import current as current_cards
from logos_question.data_view import (
    TIMING,
    DataView,
    evidence_ids,
    evidence_of,
    leads,
    standing,
)
from logos_question.families import NEEDS_HYPOTHESIS
from logos_question.feasibility import (
    confirm_on,
    feasibility,
    issues_for,
)
from logos_question.literature import screening
from logos_question.literature import work as review_work
from logos_question.objects import (
    Critique,
    DataHandoffRef,
    Decision,
    EvidenceFinding,
    Handed,
    Question,
    SearchRun,
)
from logos_question.phases import (
    PLAN,
    SESOI,
    critique_of,
    critique_state,
    current_hypotheses,
    current_questions,
    intake_of,
    latest,
    publication_basis,
    resolutions,
    review_points,
    stopped_of,
    unreviewed,
)
from logos_question.rules import (
    NOT_CHOSEN,
    QUESTION_WITHDRAWN,
    against_pilot,
    chain_problems,
    direction_of,
    reading_of,
    rests_on,
    set_problems,
)

#: 1.1 states each hypothesis as a proposal, with its support and its uncertainty.
HANDOFF_VERSION = "1.1.0"
SCHEMA_ID = f"https://logos.local/schemas/question-handoff/{HANDOFF_VERSION}.json"
#: The stop at which a person sends a request back to the data stage.
REQUEST_BACK = "request_back"

#: the kind of the rule that names the columns a person said are known only after the outcome
KNOWN_AFTER = "known_after_outcome"


#: what the document carries of the purpose
PURPOSE = {"use", "users", "if_a", "if_b", "same_action", "a_when", "b_when", "by"}


class HandoffRefused(ValueError):
    """The stage has nothing it may hand on yet."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HandedQuestion(_Strict):
    id: str
    text: str
    source: str
    why_it_matters: str
    kind: str
    family: str
    unit: str
    population: str
    targets: dict[str, list[str]]
    done_when: str
    #: the source's words on how the exposure was assigned; the ceiling says how they were read
    assigned: str = Field(default="", exclude_if=lambda value: not value)
    ceiling: str
    ceiling_reasons: list[str]
    threats: list[str]
    rivals: list[str]
    measurement_validity: dict[str, str]
    chosen_by: str
    feasibility: list[dict[str, Any]]
    #: The arrows of an effect question's causal graph, ``source`` None when unsourced.
    dag: list[dict[str, Any]]


class HandedHypothesis(_Strict):
    id: str
    #: a hypothesis is a proposal until a later stage tests it, never a finding
    status: Literal["proposed, not tested"] = "proposed, not tested"
    form: str
    reasoning: list[str]
    statement: str
    refuted_if: str
    chain: dict[str, Any] | None
    prediction: str | None
    sesoi: dict[str, Any] | None
    zone: list[float | None]
    unit: str
    rival: bool
    rival_prediction: str
    confirm_on: Literal["the same rows", "unseen rows", "new data or a replication"]
    columns: dict[str, list[str]]
    look: Literal["before", "after"]
    looked: list[str]
    #: the looks at its columns taken after it was stated (a critique's recheck, a repair): they
    #: never change its label, and the denominator names them
    looked_after: list[str] = Field(default=[], exclude_if=lambda value: not value)
    grounds: list[str]
    dag_reviewed_by: str | None
    limits: list[str]
    #: what it rests on, each item with its own numbers: the data handoff's items and the
    #: kept studies with their checked quote
    support: list[dict[str, Any]]
    #: how design tests it: the quantity, the unit, the rows, what supports, refutes or leaves it
    #: undecided, and what each result changes for the purpose
    test: dict[str, Any] | None = Field(default=None, exclude_if=lambda v: v is None)
    #: what is not known about it, from those numbers and its look; none is judged here
    uncertainty: list[str]


class HandedLook(_Strict):
    """One read of the outcome in the ledger: its id, the check or code that read it, the
    columns, the rows read and what it rests on (the run of code that took it)."""

    id: str
    check: str
    columns: list[str]
    rows_read: int
    based_on: list[str]


class Considered(_Strict):
    """One question or hypothesis of the denominator."""

    id: str
    kind: Literal["question", "hypothesis"]
    text: str
    kept: bool
    #: the family of a question, the form of a hypothesis: what a stopped stage still shows
    family: str | None = None
    form: str | None = None
    #: what it rests on, and for a question not chosen or taken back, why: a direction the next
    #: study can start from
    refs: list[str] = Field(default=[], exclude_if=lambda value: not value)
    why_not: str = Field(default="", exclude_if=lambda value: not value)


class RequestBack(_Strict):
    asked: str
    reason: str
    by: str


class HandedCard(_Strict):
    id: str
    title: str
    doi: str | None
    quote: str
    quote_checked: bool
    included: bool
    reason: str
    criterion: str
    #: what kind of work it is, as its source says; empty when nobody said
    doc_type: str
    #: whether it goes with the expected answer, against it, both or neither; empty when not said
    stance: str
    evidence_depth: str = Field(default="", exclude_if=lambda v: not v)


class HandedGap(_Strict):
    id: str
    kind: str
    text: str
    cards: list[str]
    #: what a ``new`` gap rests on that has no card: the papers set aside, by title, each
    #: with the round it was decided at
    papers: list[str] = Field(default=[], exclude_if=lambda v: not v)
    #: where and up to when it was searched: a gap claims only "not found within this scope"
    scope: str
    justification: dict[str, Any] | None = Field(default=None, exclude_if=lambda v: v is None)
    corpus: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)


class Evidence(_Strict):
    protocol: dict[str, Any] | None
    prisma: dict[str, Any]
    cards: list[HandedCard]
    appraisals: list[dict[str, Any]]
    gaps: list[HandedGap]
    matrix: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)
    searches: list[dict[str, Any]] = Field(default_factory=list, exclude_if=lambda v: not v)
    source_proposals: list[dict[str, Any]] = Field(default_factory=list, exclude_if=lambda v: not v)
    screening: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)
    synthesis: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)
    #: what this study computed on the exploration rows, with what it returned: the size design
    #: plans from
    pilots: list[dict[str, Any]] = Field(default_factory=list, exclude_if=lambda v: not v)


class StopResult(_Strict):
    why: str
    needs: list[str]
    by: str


class Handoff(_Strict):
    """The handoff document, version ``HANDOFF_VERSION``."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        title="Question handoff",
        json_schema_extra={"$id": SCHEMA_ID},
    )

    schema_version: Literal["1.1.0"] = HANDOFF_VERSION
    data_version: str | None
    outcome: Literal["handed", "stopped"]
    question: HandedQuestion | None
    stopped: StopResult | None
    evidence: Evidence
    ethics: dict[str, Any]
    #: What the answer is for and what answer A and B lead to; None when never stated.
    purpose: dict[str, Any] | None
    hypotheses: list[HandedHypothesis]
    #: every look of the ledger the study stands on, by id, with the run that took it: the
    #: denominator of looks, matched by id and not by count
    looks: list[HandedLook] = Field(default=[], exclude_if=lambda value: not value)
    hypothesis_candidates: list[dict[str, Any]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    considered: list[Considered]
    requests_back: list[RequestBack]
    #: the independent critique of the current version: its state, the critic's model and each
    #: objection with the researcher's answer (None while unanswered); None when none ran
    critique: dict[str, Any] | None
    #: what the researcher brought first: the problem, the documents and papers read first, the
    #: scope; None when not given
    intake: dict[str, Any] | None
    #: the levels it reaches (exploration, research, handoff), each by its conditions
    readiness: dict[str, Any]
    #: whether the handoff level is reached: ready for experiment design as it stands; when not,
    #: what holds it back, each blocking objection still open named (``not_ready``)
    ready_for_design: bool
    not_ready: list[str]
    limitations: list[str]
    data_constraints: list[dict[str, Any]] = Field(default_factory=list, exclude_if=lambda v: not v)


SCHEMA: dict[str, Any] = Handoff.model_json_schema()
Draft202012Validator.check_schema(SCHEMA)
_VALIDATOR = Draft202012Validator(SCHEMA)


def schema_errors(document: dict[str, Any]) -> list[str]:
    """The ways ``document`` breaks ``SCHEMA``; empty when it is valid."""
    return [e.message for e in _VALIDATOR.iter_errors(document)]


def _fields(model: type[BaseModel], item: Any, **given: Any) -> dict[str, Any]:
    def plain(value: Any) -> Any:
        return value.model_dump() if isinstance(value, BaseModel) else value

    return {
        name: given[name] if name in given else plain(getattr(item, name))
        for name in model.model_fields
    }


#: What of a data item the handoff shows beside a hypothesis: its numbers, not its rows.
_SHOWN = ("kind", "description", "columns", "counts", "statistics", "size", "part", "command")


def _size(record: StudyRecord, h: Any) -> dict[str, Any] | None:
    """The size that matters to ``h``, with ``given_by`` when the last decision on it records this
    amount as the researcher's. One recorded without its amount says nothing of who gave it."""
    if h.sesoi is None:
        return None
    own = {h.id, *h.based_on}
    asked = {d.id: d for d in record.items(Decision) if d.stop == SESOI
             and d.subject in own | framing.lineage(record, h.question)}  # fmt: skip
    # this amount in this unit, as the assistant's record of an answer and the answer both hold it
    same = {i for i, d in asked.items() if d.known and d.size
            and (d.size.value, d.size.metric) == (h.sesoi.value, h.sesoi.metric)}  # fmt: skip
    # words about the hypothesis alone that give no amount leave the question's standing
    last = [d for d in asked.values() if d.size or d.subject not in own][-1:]
    theirs = any(d.id in same and any(i in same and not asked[i].by.startswith("agent")
                                      for i in (d.id, *d.based_on)) for d in last)  # fmt: skip
    return h.sesoi.model_dump() | ({"given_by": "researcher"} if theirs else {})


def _looked_after(h: Any, data: DataView | None) -> list[str]:
    """The looks at the columns of ``h`` the ledger holds that its label does not name."""
    if data is None:
        return []
    return [i for i in data.looks_of({c for cols in h.columns.values() for c in cols})
            if i not in h.looked]  # fmt: skip


def _standing(
    record: StudyRecord, h: Any, where: str, data: DataView | None = None
) -> dict[str, Any]:
    """What ``h`` rests on, with the numbers, and what is not known about it: from its grounds,
    its look and the size that matters, as the record holds them; and what else the data
    handoff relates to its outcome that it does not rest on, which a reader weighs against it."""
    theory = list(h.chain.theory_grounds) if h.chain else []
    refs = rests_on(h)
    found = evidence_of(record, refs)
    cards = {c.id: c for c in current_cards(record)}
    support: list[dict[str, Any]] = []
    unknown: list[str] = []
    for ref in refs:
        if ref in found:
            item = found[ref]
            if isinstance(item, str):
                support.append({"id": ref, "from": "data", "role": "suggested_it", "what": item})
                unknown.append(f"{ref}: {item}")
                continue
            shown = {k: item[k] for k in _SHOWN if k in item}
            # a result on the part the hypothesis was stated after is what it grew from, not a test
            role = (
                "suggested_it"
                if h.look == "after" or item.get("part") != "confirmation"
                else "tested_it"
            )
            support.append({"id": ref, "from": "data", "role": role, **shown})
            stats = item.get("statistics") or {}
            if (p := stats.get("p_value")) is not None:
                rows = (item.get("counts") or {}).get("n_rows")
                label = f" ({stats['label']})" if stats.get("label") else ""
                unknown.append(f"{ref}: p {p} on {rows} rows of the {item.get('part')} part{label}")
        elif ref in cards:
            card = cards[ref]
            # a study cited for the mechanism says why, not whether, this table shows it
            role = "mechanism" if ref in theory else "related_study"
            support.append({"id": ref, "from": "literature", "role": role, "title": card.title,
                            "quote": card.quote})  # fmt: skip
    if not support:
        unknown.append("it rests on no data item and no kept study yet")
    if h.look == "after":
        unknown.append(
            f"stated after {', '.join(h.looked) or 'its columns'} were looked at: what it grew "
            f"from is not a test of it; it can be confirmed only on {where}"
        )
    elif h.looked:
        unknown.append(
            "stated after looks at some of its columns, none at the relation it states: "
            f"{', '.join(h.looked)}"
        )
    unknown += against_pilot(h)
    if direction_of(h) is not None and h.sesoi is None:
        unknown.append("no size of effect that matters is given: only its sign can refute it")
    named = {c for cs in (h.columns or {}).values() for c in cs}
    outcome = {c for c, role in (data.roles if data else {}).items() if role == "outcome"} & named
    if outcome:
        # a column known only after the outcome, or barred as a predictor, is no rival account
        barred = {c for c, known in data.known_before.items() if known is False} | {
            c for k in data.constraints if k.get("kind") == "forbidden_column"
            for c in k.get("columns") or []
        }  # fmt: skip
        others = evidence_of(record, [k for k in leads(record) if k not in refs])
        for ref, item in others.items():
            columns = set(item.get("columns") or []) if isinstance(item, dict) else set()
            if not outcome & columns or not columns - outcome or (columns - outcome) & barred:
                continue
            p = (item.get("statistics") or {}).get("p_value")
            unknown.append(
                f"{ref}: the data handoff also relates {', '.join(item.get('columns') or [])} "
                f"to the outcome{f' (p {p})' if p is not None else ''}; this hypothesis does not "
                "rest on it"
            )
    return {"support": support, "uncertainty": unknown}


def _evidence(record: StudyRecord) -> Evidence:
    cards = current_cards(record)
    ids = {c.id for c in cards}
    found, rules = review.found(record), review.protocol(record)
    current = screening.decisions(record).items()
    at = {
        paper: name
        for name in screening.ROUNDS
        for (paper, stage), d in current
        if stage == name and d.outcome in ("pass", "exclude")
    }
    return Evidence(
        protocol=None
        if rules is None
        else rules.model_dump(
            include={
                "include",
                "exclude",
                "queries",
                "version",
                "reason",
                "review",
                "review_why",
                "stopping_rule",
                "staged",
            }
        ),
        prisma=review.prisma(record),
        matrix=synthesis.matrix(record) if rules and rules.staged else {},
        searches=[
            s.model_dump(mode="json", exclude={"records"})
            for s in record.items(SearchRun)
            if s.trace
        ],
        source_proposals=review.source_proposals(record),
        pilots=[
            {"id": r.id, "code": r.command, "output": r.output}  # type: ignore[attr-defined]
            for r in record.items(Run)
            if r.reads_outcome
            and r.output is not None  # type: ignore[attr-defined]
            and r.execution_status == "succeeded"  # type: ignore[attr-defined]
        ],
        screening=screening.progress(record) if rules and rules.staged else {},
        synthesis=(
            review_work.progress(record, limit=1)["coverage"] if rules and rules.staged else {}
        ),
        cards=[HandedCard(**_fields(HandedCard, c)) for c in cards],
        appraisals=[
            a.model_dump(exclude={"id", "based_on", "version"})
            for a in review.appraisals(record).values()
        ],
        gaps=[
            HandedGap(
                id=g.id,
                kind=g.kind,
                text=g.text,
                scope=g.scope,
                justification=g.justification.model_dump() if g.justification else None,
                corpus=g.corpus,
                cards=[b for b in g.based_on if b in ids],
                papers=[
                    f"{found[b].title} (decided on its {at.get(b, 'card').replace('_', ' ')})"
                    for b in g.based_on
                    if b in found
                ],
            )
            for g in synthesis.gaps(record)
        ],
    )


def _other_directions(record: StudyRecord, chosen: Question | None) -> list[str]:
    """What a reader of the other directions must know: the rows held out confirm one study."""
    out = []
    others = chosen is not None and len(current_questions(record)) > 1
    if others and getattr(record, "data_handoff", None):
        out.append(
            "the other questions were opened on the same rows: once the rows held out test this "
            "study's hypotheses, another question needs new rows to be confirmed"
        )
    return out


def _literature_limits(record: StudyRecord) -> list[str]:
    """What of the literature was found and not read, and what was read only in part, with why."""
    left = review.prisma(record)["not_screened"]
    scoped = review.scoped(record)
    # a card keeps the depth it was first written at; a later note may have read the full text
    read = {f.card for f in record.items(EvidenceFinding) if f.evidence_depth == "full_text"}  # type: ignore[attr-defined]
    why = review.unread_texts(record)
    kept = [c for c in current_cards(record) if c.included]
    on_abstract = sorted(
        f"{c.title} ({why.get(c.paper, 'not opened')})"
        for c in kept
        if c.evidence_depth == "abstract" and c.id not in read
    )
    out = [f"literature: {left} papers were found and not read"] if left else []
    if reworded := screening.reworded(record):
        out.append(f"literature: {len(reworded)} papers were kept or set aside on a line of the "
                   "criteria that was reworded or dropped since")  # fmt: skip
    if scoped:
        out.append(scoped.reason)
    if on_abstract:
        out.append("literature: these kept papers were read on their abstract only, without the "
                   f"methods and results a full text gives: {'; '.join(on_abstract)}")  # fmt: skip
    if any(c.quote_checked for c in kept):
        out.append("literature: code checked that each quote stands word for word in its source; "
                   "that it supports the claim is the assistant's reading")  # fmt: skip
    return out


def _critique(record: StudyRecord) -> dict[str, Any] | None:
    found = critique_of(record)
    if found is None:
        return None
    answers = resolutions(record, found)
    blocking = {p.index for p in review_points(record, found) if p.blocking}
    return {
        "state": critique_state(record),
        "model": found.model,
        **({"basis_sha256": found.basis_sha256} if found.basis_sha256 else {}),
        **({"blind": found.blind} if found.blind else {}),
        **({"agreement": found.agreement.model_dump(mode="json")} if found.agreement else {}),
        "objections": [
            {**o.model_dump(), "severity": o.severity, "blocking": n in blocking,
             "answer": None if n not in answers
             else answers[n].model_dump(include={"outcome", "why", "by", "evidence"})}
            for n, o in enumerate(found.objections)
        ],
    }  # fmt: skip


def _unsound(record: StudyRecord, mine: list[Any]) -> list[str]:
    """What the design stage must never receive, whoever decided to hand on: a claim resting on a
    card whose quote code did not find. Everything else is handed on as a limitation."""
    cards = {c.id: c for c in current_cards(record)}
    used = [ref for h in mine for ref in rests_on(h)]
    unchecked = sorted({r for r in used if r in cards and not (
        cards[r].included and cards[r].quote_checked)})  # fmt: skip
    problems = [f"{r}: cited, but its quote was not found in its source" for r in unchecked]
    problems += [
        f"{r}: cited, but the source is no longer eligible: this data version and the kept papers "
        "do not hold it"
        for r in sorted(set(used) - cards.keys() - evidence_ids(record).keys())
    ]
    clear = "propose the hypothesis again without it and take this one back (question_withdraw)"
    return [f"{p}: {clear}" for p in problems]


def _judged(record: StudyRecord) -> list[str]:
    """What the assistant decided in the researcher's place, with its reason: whoever
    takes the study on reads whose call it was. Column timing has its own line (``issues_for``)."""
    return [
        f"{d.stop} ({d.subject}): decided by the assistant, not by the researcher: "
        f"{d.choice!r}, because {d.reason}"
        for d in standing(record)
        if not d.known and d.stop != TIMING
    ]


def _left_open(record: StudyRecord) -> list[str]:
    """The objections of the review still open at the handoff, those that break an integrity rule
    first, each a limitation in the reviewer's words: the review finds limits, the researcher
    decides to hand on with them. One confirmed, or never answered, is such a limit too (a missed
    study, a screening the reviewer reads otherwise)."""
    review_ = critique_of(record)
    if review_ is None:
        return []
    missing = []
    if critique_state(record) == "unavailable":
        why = list(record.items(Critique))[-1].reason  # type: ignore[attr-defined]
        new = ", ".join(unreviewed(record)) if review_.state == "done" else ""
        of = f" of what changed since the last one: {new}" if new else ""
        missing = [f"No independent review{of}. None could be had ({why})"]
    points = review_points(record, review_)
    return missing + [
        f"Open after the independent review (#{p.index}): {p.text}" for p in points if p.stops
    ] + [
        f"Noted by the independent review (#{p.index}): {p.text}"
        + (f" It waits for: {p.needs}" if p.needs else "")
        for p in points
        if not p.stops and p.outcome in (None, "confirmed")
    ]


def _condition(name: str, holds: bool, yes: str, no: str) -> dict[str, Any]:
    return {"name": name, "holds": holds, "why": yes if holds else no}


def readiness(
    record: StudyRecord,
    data: DataView | None = None,
    *,
    repair_note: str | None = None,
) -> dict[str, Any]:
    """Whether experiment design can take the study over (level ``handoff``), by what only this
    stage owes it: a chosen main question, at least one hypothesis design can test as handed
    (each says which way it goes and what refutes it) unless the question only asks how much or
    what is there, and an independent review of this version. A stop is a brief, not a design input.
    Everything else the record shows open (an objection of the review, a gap, a column's timing,
    the evidence) is not design's
    gate: it goes with the package as a limitation (``notes``), for design to weigh."""
    questions: list[Question] = latest(list(record.items(Question)))  # type: ignore[arg-type]
    hypotheses = current_hypotheses(record)
    main = [q for q in questions if q.main and q.chosen_by]
    stop = stopped_of(record)
    mine = [h for h in hypotheses if main and h.question == main[0].id]
    found = critique_of(record)
    state = critique_state(record)
    repaired = bool(repair_note and found and found.state == "done" and found.basis_sha256)
    unread = unreviewed(record)
    scope = getattr(record, "question_intake", None) or {}
    from_literature = scope.get("mode") == "literature_only"
    conditions = [
        _condition("chosen", len(main) == 1, "the main question is chosen",
                   "no main question is chosen"),
        _condition("testable", bool(mine or (main and main[0].family not in NEEDS_HYPOTHESIS)),
                   "a hypothesis is handed" if mine else "the question is answered as it stands",
                   "; ".join(set_problems(main[0], mine)) if main
                   else "no hypothesis is handed"),
        _condition("critique", state in COMPLETE or (repaired and not unread),
                   "no review of this version could be had: a limitation" if state == "unavailable"
                   else "review and repairs recorded" if repaired
                   else "read by no other model: a limitation" if state == "not_independent"
                   else "this version was reviewed",
                   "the independent review did not read what is handed: "
                   + (f"{', '.join(unread)}. When the change answers a point of the review, record "
                      "it as fixed (record_finding_recheck); else ask for another review "
                      "(read_review_feedback, again)" if unread else (
                       "the study changed after it and no repair is restated: record the finding "
                       "it answers as fixed, with what you made, then say what changed when you "
                       "hand on (summary)" if state == "stale"
                       else "no review of this version"))),
        _condition("data", from_literature or getattr(record, "data_handoff", None) is not None,
                   "this Run reads literature alone: what it hands on waits for data"
                   if from_literature else "the data stage's package is pinned",
                   "no data stage's package is pinned: design reads the data from it"),
    ]  # fmt: skip
    reached = all(c["holds"] for c in conditions)
    return {
        "level": "handoff" if reached else None,
        "levels": [{"level": "handoff", "conditions": conditions, "reached": reached}],
        "notes": _notes(record, data, main, mine, stop),
    }


def _notes(record, data, main, mine, stop) -> list[str]:
    """What the record shows open that design weighs rather than waits for."""
    out = []
    if framing.purpose(record) is None and not any(
        d.stop == "goal"
        for d in record.items(Decision)  # type: ignore[attr-defined]
    ):
        out.append("nobody said what the answer is for")
    kept = [c for c in current_cards(record) if c.included]
    if any(not c.quote_checked for c in kept):
        out.append("a kept study has no checked quote")
    out += [f"{g.id}: {issue}" for g in synthesis.gaps(record)
            for issue in synthesis.gap_issues(record, g)]  # fmt: skip
    out += [f"{g.id}: {news}" for g in synthesis.gaps(record)
            if (news := synthesis.gap_news(record, g))]  # fmt: skip
    # with no data version yet there is no feasibility to read
    if main:
        out += set_problems(main[0], current_hypotheses(record))
        out += [p for h in mine for p in chain_problems(h)]
    has_data = data is not None and data.version is not None
    if main and has_data and stop is None:
        out += [i["text"] for i in feasibility(main[0], mine, data) if i["met"] is not True]
    return out


def not_ready(record: StudyRecord, data: DataView | None) -> list[str]:
    """What keeps experiment design from taking the study over, by the rules the package itself
    is read with: the last phases show it while it can still be repaired. Feasibility has a row
    of its own, and so has the critique."""
    return [
        condition["why"]
        for level in readiness(record, data, repair_note="repaired")["levels"]
        for condition in level["conditions"]
        if not condition["holds"] and condition["name"] != "critique"
    ]


def _known_after(data: DataView) -> list[dict[str, Any]]:
    """The columns a person said are known only after the outcome, as a rule the design keeps. One
    the assistant judged so is no rule: the limitations say it (``issues_for``)."""
    late = [c for c, known in data.known_before.items() if not known]
    columns = sorted(c for c in late if c not in data.timing_judged)
    if not columns:
        return []
    return [{"kind": KNOWN_AFTER, "columns": columns, "value": None, "binding": True,
             "rule": "known only after the outcome: never use to predict or adjust"}]  # fmt: skip


def handoff(
    record: StudyRecord,
    data_version: str | None = None,
    data: DataView | None = None,
    *,
    repair_note: str | None = None,
    limits: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """The handoff document of ``record``: the chosen main question, or the researcher's stop.
    Refused until a person chose the main question or stopped. With ``data``, the
    question carries its feasibility and each hypothesis where it may be confirmed (one stated
    after looking: only on unseen rows or new data)."""
    if data is not None and data_version is None:
        data_version = data.version
    questions: list[Question] = latest(list(record.items(Question)))  # type: ignore[arg-type]
    hypotheses = current_hypotheses(record)
    main = [q for q in questions if q.main and q.chosen_by]
    stop = stopped_of(record)
    if len(main) != 1 and stop is None:
        raise HandoffRefused(
            "the researcher chooses one main question before the handoff (question_request_choose)"
        )
    chosen = main[0] if main else None
    mine = [h for h in hypotheses if chosen and h.question == chosen.id]
    if chosen is not None and (problems := _unsound(record, mine)):
        raise HandoffRefused("; ".join(problems))
    reasons = {
        d.subject: d.reason  # type: ignore[attr-defined]
        for d in record.items(Decision)
        if d.stop in (NOT_CHOSEN, QUESTION_WITHDRAWN)  # type: ignore[attr-defined]
    }
    considered = [
        Considered(
            id=q.id, kind="question", text=q.text, kept=q is chosen, family=q.family, refs=q.refs,
            why_not="" if q is chosen else next(
                (reasons[i] for i in (q.id, *q.based_on) if i in reasons), ""),
        )
        for q in questions
    ] + [
        Considered(
            id=h.id, kind="hypothesis", text=h.statement, kept=h in mine, form=h.form,
            refs=h.grounds,
        )
        for h in hypotheses
    ]  # fmt: skip
    requests = [
        RequestBack(asked=d.choice, reason=d.reason, by=d.by)
        for d in record.items(Decision)
        if d.stop == REQUEST_BACK  # type: ignore[attr-defined]
    ]
    critique = _critique(record)
    if repair_note and critique is not None and critique["state"] in ("stale", "unavailable"):
        state = "repaired" if critique["state"] == "stale" else "unavailable"
        critique = {**critique, "state": state, "repair_note": repair_note}
    document = Handoff(
        data_version=data_version,
        outcome="handed" if chosen else "stopped",
        hypothesis_candidates=hypothesis_candidates.view(record),
        question=None
        if chosen is None
        else HandedQuestion(
            **_fields(
                HandedQuestion,
                chosen,
                feasibility=feasibility(chosen, mine, data),
                dag=[]
                if (g := framing.sketch(record, chosen.id)) is None
                else [e.model_dump() for e in g.edges],
            )
        ),
        stopped=None
        if chosen or stop is None
        else StopResult(why=stop.why, needs=stop.needs, by=stop.by),
        evidence=_evidence(record),
        purpose=None
        if (p := framing.purpose(record)) is None
        else p.model_dump(include=PURPOSE),
        ethics=ethics.checklist(record, [chosen] if chosen else questions, data),
        hypotheses=[
            HandedHypothesis(
                **_fields(
                    HandedHypothesis,
                    h,
                    status="proposed, not tested",
                    sesoi=_size(record, h),
                    confirm_on=(where := confirm_on(h, data)),
                    looked_after=_looked_after(h, data),
                    **_standing(record, h, where, data),
                )
            )
            for h in mine
        ],
        looks=[]
        if data is None
        else [
            HandedLook(
                id=k.id,
                check=k.check,
                columns=list(k.columns),
                rows_read=k.rows_read,
                based_on=list(k.based_on),
            )  # fmt: skip
            for k in data.looks
        ],
        considered=considered,
        requests_back=requests,
        critique=critique,
        readiness=(ready := readiness(record, data, repair_note=repair_note)),
        ready_for_design=ready["levels"][-1]["reached"],
        not_ready=[
            c["why"] for level in ready["levels"] for c in level["conditions"] if not c["holds"]
        ],
        intake=None
        if (given := intake_of(record)) is None
        else given.model_dump(include={"problem", "documents", "papers", "scope", "by"}),
        limitations=list(
            dict.fromkeys(
                PLAN.carried(record)
                + list(limits)
                + (issues_for(chosen, mine, data) if chosen else [])
                + ([reading_of(chosen)] if chosen and chosen.ceiling == "causal" else [])
                + _literature_limits(record)
                + _other_directions(record, chosen)
                + ready["notes"]
                + _left_open(record)
                + _judged(record)
                + challenge.left_open(record)
                + (
                    [
                        "the study changed after the independent review: the changes were not "
                        "reviewed or rechecked against evidence"
                    ]
                    if critique is not None and critique["state"] == "stale"
                    else []
                )
            )
        ),
        data_constraints=[*data.constraints, *_known_after(data)] if data is not None else [],
    ).model_dump(mode="json")
    if errors := schema_errors(document):
        raise HandoffRefused(f"the handoff breaks its schema: {errors}")
    return document


def document_hash(document: dict[str, Any]) -> str:
    content = json.dumps(document, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(content).hexdigest()


def publish(
    record: StudyRecord,
    *,
    by: str,
    data: DataView | None = None,
    data_handoff: DataHandoffRef | None = None,
    repair_note: str | None = None,
    run_id: str | None = None,
    limits: list[str] | tuple[str, ...] = (),
) -> Handed:
    document = handoff(record, data=data, repair_note=repair_note, limits=limits)
    # one way on: a chosen question with a hypothesis design can test, through design's own gate
    if (document.get("readiness") or {}).get("level") != "handoff":
        raise HandoffRefused(
            "experiment design would refuse this package: " + "; ".join(document["not_ready"])
        )
    question = document["question"]
    stop = stopped_of(record) if question is None else None
    subject = stop.id if stop is not None else question["id"]
    snapshot = Handed(question=subject, document_sha256=document_hash(document), by=by,
                      document=document, based_on=[subject], data_handoff=data_handoff,
                      basis_sha256=publication_basis(record), run_id=run_id)  # fmt: skip
    record.append(snapshot)
    return snapshot


def read_snapshot(snapshot: Handed) -> dict[str, Any]:
    document = snapshot.document
    if document is None:
        raise HandoffRefused("This older handoff has no stored document. Publish it again.")
    if document_hash(document) != snapshot.document_sha256:
        raise HandoffRefused("The stored document does not match its published hash.")
    return document
