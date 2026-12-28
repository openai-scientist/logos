"""The independent challenge, by a reviewer on another model: one early reading, while the questions
are easy to change, of the open questions with what is drafted of their answers and the leads of
the data handoff. It points out a stronger lead, a question these rows cannot answer, one that
is another one said again, a missing explanation, a test that cannot run.
Code keeps what it can check (each point rests on ids of the record; one that cites none is set
aside with why). The points stand beside the researcher's choice; one is a limit
of the handoff until what it is on changes in meaning or is taken back. No answer is owed. A record
made when the assistant answered each point and the reviewer reread the answers is read as it
was."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from logos_data.objects import Run
from logos_data.record import StudyRecord
from logos_question import (
    cards,
    data_view,
    framing,
    hypothesis_candidates,
    independent,
    proposals,
    rules,
)
from logos_question.data_view import DataView
from logos_question.objects import (
    Challenge,
    ChallengeCheck,
    ChallengePoint,
    Decision,
    EvidenceFinding,
    Hypothesis,
    HypothesisCandidate,
    Purpose,
    Question,
)

#: The stop where the assistant answers a point of the challenge (``subject``: ``<id>#<n>``).
STOP = "challenge"

def latest(record: StudyRecord) -> Challenge | None:
    found = list(record.items(Challenge))
    return found[-1] if found else None  # type: ignore[return-value]


def stage_of(record: StudyRecord) -> str:
    """``questions`` until the researcher chose the main question, ``hypotheses`` after."""
    return "hypotheses" if _main(record) else "questions"


def _main(record: StudyRecord) -> str | None:
    from logos_question.phases import latest as current

    main = [q.id for q in current(list(record.items(Question))) if q.main and q.chosen_by]  # type: ignore[attr-defined]
    return main[-1] if main else None


def answers(record: StudyRecord, challenge: Challenge) -> dict[int, Decision]:
    """The latest answer to each point, by its index."""
    out: dict[int, Decision] = {}
    for d in record.items(Decision):
        if d.stop == STOP and d.subject.startswith(f"{challenge.id}#"):  # type: ignore[attr-defined]
            out[int(d.subject.rsplit("#", 1)[1])] = d  # type: ignore[attr-defined,assignment]
    return out


def kept(
    record: StudyRecord, points: Iterable[ChallengePoint], data: DataView | None
) -> tuple[list[ChallengePoint], list[str]]:
    """The points code keeps, and why each other one is set aside: a point stands on ids of the
    record (or of the context the reviewer read); a reference code cannot find is dropped from
    it, and a point left with none is set aside."""
    known = independent.known_ids(record, None, data)
    out: list[ChallengePoint] = []
    aside: list[str] = []
    for p in points:
        evidence = [e for e in p.evidence if e in known or independent.CONTEXT_REF.fullmatch(e)]
        if not evidence:
            aside.append(f"{p.text[:200]}: it cites nothing on the record ({p.evidence})")
            continue
        out.append(p.model_copy(update={"evidence": evidence}))
    return out, aside


def snapshot(record: StudyRecord, data: DataView | None) -> dict[str, Any]:
    """What the reviewer reads of the work: the purpose, the questions (the chosen one marked),
    the leads of the data handoff with what was noted of each, the candidates and the current
    hypotheses with their test plans."""
    from logos_question.phases import latest as current

    questions = current(list(record.items(Question)))
    purpose = [p for p in record.items(Purpose)]
    noted = {
        d.subject: d.reason  # type: ignore[attr-defined]
        for d in record.items(Decision)
        if d.stop == data_view.LEAD  # type: ignore[attr-defined]
    }
    titles = {c.id: c.title for c in cards.current(record) if c.included}
    return {
        # what the researcher settled in their own words: a reviewer weighs it, never reopens it
        "researcher_settled": [
            {"stop": d.stop, "on": d.subject, "choice": d.choice, "why": d.reason}  # type: ignore[attr-defined]
            for d in record.items(Decision)
            if d.known and not d.by.startswith("agent")  # type: ignore[attr-defined]
        ],
        "purpose": purpose[-1].model_dump(mode="json") if purpose else None,
        "questions": [q.model_dump(mode="json") for q in questions],
        "leads": [
            {"id": k, "what": v, "not_pursued_because": noted.get(k)}
            for k, v in data_view.leads(record).items()
        ],
        "candidates": hypothesis_candidates.view(record),
        "literature": [
            {"id": f.id, "study": titles.get(f.card, f.card), "claim": f.claim,
             "direction": f.direction, "effect": f.effect, "population": f.population,
             "read": f.evidence_depth}
            for f in record.items(EvidenceFinding)
            if f.card in titles
        ],  # fmt: skip
        "hypotheses": [h.model_dump(mode="json") for h in proposals.hypotheses(record)],
        # what this study computed itself on the exploration rows, read whole by id
        "pilots": [
            {"id": r.id, "ended": r.execution_status, "code": r.command[:400]}  # type: ignore[attr-defined]
            for r in record.items(Run)
        ],
        "data_constraints": list(data.constraints) if data is not None else [],
        "settled": data_view.settled(record, data) if data is not None else [],
    }


def subjects(record: StudyRecord) -> list[str]:
    """What a challenge is on: the open questions, or the chosen one alone once it is chosen, with
    the current candidates and hypotheses of each."""
    main = _main(record)
    on = [main] if main else [q.id for q in proposals.questions(record)]
    drafts = [c["id"] for i in on for c in hypothesis_candidates.view(record, i) if c["current"]]
    return [*on, *drafts, *(h.id for h in proposals.hypotheses(record) if h.question in on)]


def check_of(record: StudyRecord, challenge: Challenge) -> ChallengeCheck | None:
    """The latest recheck of ``challenge``, if any."""
    found = [c for c in record.items(ChallengeCheck) if c.challenge == challenge.id]  # type: ignore[attr-defined]
    return found[-1] if found else None  # type: ignore[return-value]


def unresolved(record: StudyRecord, challenge: Challenge) -> dict[int, str]:
    """The points the reviewer's recheck of the current answers did not find resolved, by index,
    each with the reviewer's reason; a point it gave no verdict on is one. None when no reviewer
    independent of the work could recheck them."""
    found = check_of(record, challenge)
    if found is None or found.state != "done":
        return {}
    verdicts = {v.index: v for v in found.verdicts}
    return {
        i: verdicts[i].reason if i in verdicts else "the recheck gave no verdict on it"
        for i in sorted(map(int, found.answers))
        if i not in verdicts or not verdicts[i].resolved
    }


#: What a question, a hypothesis or a draft claims, and what would refute it.
_CLAIMS: dict[type, tuple[str, ...]] = {
    Question: rules.MEANING,
    Hypothesis: ("statement", "form", "prediction", "refuted_if", "columns", "sesoi", "test"),
    HypothesisCandidate: ("statement", "mechanism", "distinguishes", "columns"),
}


def _changed(record: StudyRecord, item_id: str) -> bool:
    """Whether an item was taken back, or a later version of it claims something else. A threat, a
    rival or a source added beside it repairs nothing by itself; a lead never changes."""
    gone = {d.subject for d in record.items(Decision)  # type: ignore[attr-defined]
            if d.stop in (rules.QUESTION_WITHDRAWN, framing.HYPOTHESIS_WITHDRAWN)}  # fmt: skip
    for kind, fields in _CLAIMS.items():
        held = {i.id: i for i in record.items(kind)}
        if item_id not in held:
            continue
        line = {item_id}
        for i in held.values():  # in the order they were made: a version follows its base
            if line & set(i.based_on):
                line.add(i.id)
        last = [i for i in held.values() if i.id in line][-1]
        return bool(line & gone) or any(
            getattr(last, f) != getattr(held[item_id], f) for f in fields
        )
    return False


def left_open(record: StudyRecord) -> list[str]:
    """The points of the latest challenge that still stand, each a limitation in the reviewer's
    words: no answer found it resolved, and what it is on means what it did (``_changed``)."""
    found = latest(record)
    if found is None or found.state != "done":
        return []
    done, still = answers(record, found), unresolved(record, found)
    return [
        f"Challenge point {i} on {p.on}, not resolved: {p.text}"
        + (f" (the recheck: {still[i]})" if i in still else "")
        for i, p in enumerate(found.points)
        if (i in still if i in done else not _changed(record, p.on))
    ]
