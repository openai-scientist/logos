"""The independent challenge of the hypothesis phase, before the hypotheses are fixed: a reviewer on
another model reads the chosen question, the leads of the data handoff, the candidates and the
hypotheses, and points out a stronger lead, a missing rival, a test that cannot run as specified,
or evidence used beyond what it shows. Code keeps what it can check (each point rests on ids of
the record; one that cites none is set aside with why), and the assistant answers every point: it
accepts it and changes the work, or rejects it with the evidence. A change made for a point does
not undo the challenge; the final critique, at the end, reviews the result."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from logos_data.record import StudyRecord
from logos_question import data_view, hypothesis_candidates, independent, proposals
from logos_question.data_view import DataView
from logos_question.objects import (
    Challenge,
    ChallengePoint,
    Decision,
    Purpose,
    Question,
    Score,
)

#: The stop where the assistant answers a point of the challenge (``subject``: ``<id>#<n>``).
STOP = "challenge"
#: How a point is answered.
ANSWERS = ("accepted", "rejected")


def latest(record: StudyRecord) -> Challenge | None:
    found = list(record.items(Challenge))
    return found[-1] if found else None  # type: ignore[return-value]


def subject(challenge: Challenge, index: int) -> str:
    return f"{challenge.id}#{index}"


def answers(record: StudyRecord, challenge: Challenge) -> dict[int, Decision]:
    """The latest answer to each point, by its index."""
    out: dict[int, Decision] = {}
    for d in record.items(Decision):
        if d.stop == STOP and d.subject.startswith(f"{challenge.id}#"):  # type: ignore[attr-defined]
            out[int(d.subject.rsplit("#", 1)[1])] = d  # type: ignore[attr-defined,assignment]
    return out


def unanswered(record: StudyRecord, challenge: Challenge) -> list[int]:
    done = answers(record, challenge)
    return [i for i in range(len(challenge.points)) if i not in done]


def kept(
    record: StudyRecord, points: Iterable[ChallengePoint], data: DataView | None
) -> tuple[list[ChallengePoint], list[str]]:
    """The points code keeps, and why each other one is set aside: a point stands on ids of the
    record (or of the context the reviewer read); a reference code cannot find is dropped from
    it, and a point left with none is set aside."""
    known = independent._known(record, None, data)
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
    return {
        "purpose": purpose[-1].model_dump(mode="json") if purpose else None,
        "questions": [q.model_dump(mode="json") for q in questions],
        "leads": [
            {"id": k, "what": v, "not_pursued_because": noted.get(k)}
            for k, v in data_view.leads(record).items()
        ],
        "candidates": hypothesis_candidates.view(record),
        "hypotheses": [h.model_dump(mode="json") for h in proposals.hypotheses(record)],
        "data_constraints": list(data.constraints) if data is not None else [],
    }


def scored(
    record: StudyRecord, scores: Iterable[Score], data: DataView | None
) -> tuple[list[Score], list[str]]:
    """The scores code keeps: one per subject of the challenge (the latest given), each citing
    ids of the record; and why each other one is set aside."""
    known = independent._known(record, None, data)
    on = set(subjects(record))
    out: dict[str, Score] = {}
    aside: list[str] = []
    for s in scores:
        evidence = [e for e in s.evidence if e in known or independent.CONTEXT_REF.fullmatch(e)]
        if s.on not in on:
            aside.append(f"a score on {s.on}: not a current candidate or hypothesis")
        elif not evidence:
            aside.append(f"a score on {s.on}: it cites nothing on the record ({s.evidence})")
        else:
            out[s.on] = s.model_copy(update={"evidence": evidence})
    return list(out.values()), aside


def unscored(record: StudyRecord, challenge: Challenge) -> list[str]:
    """The candidates and hypotheses the challenge was on that it gave no score."""
    done = {s.on for s in challenge.scores}
    mine = set(subjects(record))
    return [i for i in challenge.on if i in mine and i not in done and not i.startswith("question")]


def score_of(record: StudyRecord, item_id: str) -> Score | None:
    found = latest(record)
    if found is None:
        return None
    return next((s for s in found.scores if s.on == item_id), None)


def subjects(record: StudyRecord) -> list[str]:
    """What a challenge is on: the chosen main question, the current candidates of the working
    question and the current hypotheses."""
    from logos_question.phases import latest as current

    main = [q.id for q in current(list(record.items(Question))) if q.main and q.chosen_by]  # type: ignore[attr-defined]
    candidates = [c["id"] for c in hypothesis_candidates.view(record) if c["current"]]
    return [*main[-1:], *candidates, *(h.id for h in proposals.hypotheses(record))]


def answer(
    record: StudyRecord, index: int, verdict: str, reason: str, evidence: list[str], by: str
) -> Decision:
    """The assistant's answer to one point of the latest challenge: ``accepted`` (the work was
    changed for it) or ``rejected`` (the recheck shows it does not hold), with what the recheck
    found and the ids it read."""
    found = latest(record)
    if found is None or found.state != "done":
        raise ValueError("no challenge with points to answer: ask for one first")
    if not 0 <= index < len(found.points):
        raise ValueError(f"the challenge holds points 0 to {len(found.points) - 1}")
    if verdict not in ANSWERS:
        raise ValueError(f"answer each point {' or '.join(ANSWERS)}")
    if not reason.strip() or not evidence:
        raise ValueError("say what the recheck found (reason) and cite the ids it read (evidence)")
    cited = ", ".join(e.strip() for e in evidence if e.strip())
    return record.append(  # type: ignore[return-value]
        Decision(
            stop=STOP,
            subject=subject(found, index),
            choice=verdict,
            reason=f"{reason.strip()} [{cited}]",
            by=by,
        )  # fmt: skip
    )
