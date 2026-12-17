"""The independent challenge, by a reviewer on another model, in two stages. Before the researcher
chooses the main question (``questions``), it reads the open questions and the leads of the data
handoff, points out a stronger lead, a question these rows cannot answer or one whose answer
changes no decision, and scores each question; its points and scores stand beside the choice, and
no answer is owed. Once the question is chosen (``hypotheses``), it reads the candidates and the
hypotheses, and points out a stronger lead, a missing rival, a test that cannot run as specified,
or evidence used beyond what it shows; a question challenged before it was chosen is not reopened
here. Code keeps what it can check (each point rests on ids of
the record; one that cites none is set aside with why), and the assistant answers every point: it
accepts it and changes the work, or rejects it with the evidence. Code checks that an answer is on
its point: it cites what the point rests on, and an acceptance cites the work changed since the
challenge. Once every point is answered, the reviewer rereads each answer against the work as it
now stands (``ChallengeCheck``); a point it does not find resolved is a limit of the handoff."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from logos_data.objects import Run
from logos_data.record import StudyRecord
from logos_question import data_view, hypothesis_candidates, independent, proposals
from logos_question.data_view import DataView
from logos_question.objects import (
    Challenge,
    ChallengeCheck,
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


def latest(record: StudyRecord, stage: str = "hypotheses") -> Challenge | None:
    found = [c for c in record.items(Challenge) if c.stage == stage]  # type: ignore[attr-defined]
    return found[-1] if found else None  # type: ignore[return-value]


def stage_of(record: StudyRecord) -> str:
    """``questions`` until the researcher chose the main question, ``hypotheses`` after."""
    return "hypotheses" if _main(record) else "questions"


def _main(record: StudyRecord) -> str | None:
    from logos_question.phases import latest as current

    main = [q.id for q in current(list(record.items(Question))) if q.main and q.chosen_by]  # type: ignore[attr-defined]
    return main[-1] if main else None


def settled(record: StudyRecord) -> bool:
    """Whether the questions faced a challenge before the researcher chose one: the chosen
    question is then not reopened by the challenge of its hypotheses."""
    found = latest(record, "questions")
    return found is not None and found.state == "done"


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
    it, and a point left with none is set aside. Once the researcher chose a question challenged
    before the choice, a point on a question is set aside: the final review reads it."""
    known = independent.known_ids(record, None, data)
    closed = stage_of(record) == "hypotheses" and settled(record)
    out: list[ChallengePoint] = []
    aside: list[str] = []
    for p in points:
        if closed and p.on.startswith("question"):
            aside.append(f"{p.text[:200]}: the question was challenged before the researcher "
                         "chose it; the final review reads it")  # fmt: skip
            continue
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
        # what this study computed itself on the exploration rows, read whole by id
        "pilots": [
            {"id": r.id, "ended": r.execution_status, "code": r.command[:400]}  # type: ignore[attr-defined]
            for r in record.items(Run)
        ],
        "data_constraints": list(data.constraints) if data is not None else [],
        "settled": data_view.settled(record, data) if data is not None else [],
    }


def scored(
    record: StudyRecord, scores: Iterable[Score], data: DataView | None
) -> tuple[list[Score], list[str]]:
    """The scores code keeps: one per subject of the challenge (the latest given), each citing
    ids of the record; and why each other one is set aside."""
    known = independent.known_ids(record, None, data)
    on = set(subjects(record))
    out: dict[str, Score] = {}
    aside: list[str] = []
    for s in scores:
        evidence = [e for e in s.evidence if e in known or independent.CONTEXT_REF.fullmatch(e)]
        if s.on not in on:
            aside.append(f"a score on {s.on}: not one of what the challenge is on")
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
    """What a challenge is on. Before the choice: every open question. After: the chosen
    question (unless it was challenged before the choice), its current candidates and its
    current hypotheses; the other directions travel with the handoff, they are not fixed here."""
    main = _main(record)
    if main is None:
        return [q.id for q in proposals.questions(record)]
    candidates = [c["id"] for c in hypothesis_candidates.view(record, main) if c["current"]]
    mine = [h.id for h in proposals.hypotheses(record) if h.question == main]
    return [*([] if settled(record) else [main]), *candidates, *mine]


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
    ids = [e.strip() for e in evidence if e.strip()]
    if not reason.strip() or not ids:
        raise ValueError("say what the recheck found (reason) and cite the ids it read (evidence)")
    point = found.points[index]
    rests_on = [point.on, *point.evidence]
    if not set(ids) & set(rests_on):
        raise ValueError(
            f"point {index} is on {point.on} and rests on {point.evidence}: cite in evidence what "
            "you reread of it, so the answer is on this point"
        )
    if verdict == "accepted" and not set(ids) & changed_since(record, found):
        raise ValueError(
            f"an accepted point cites the work changed for it since the challenge (the new "
            f"version of {point.on}, a rival added, a decision recorded): none of {ids} is newer"
        )
    return record.append(  # type: ignore[return-value]
        Decision(
            stop=STOP,
            subject=subject(found, index),
            choice=verdict,
            reason=f"{reason.strip()} [{', '.join(ids)}]",
            by=by,
            based_on=[found.id, *ids],
        )  # fmt: skip
    )


def changed_since(record: StudyRecord, challenge: Challenge) -> set[str]:
    """The ids of the work recorded after ``challenge``: what an acceptance can have changed."""
    items = list(record.items())
    at = next(i for i, item in enumerate(items) if item.id == challenge.id)
    return {item.id for item in items[at + 1 :] if not isinstance(item, ChallengeCheck)}


def check_of(record: StudyRecord, challenge: Challenge) -> ChallengeCheck | None:
    """The latest recheck of ``challenge``, if any."""
    found = [c for c in record.items(ChallengeCheck) if c.challenge == challenge.id]  # type: ignore[attr-defined]
    return found[-1] if found else None  # type: ignore[return-value]


def answered_now(record: StudyRecord, challenge: Challenge) -> dict[str, str]:
    """The decision answering each point now, by index (as text: a record's keys)."""
    return {str(i): d.id for i, d in answers(record, challenge).items()}


def recheck_due(record: StudyRecord, challenge: Challenge) -> bool:
    """Whether the answers wait for the reviewer's recheck: none ran, or an answer changed
    since; a recheck that failed is asked again."""
    found = check_of(record, challenge)
    return (
        found is None or found.state == "failed" or found.answers != answered_now(record, challenge)
    )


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
        for i in range(len(challenge.points))
        if i not in verdicts or not verdicts[i].resolved
    }


def left_open(record: StudyRecord) -> list[str]:
    """The points of the latest challenge the recheck did not find resolved, each a limitation in
    the reviewer's words; with no independent recheck, every point accepted or rejected stands
    on the assistant's word alone."""
    found = latest(record)
    if found is None or found.state != "done" or not found.points:
        return []
    check = check_of(record, found)
    if check is None or check.state != "done":
        why = "no independent recheck" if check is None else check.state.replace("_", " ")
        if check is not None and check.reason:
            why += f": {check.reason}"
        return [f"The challenge's {len(found.points)} answered points were not rechecked ({why})"]
    return [
        f"Challenge point {i} on {found.points[i].on}, not resolved: {found.points[i].text} "
        f"(the recheck: {why})"
        for i, why in unresolved(record, found).items()
    ]


def recheck_brief(
    record: StudyRecord, challenge: Challenge, data: DataView | None
) -> dict[str, Any]:
    """What the reviewer rereads: each point with the answer it got, and the work as it now
    stands."""
    done = answers(record, challenge)
    return {
        "points": [
            {
                "index": i,
                **p.model_dump(mode="json"),
                "answer": None
                if (d := done.get(i)) is None
                else {"verdict": d.choice, "reason": d.reason, "cites": d.based_on[1:]},  # type: ignore[attr-defined]
            }
            for i, p in enumerate(challenge.points)
        ],
        "work_now": snapshot(record, data),
    }


def checked(
    record: StudyRecord, challenge: Challenge, verdicts: Iterable[Any], data: DataView | None
) -> tuple[list[Any], list[str]]:
    """The verdicts code keeps: one per point (the latest given), each on a point of
    ``challenge``; and why each other one is set aside."""
    out: dict[int, Any] = {}
    aside: list[str] = []
    for v in verdicts:
        if not 0 <= v.index < len(challenge.points):
            aside.append(
                f"a verdict on point {v.index}: the challenge holds {len(challenge.points)}"
            )
        else:
            out[v.index] = v
    return [out[i] for i in sorted(out)], aside
