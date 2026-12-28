"""What the first reading of the review reads: the open questions, while they are easy to change,
with what is drafted of their answers and the leads of the data handoff. Its points are points of
the one review (``phases.readings``)."""

from __future__ import annotations

from typing import Any

from logos_data.objects import Run
from logos_data.record import StudyRecord
from logos_question import cards, data_view, hypothesis_candidates, proposals
from logos_question.data_view import DataView
from logos_question.objects import Decision, EvidenceFinding, Purpose, Question


def _main(record: StudyRecord) -> str | None:
    from logos_question.phases import latest as current

    main = [q.id for q in current(list(record.items(Question))) if q.main and q.chosen_by]  # type: ignore[attr-defined]
    return main[-1] if main else None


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
