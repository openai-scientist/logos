"""What each phase produces, read from the record, so the researcher sees the result of a phase
while it runs and when it ends, not only at the handoff.

Every item is what the record holds, never an agent's words about it; a question shows the
sources it rests on (``sources.resolve``). When the researcher goes back to rework a phase, the
phases after it that were built on the old result are to be read again (``to_review``) until each
is left again with its new result.
"""

from __future__ import annotations

from typing import Any

from logos_data.record import StudyRecord
from logos_question import framing, review, sources
from logos_question.cards import current as current_cards
from logos_question.data_view import CARRY, DataView
from logos_question.objects import Decision, Gap, QuestionPhaseEntered, QuestionPhaseSummary


def _decisions(record: StudyRecord, *stops: str) -> list[dict[str, Any]]:
    return [
        {
            "stop": d.stop,
            "subject": d.subject,
            "choice": d.choice,
            "known": d.known,
            "by": d.by,
            "sources": d.sources,
        }  # type: ignore[attr-defined]
        for d in record.items(Decision)
        if d.stop in stops  # type: ignore[attr-defined]
    ]


def output(record: StudyRecord, data: DataView | None, key: str) -> dict[str, Any]:
    """What phase ``key`` has produced so far."""
    from logos_question import phases  # phases records this output when a phase is left

    questions = phases.latest(list(record.items(phases.Question)))
    hypotheses = phases.current_hypotheses(record)
    if key == "frame":
        purpose = framing.purpose(record)
        return {
            "purpose": None if purpose is None else purpose.model_dump(mode="json"),
            "domain": None if data is None else data.domain,
            "carried": [
                sources.resolve_one(f"pattern:{d['subject']}", record, data)
                or {"ref": f"pattern:{d['subject']}", "missing": True}
                for d in _decisions(record, CARRY)
            ],
            "decisions": _decisions(
                record, phases.GOAL, phases.DOMAIN, phases.SENSITIVE, phases.ETHICS
            ),
        }
    if key == "question":
        return {
            "questions": [
                {
                    "id": q.id,
                    "text": q.text,
                    "family": q.family,
                    "ceiling": q.ceiling,
                    "why_it_matters": q.why_it_matters,
                    "proposed_by": q.proposed_by,
                    "sources": sources.resolve(q.sources, record, data),
                }
                for q in questions
            ]
        }
    if key == "literature":
        found = review.protocol(record)
        return {
            "protocol": None if found is None else found.model_dump(mode="json"),
            "cards": [
                {
                    "id": c.id,
                    "title": c.title,
                    "doi": c.doi,
                    "included": c.included,
                    "quote": c.quote,
                    "quote_checked": c.quote_checked,
                    "reason": c.reason,
                }
                for c in current_cards(record)
            ],
            "prisma": review.prisma(record),
        }
    if key == "gaps":
        return {
            "gaps": [
                {"id": g.id, "kind": g.kind, "text": g.text, "cards": list(g.based_on)}  # type: ignore[attr-defined]
                for g in record.items(Gap)
            ],
            "decisions": _decisions(record, phases.GAP, phases.REFINE),
        }
    if key == "theory":
        return {"decisions": _decisions(record, phases.THEORY)}
    if key == "threats":
        return {
            "questions": [
                {
                    "id": q.id,
                    "text": q.text,
                    "threats": [
                        {
                            "text": t,
                            "rival": t in q.rivals,
                            "sources": sources.resolve(q.threat_sources.get(t, []), record, data),
                        }
                        for t in [*q.threats, *q.rivals]
                    ],
                }
                for q in questions
                if q.threats or q.rivals
            ],
            "decisions": _decisions(record, phases.RIVALS),
        }
    if key == "hypotheses":
        return {
            "hypotheses": [
                {
                    "id": h.id,
                    "question": h.question,
                    "statement": h.statement,
                    "refuted_if": h.refuted_if,
                    "look": h.look,
                    "theory": None if h.chain is None else h.chain.theory,
                    "sources": sources.resolve(
                        [
                            f"card:{c}"
                            for c in [*h.grounds, *(h.chain.theory_grounds if h.chain else [])]
                        ],
                        record,
                        data,
                    ),
                }
                for h in hypotheses
            ]
        }
    if key == "check":
        critique = phases.critique_of(record)
        return {
            "critique": phases.critique_state(record),
            "objections": [] if critique is None else [o.model_dump() for o in critique.objections],
        }
    if key == "handoff":
        stop = phases.stopped_of(record)
        return {
            "main": [{"id": q.id, "text": q.text} for q in questions if q.main and q.chosen_by],
            "stopped": None if stop is None else stop.why,
            "handed": phases.handed_of(record) is not None,
        }
    raise ValueError(f"no phase {key!r}")


def to_review(record: StudyRecord) -> list[str]:
    """The phases to read again: after going back from phase F to phase X, every phase after X up
    to F was built on the result being reworked, until it is left again with a new summary."""
    from logos_question.phases import PHASES

    keys = [k for k, _ in PHASES]
    marked: set[str] = set()
    for item in record.items():
        if isinstance(item, QuestionPhaseEntered) and item.from_phase is not None:
            start, end = keys.index(item.phase), keys.index(item.from_phase)
            if start < end:
                marked |= set(keys[start + 1 : end + 1])
        elif isinstance(item, QuestionPhaseSummary):
            marked.discard(item.phase)
    return [k for k in keys if k in marked]
