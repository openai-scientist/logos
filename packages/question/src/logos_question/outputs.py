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
from logos_question import framing, review, rules, sources
from logos_question.cards import current as current_cards
from logos_question.data_view import CARRY, DataView
from logos_question.objects import (
    Appraisal,
    CausalSketch,
    Critique,
    Decision,
    Gap,
    Handed,
    Hypothesis,
    LibraryExclusion,
    Protocol,
    Purpose,
    Question,
    QuestionInteraction,
    QuestionPhaseEntered,
    QuestionPhaseSummary,
    SourceCard,
    Stopped,
)


def decision_shown(d: Decision, record: StudyRecord, data: DataView | None) -> dict[str, Any]:
    """The old decision fields plus capture metadata; raw refs remain raw."""
    return {
        "stop": d.stop,
        "subject": d.subject,
        "choice": d.choice,
        "known": d.known,
        "by": d.by,
        "sources": d.sources,
        "id": d.id,
        "reason": d.reason,
        "phase": d.phase,
        "asked": d.asked,
        "options": [o.model_dump(mode="json") for o in d.options],
        "recommended": d.recommended,
        "explanation": d.explanation,
        "safe_default": d.safe_default,
        "response": d.response,
        "own_reason": d.own_reason,
        "followed_recommendation": d.followed_recommendation,
        "rejection_reasons": dict(d.rejection_reasons),
        "reviewed_question": d.reviewed_question,
        "reviewed_purpose": d.reviewed_purpose,
        "reviewed_sketch": d.reviewed_sketch,
        "sources_shown": sources.resolve(d.sources, record, data),
    }


def _decisions(record: StudyRecord, data: DataView | None, *stops: str) -> list[dict[str, Any]]:
    return [
        decision_shown(d, record, data)
        for d in record.items(Decision)
        if d.stop in stops
    ]


def _selection_decision(record: StudyRecord, question: Question) -> Decision | None:
    """The explicit selection on this version's ancestry, never another candidate's."""
    if not question.main or not question.chosen_by:
        return None
    parents = {q.id: q.based_on for q in record.items(Question)}
    decisions = {
        d.subject: d
        for d in record.items(Decision)
        if d.stop == "choose" and d.choice == "main" and d.known and d.by == question.chosen_by
    }
    todo, seen = [question.id], set()
    while todo:
        question_id = todo.pop(0)
        if question_id in seen:
            continue
        seen.add(question_id)
        selected = decisions.get(question_id)
        if selected is not None:
            return selected
        todo.extend(parents.get(question_id, []))
    return None


def _selection_reason(record: StudyRecord, question: Question) -> str | None:
    selected = _selection_decision(record, question)
    return None if selected is None else selected.own_reason or None


def _rejection_reason(
    record: StudyRecord, candidate: Question, selection: Decision | None
) -> str | None:
    """A user's explicit reason only while the candidate still means what they rejected."""
    if selection is None or candidate.main:
        return None
    questions = {q.id: q for q in record.items(Question)}
    todo, seen = [candidate.id], set()
    while todo:
        current = todo.pop(0)
        if current in seen:
            continue
        seen.add(current)
        if current in selection.rejection_reasons:
            before = questions.get(current)
            if before is not None and all(
                getattr(candidate, field) == getattr(before, field) for field in rules.MEANING
            ):
                return selection.rejection_reasons[current]
        todo.extend(questions[current].based_on if current in questions else [])
    return None


def _review_binding(record: StudyRecord, stop: str, subject: str) -> dict[str, str | None] | None:
    from logos_question import phases

    try:
        return phases.review_bindings(record, stop, subject)
    except ValueError:
        return None


def _base_output(record: StudyRecord, data: DataView | None, key: str) -> dict[str, Any]:
    """The phase result without its trail, also used verbatim in trail.output."""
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
                for d in _decisions(record, data, CARRY)
            ],
            "decisions": _decisions(
                record, data, phases.GOAL, phases.DOMAIN, phases.SENSITIVE, phases.ETHICS
            ),
        }
    if key == "question":
        main = [q for q in questions if q.main and q.chosen_by]
        selection = _selection_decision(record, main[0]) if len(main) == 1 else None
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
                    "main": q.main,
                    "chosen_by": q.chosen_by,
                    "selection_reason": _selection_reason(record, q),
                    "rejection_reason": _rejection_reason(record, q, selection),
                }
                for q in questions
            ],
            "rejection_reasons": {
                q.id: reason
                for q in questions
                if (reason := _rejection_reason(record, q, selection)) is not None
            },
        }
    if key == "literature":
        found = review.protocol(record)
        cards = current_cards(record)
        exclusions = list(record.items(LibraryExclusion))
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
                for c in cards
            ],
            "prisma": review.prisma(record),
            "library": {
                "files": review.library_files(record),
                "missing": review.library_missing(record),
                "screened": review.library_screened(record),
                "guided": review.library_protocol_ready(record),
                "excluded_unreadable": [x.model_dump(mode="json") for x in exclusions],
            },
            "protocol_sources_shown": {} if found is None else {
                line: sources.resolve(refs, record, data)
                for line, refs in found.library_sources.items()
            },
            "card_provenance": {
                c.id: {
                    "origin": "library" if c.file else "external",
                    "file": c.file,
                    "paper_id": c.paper_id,
                    "related_to_library": list(c.related_to_library),
                    "related_sources_shown": sources.resolve(
                        [f"card:{ref}" for ref in c.related_to_library], record, data
                    ),
                }
                for c in cards
            },
        }
    if key == "gaps":
        return {
            "gaps": [
                {
                    "id": g.id,
                    "kind": g.kind,
                    "text": g.text,
                    "cards": list(g.based_on),
                    "sources_shown": sources.resolve(
                        [f"card:{card_id}" for card_id in g.based_on], record, data
                    ),
                }
                for g in record.items(Gap)
            ],
            "decisions": _decisions(record, data, phases.GAP, phases.REFINE),
        }
    if key == "theory":
        return {"decisions": _decisions(record, data, phases.THEORY)}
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
                    "reviewed": phases.review_approved(record, phases.RIVALS, q.id),
                    "review_binding": _review_binding(record, phases.RIVALS, q.id),
                }
                for q in questions
                if q.threats or q.rivals
            ],
            "decisions": _decisions(record, data, phases.RIVALS),
        }
    if key == "hypotheses":
        return {
            "hypotheses": [
                {
                    "id": h.id,
                    "question": h.question,
                    "statement": h.statement,
                    "reasoning": list(h.reasoning),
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
        main = [q for q in questions if q.main and q.chosen_by]
        return {
            "purpose_fit": phases.purpose_fit(record),
            "purpose_fit_binding": (
                _review_binding(record, phases.PURPOSE_FIT, main[0].id)
                if len(main) == 1 else None
            ),
            "main": [{"id": q.id, "text": q.text} for q in questions if q.main and q.chosen_by],
            "stopped": None if stop is None else stop.why,
            "handed": phases.handed_of(record) is not None,
        }
    raise ValueError(f"no phase {key!r}")


def _refs(item: Any, record: StudyRecord) -> list[str]:
    if isinstance(item, (Decision, QuestionInteraction, Question)):
        if isinstance(item, Question):
            threats = [ref for refs in item.threat_sources.values() for ref in refs]
            return list(dict.fromkeys([*item.sources, *threats]))
        return list(item.sources)
    if isinstance(item, Gap):
        return [f"card:{card_id}" for card_id in item.based_on]
    if isinstance(item, Appraisal):
        return [f"card:{item.card}"]
    if isinstance(item, Hypothesis):
        grounds = [*item.grounds, *(item.chain.theory_grounds if item.chain else [])]
        return [f"card:{card_id}" for card_id in grounds]
    if isinstance(item, CausalSketch):
        return [f"card:{edge.source}" for edge in item.edges if edge.source]
    if isinstance(item, (Handed, Critique)):
        ids = [item.question] if isinstance(item, Handed) else item.on
        questions = {q.id: q for q in record.items(Question)}
        hypotheses = {h.id: h for h in record.items(Hypothesis)}
        return list(dict.fromkeys(
            ref
            for object_id in ids
            for ref in (
                _refs(questions[object_id], record) if object_id in questions else
                _refs(hypotheses[object_id], record) if object_id in hypotheses else []
            )
        ))
    if isinstance(item, Purpose):
        return ["purpose"]
    return []


def _proposal(item: Any, record: StudyRecord, data: DataView | None) -> dict[str, Any]:
    by = None if isinstance(item, Decision) else (
        getattr(item, "proposed_by", None) or getattr(item, "by", None)
    )
    if isinstance(item, (Question, SourceCard, Hypothesis)) and item.based_on:
        by = None  # a revision retains the original author without recording its writer
    return {
        "kind": type(item).__name__.lower(),
        "id": item.id,
        "by": by,
        "data": item.model_dump(mode="json", exclude={"id"}),
        "sources": sources.resolve(_refs(item, record), record, data),
    }


_PROPOSED: dict[str, tuple[type[Any], ...]] = {
    "frame": (Purpose,),
    "question": (Question,),
    "literature": (Protocol, SourceCard, Appraisal),
    "gaps": (Gap,),
    "theory": (),
    "threats": (CausalSketch,),
    "hypotheses": (Hypothesis,),
    "check": (Critique,),
    "handoff": (Stopped, Handed),
}


def _action(
    item: Any, phase: str, record: StudyRecord, data: DataView | None
) -> dict[str, Any]:
    if isinstance(item, QuestionPhaseEntered):
        kind, response, final = "phase_change", None, True
    elif isinstance(item, QuestionInteraction):
        kind, response, final = "interaction", item.response, False
    elif isinstance(item, Decision):
        kind = "selection" if item.stop == "choose" else "decision"
        response, final = item.response, True
    else:
        kind, response, final = type(item).__name__.lower(), None, True
    by = getattr(item, "by", None) or getattr(item, "confirmed_by", None)
    if by is None:
        by = getattr(item, "proposed_by", None)
    return {
        "kind": kind,
        "id": item.id,
        "by": by,
        "phase": phase,
        "response": response,
        "final": final,
        "data": (
            {
                **item.model_dump(mode="json", exclude={"id"}),
                "sources_shown": sources.resolve(item.sources, record, data),
            }
            if isinstance(item, Decision)
            else item.model_dump(mode="json", exclude={"id"})
        ),
    }


def _trail(
    record: StudyRecord, data: DataView | None, key: str, base: dict[str, Any]
) -> dict[str, Any]:
    proposed: list[dict[str, Any]] = []
    user_did: list[dict[str, Any]] = []
    timeline_phase: str | None = None
    prompt_keys = {
        interaction.call_key
        for interaction in record.items(QuestionInteraction)
        if interaction.state == "asked"
    }
    if key == "frame":
        for decision in record.items(Decision):
            if decision.stop == CARRY:
                ref = f"pattern:{decision.subject}"
                proposed.append({
                    "kind": "carried_finding", "id": decision.id, "by": decision.by,
                    "data": {"subject": decision.subject, "choice": decision.choice},
                    "sources": sources.resolve([ref], record, data),
                })
    if key == "theory":
        for hypothesis in record.items(Hypothesis):
            if hypothesis.chain is not None:
                proposed.append({
                    "kind": "theory_chain", "id": hypothesis.id, "by": hypothesis.proposed_by,
                    "data": hypothesis.chain.model_dump(mode="json"),
                    "sources": sources.resolve(
                        [f"card:{ref}" for ref in hypothesis.chain.theory_grounds], record, data
                    ),
                })
    for item in record.items():
        if isinstance(item, QuestionPhaseEntered):
            if item.from_phase == key and item.by and not item.by.startswith("agent:"):
                user_did.append(_action(item, key, record, data))
            timeline_phase = item.phase
            continue
        if isinstance(item, QuestionInteraction):
            if item.phase == key:
                if item.state == "asked":
                    proposed.append(_proposal(item, record, data))
                elif item.by and not item.by.startswith("agent:"):
                    user_did.append(_action(item, key, record, data))
            continue
        if isinstance(item, Decision):
            if item.phase == key:
                if item.asked and (not item.call_key or item.call_key not in prompt_keys):
                    proposed.append(_proposal(item, record, data))
                if item.by and not item.by.startswith("agent:"):
                    user_did.append(_action(item, key, record, data))
            continue
        if isinstance(item, _PROPOSED[key]):
            proposed.append(_proposal(item, record, data))
            if key == "check" and isinstance(item, Critique):
                for index, objection in enumerate(item.objections):
                    subject = next(
                        (obj for obj in record.items() if obj.id == objection.subject), None
                    )
                    proposed.append({
                        "kind": "objection", "id": f"{item.id}:{index}", "by": None,
                        "data": objection.model_dump(mode="json"),
                        "sources": sources.resolve(
                            [] if subject is None else _refs(subject, record), record, data
                        ),
                    })
        if key == "threats" and isinstance(item, Question) and (item.threats or item.rivals):
            threat = _proposal(item, record, data)
            threat_refs = [ref for refs in item.threat_sources.values() for ref in refs]
            threat["sources"] = sources.resolve(list(dict.fromkeys(threat_refs)), record, data)
            proposed.append(threat)
        if key == "handoff" and isinstance(item, Question) and item.main and item.chosen_by:
            proposed.append(_proposal(item, record, data))
        if timeline_phase != key:
            continue
        actor = getattr(item, "by", None) or getattr(item, "confirmed_by", None)
        if actor is None:
            actor = getattr(item, "proposed_by", None)
        if isinstance(item, (Question, SourceCard, Hypothesis)) and item.based_on:
            continue  # these revisions retain the original author, not the revision's writer
        if actor and not actor.startswith("agent:") and isinstance(
            item,
            (Purpose, Question, Protocol, SourceCard, Appraisal, Gap, CausalSketch,
             Hypothesis, Stopped, Handed),
        ):
            user_did.append(_action(item, key, record, data))
    return {"proposed": proposed, "user_did": user_did, "output": base}


def output(record: StudyRecord, data: DataView | None, key: str) -> dict[str, Any]:
    """What phase ``key`` produced, with recorded proposals and actions."""
    base = _base_output(record, data, key)
    return {**base, "trail": _trail(record, data, key, base)}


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
