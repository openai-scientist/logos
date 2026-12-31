"""Read-only review and handoff projection for the question workspace."""

from typing import Any

from logos_data.objects import PhaseEntered, PhaseSummary
from logos_question import ethics, handoff, phases
from logos_question.objects import Handed


def _short(value: str, limit: int = 2000) -> str:
    """One paragraph, cut only when it runs away: half an objection cannot be judged."""
    text = " ".join(value.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def review_summary(record: Any, data: Any) -> dict[str, Any]:
    """Project existing review, exit conditions and handoff state without changing the record."""
    rows = phases.rows(record, data, getattr(record, "studio_context", None))
    found = phases.critique_of(record)
    state = phases.critique_state(record)
    answers = phases.resolutions(record) if found else {}
    blockers = phases.open_blockers(record)
    objections = []
    # a point is known by its number over every reading the review is made of
    points = [(r, item) for r in phases.readings(record) for item in r.objections]
    for number, (reading, item) in enumerate(points):
        answer = answers.get(number)
        objections.append(
            {
                "id": f"{reading.id}#{number}",
                "number": number,
                "subject": item.subject,
                "check": item.check,
                "text": _short(item.text),
                "severity": item.severity,
                "blocking": item.blocking,
                "status": item.status,
                "evidence": item.evidence,
                "rejected_why": _short(item.rejected_why),
                "clear_when": _short(item.clear_when),
                "harm": _short(item.harm),
                "resolution": None
                if answer is None
                else {
                    "id": answer.id,
                    "version": answer.version,
                    "outcome": answer.outcome,
                    "why": _short(answer.why),
                    "by": answer.by,
                    "evidence": answer.evidence,
                    "needs": answer.needs,
                },
            }
        )
    exits = []
    for step, row in rows.items():
        checks = [
            {"name": name, "state": check.state, "why": check.why, "evidence": dict(check.evidence)}
            for name, check in row.criteria.items()
        ]
        exits.append(
            {
                "step": step,
                "applicable": row.applicable,
                "why_not": row.why_not,
                "checks": checks,
                "pending": [c for c in checks if c["state"] not in ("pass", "na")],
            }
        )
    entries = [x for x in record.items(PhaseEntered) if x.plan == "question"]
    summaries = [x for x in record.items(PhaseSummary) if x.plan == "question"]
    latest_handoffs = list(record.items(Handed))
    latest = latest_handoffs[-1] if latest_handoffs else None
    current = phases.handed_of(record)
    published = None
    if current is not None and latest is not None and current.id == latest.id:
        try:
            published = handoff.read_snapshot(current)
        except handoff.HandoffRefused:
            pass  # An unavailable or invalid snapshot cannot establish published readiness.
    ready = handoff.readiness(record, data)
    questions = phases.current_questions(record)
    chosen = [q for q in questions if q.main and q.chosen_by]
    return {
        "workflow": {
            "current_phase": entries[-1].phase if entries else None,
            "visited": list(dict.fromkeys(x.phase for x in entries)),
            "summarized": list(dict.fromkeys(x.phase for x in summaries)),
        },
        "critique": {
            "id": found.id if found else None,
            "version": found.version if found else None,
            "state": state,
            "recorded_state": found.state if found else None,
            "reason": found.reason if found else None,
            "model": found.model if found else None,
            "on": found.on if found else [],
            "basis_sha256": found.basis_sha256 if found else None,
            "objections": objections,
            "blockers": blockers,
        },
        "preflight": next(x for x in exits if x["step"] == "critique"),
        "exit_requirements": exits,
        "readiness": ready,
        "ethics": ethics.checklist(record, chosen or questions, data),
        "limitations": {"carried": phases.PLAN.carried(record), "readiness_notes": ready["notes"]},
        "handoff": {
            "current": current is not None,
            "latest": None
            if latest is None
            else {
                "id": latest.id,
                "version": latest.version,
                "question": latest.question,
                "document_sha256": latest.document_sha256,
                "document_available": latest.document is not None,
                "basis_sha256": latest.basis_sha256,
                "current": current is not None and current.id == latest.id,
                "published_readiness": published.get("readiness") if published else None,
                "published_critique_state": ((published or {}).get("critique") or {}).get("state"),
            },
        },
        "provenance": {
            "data_version": getattr(data, "version", None),
            "pin_status": getattr(record, "pin_status", None),
            "pin_reason": getattr(record, "pin_reason", None),
            "data_handoff": (
                record.data_handoff.model_dump(mode="json")
                if getattr(record, "data_handoff", None)
                else None
            ),
        },
    }
