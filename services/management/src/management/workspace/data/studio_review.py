"""Read-only, evidence-linked summary of the Data Studio review and handoff."""

from typing import Any

from logos_data.objects import PhaseEntered, PhaseSummary, Verification

from management.workspace.data import service


def _counts(items: list[dict[str, Any]]) -> dict[str, int]:
    passed = sum(item["status"] == "passed" for item in items)
    blocked = sum(item["status"] == "blocked" for item in items)
    unavailable = len(items) - passed - blocked
    return {
        "total": len(items),
        "available": passed + blocked,
        "passed": passed,
        "blocked": blocked,
        "unavailable": unavailable,
    }


def _status(value: Any) -> str:
    return "passed" if value is True else "blocked" if value is False else "unavailable"


def _excerpt(value: Any, limit: int = 200) -> str | None:
    """Bound display text without inferring facts from the recorded text."""
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if not text:
        return None
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def review_summary(record: Any, critique: dict[str, Any] | None, published: bool) -> dict[str, Any]:
    """Summarize recorded facts only; no verification, model call or persistence is performed.

    Counts distinguish readiness conditions from recorded verification checks. An absent check
    has an unknown total, rather than inventing checks that may differ between versions.
    """
    review = critique or {}
    progress_critique = (
        {**review, "state": review.get("state"), "limitations": review.get("limitations") or []}
        if review
        else None
    )
    progress = service.progress(record, published, progress_critique)
    readiness = progress.get("readiness") or {}
    checks = []
    tiers = []
    for level in readiness.get("levels") or []:
        tier_checks = [
            {
                "name": c.get("name"),
                "tier": level.get("level"),
                "status": _status(c.get("holds")),
                "why": c.get("why"),
            }
            for c in level.get("conditions") or []
        ]
        checks.extend(tier_checks)
        tiers.append(
            {
                "level": level.get("level"),
                "reached": level.get("reached"),
                "counts": _counts(tier_checks),
                "checks": tier_checks,
            }
        )

    version = progress.get("clean_version")
    verifications = (
        [v for v in record.items(Verification) if v.clean_version == version] if version else []
    )
    verification = verifications[-1] if verifications else None
    code_checks = (
        [
            {
                "name": c.get("name"),
                "status": _status(c.get("holds")),
                "why": c.get("why") or c.get("reason") or c.get("error"),
            }
            for c in verification.conditions
        ]
        if verification
        else []
    )
    code = {
        "available": verification is not None,
        "verification_id": str(verification.id) if verification else None,
        "counts": _counts(code_checks) if verification else None,
        "checks": code_checks,
    }

    entries = [e for e in record.items(PhaseEntered) if e.plan == "data"]
    summaries = [s for s in record.items(PhaseSummary) if s.plan == "data"]
    rows = service.phase_rows(record, published, review.get("state"), as_published=True)
    phase_blockers = [
        {
            "phase": phase,
            "name": key,
            "state": criterion.state,
            "why": criterion.why,
            "evidence": dict(criterion.evidence),
        }
        for phase, row in rows.items()
        for key, criterion in row.criteria.items()
        if criterion.state not in ("pass", "na")
    ]
    report = review.get("critique") or {}
    disagreements = []
    for index, item in enumerate(report.get("disagreements") or []):
        decision = item.get("resolved")
        decision = decision if isinstance(decision, dict) else None
        disagreements.append(
            {
                "index": index,
                "kind": item.get("kind"),
                "objection": item.get("text"),
                "status": item.get("status"),
                "reason": item.get("reason"),
                "severity": item.get("severity"),
                "critic_evidence": item.get("critic_evidence"),
                "assistant_evidence": item.get("assistant_evidence"),
                "decision": item.get("resolved"),
                "display": {
                    "objection": _excerpt(item.get("text")),
                    "decision_choice": decision.get("choice") if decision else None,
                    "decision_reason": _excerpt(decision.get("reason")) if decision else None,
                    "raw_index": index,
                },
                "clear_when": item.get("clear_when"),
                "blocking_purposes": item.get("blocking_purposes") or [],
            }
        )
    limitations = [
        {"source": "verification", "detail": limit}
        for limit in ((progress.get("verification") or {}).get("limitations") or [])
    ]
    limitations += [
        {"source": "critique", "detail": limit}
        for limit in progress.get("critique_limitations") or []
    ]
    scoped = readiness.get("scoped") or []
    return {
        "workflow": {
            "current_phase": entries[-1].phase if entries else None,
            "summarized_phases": list(dict.fromkeys(s.phase for s in summaries)),
            "history_available": bool(entries or summaries),
        },
        "publication": {"published": published},
        "readiness": {
            "level": readiness.get("level"),
            "assessed": bool(checks),
            "counts": _counts(checks),
            "tiers": tiers,
            "scoped": scoped,
        },
        "verification": code,
        "blockers": {
            "readiness": [c for c in checks if c["status"] == "blocked"],
            "phases": phase_blockers,
        },
        "limitations": {
            "total": len(limitations),
            "items": limitations,
            "scoped_total": len(scoped),
        },
        "critique": {
            "state": review.get("state"),
            "object_id": review.get("object_id"),
            "version": review.get("version"),
            "dataset_version": review.get("dataset_version"),
            "total": len(disagreements),
            "disagreements": disagreements,
        },
        "safeguards": {
            "constraints": progress.get("constraints") or [],
            "note": (
                "Publication and workflow progress do not establish readiness; downstream "
                "stages must enforce the recorded constraints and claim limits."
            ),
        },
        "provenance": {"clean_version": version, "verification_id": code["verification_id"]},
    }
