"""Read-only projections for the question studio."""

from logos_data.statements import known_of
from logos_question import design_input, framing, phases, proposals


def _detail(record, item):
    return {
        "id": item.id,
        "version": item.version,
        "object_id": record.object_ids.get(item.id),
    }


def _title(text):
    text = " ".join(text.split())
    return text if len(text) <= 100 else text[:97].rstrip() + "..."


#: An answer that says yes to the subject the agent guessed, and names none of its own.
_BARE_YES = {"yes", "yes, confirmed", "confirmed", "confirm", "correct", "ok", "okay"}


def shown_domain(record, data):
    """The subject of the study as screens show it. A researcher who answers "Yes" to the agent's
    guess has confirmed the guess, so the guess of the data stage is shown, not the word "Yes"."""
    domain = data.domain
    if domain and domain.strip().strip(".!").casefold() in _BARE_YES:
        facts = getattr(record, "facts", None) or {}
        return (facts.get("context") or {}).get("domain")
    return domain


def context_summary(record, data):
    intake = phases.intake_of(record)
    purpose = framing.purpose(record)
    chosen = next((q for q in proposals.questions(record) if q.main and q.chosen_by), None)
    domain = shown_domain(record, data)
    if domain and domain.strip().casefold() in {
        "unknown",
        "unsure",
        "i don't know",
        "not sure",
        "i inferred it or am unsure",
    }:
        domain = None
    return {
        "objective": intake.problem if intake and intake.problem else None,
        "objective_display": _title(intake.problem) if intake and intake.problem else None,
        "scope": intake.scope if intake and intake.scope else None,
        "intake_detail": _detail(record, intake) if intake else None,
        "purpose": purpose.model_dump(mode="json") if purpose else None,
        "purpose_detail": _detail(record, purpose) if purpose else None,
        "domain": domain,
        "domain_known": data.domain_known if domain else False,
        "domain_certainty": data.certainty,
        "data": {
            "version": data.version,
            "readiness": data.readiness,
            "roles": data.roles,
            "constraints": list(data.constraints),
            "pin_status": record.pin_status,
            "pin_reason": record.pin_reason,
            "rows": data.rows,
            "holdout": {
                "rows": data.confirmation_rows,
                "late_seal": data.late_seal,
                "rows_seen": data.rows_seen,
                "seal": dict(data.seal) if data.seal else None,
            },
        },
        "claim_ceiling": chosen.ceiling if chosen else None,
        "claim_ceiling_reasons": chosen.ceiling_reasons if chosen else [],
        "question_detail": _detail(record, chosen) if chosen else None,
    }


def questions_summary(record, data):
    del data
    hypotheses = proposals.hypotheses(record)
    return [
        {
            "detail": _detail(record, q),
            "title": _title(q.text),
            "question": q.text,
            "role": "primary" if q.main and q.chosen_by else "alternative",
            "source": q.source,
            "rationale": q.why_it_matters,
            "rationale_display": _title(q.why_it_matters),
            "family": q.family,
            "kind": q.kind,
            "population": q.population,
            "unit": q.unit,
            "targets": q.targets,
            "signals": q.refs,
            "hypothesis_ids": [h.id for h in hypotheses if h.question == q.id],
            "claim_ceiling": q.ceiling,
            "claim_ceiling_reasons": q.ceiling_reasons,
            "threats": q.threats,
            "rivals": q.rivals,
            "done_when": q.done_when,
        }
        for q in proposals.questions(record)
    ]


def with_size(record, h: dict, question: dict | None) -> dict:
    """``h`` with the size that matters as the study holds it now, as the design stage reads it: a
    hypothesis written without one still has what the researcher answered."""
    if not question:
        return h
    return design_input._with_size(h, question, known_of(record))


def hypotheses_summary(record, data):
    del data
    asked = {q.id: q.model_dump(mode="json") for q in proposals.questions(record)}
    return [
        with_size(
            record,
            {
                "detail": _detail(record, h),
                "title": _title(h.statement),
                "claim": h.statement,
                "role": "rival" if h.rival else "hypothesis",
                "question_id": h.question,
                "form": h.form,
                "rationale": h.reasoning,
                "rationale_display": [_title(line) for line in h.reasoning],
                "grounds": h.grounds,
                "chain": h.chain.model_dump(mode="json") if h.chain else None,
                "refuted_if": h.refuted_if,
                "rival_prediction": h.rival_prediction,
                "prediction": h.prediction,
                "sesoi": h.sesoi.model_dump(mode="json") if h.sesoi else None,
                "zone": h.zone,
                "unit": h.unit,
                "test": h.test.model_dump(mode="json") if h.test else None,
                "columns": h.columns,
                "look": h.look,
                "looked": h.looked,
                "limits": h.limits,
            },
            asked.get(h.question),
        )  # fmt: skip
        for h in proposals.hypotheses(record)
    ]
