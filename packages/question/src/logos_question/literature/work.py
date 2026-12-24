"""The next research action for each report, derived from the Study Record."""

from collections import Counter
from typing import Any

from logos_data.record import StudyRecord
from logos_question import cards, review, synthesis
from logos_question.literature import screening
from logos_question.objects import EvidenceFinding, ExtractionLimit


def limit_extraction(
    record: StudyRecord, *, paper_id: str, reason: str, by: str
) -> ExtractionLimit:
    """Record why an eligible reading cannot yield a finding, tied to what was read."""
    rules = review.protocol(record)
    paper = review.found(record).get(paper_id)
    current = screening.decisions(record, rules.id) if rules else {}
    depth = screening.eligible_depth(rules, current, paper_id) if rules else None
    if not depth or not paper or paper.retracted or not reason.strip():
        raise ValueError("Name an eligible report and explain why it yields no usable finding.")
    text, version = synthesis.source_text_and_version(record, paper, depth)
    if not text or not version:
        raise ValueError("Record the access limitation in screening when the text cannot be read.")
    assessment = current[(paper_id, depth)]
    made = ExtractionLimit(
        paper=paper_id, assessment=assessment.id, source_version=version,
        reason=reason.strip(), by=by, based_on=[assessment.id, version],
    )  # fmt: skip
    existing = next((item for item in record.items(ExtractionLimit) if item.id == made.id), None)
    return existing or record.append(made)


def progress(record: StudyRecord, *, limit: int = 20, offset: int = 0) -> dict[str, Any]:
    corpus = review.found(record)
    protocol = review.protocol(record)
    current = screening.decisions(record, protocol.id) if protocol else {}
    compatible = screening.compatible_protocols(record, protocol.id) if protocol else set()
    criteria = screening.criteria(protocol) if protocol else {}
    relevance: Counter[str] = Counter()
    relevant_by_basis: Counter[str] = Counter()
    excluded_by_criterion: Counter[str] = Counter()
    historical = {card.paper: card for card in cards.latest(record) if card.paper}
    citable = {card.paper: card for card in cards.citable(record) if card.paper}
    full_text, fetched = review.full_texts(record), review.fetched_texts(record)
    limits = {item.paper: item for item in record.items(ExtractionLimit)}
    scope = review.scoped(record)
    by_card: dict[str, list[str]] = {}
    for finding in record.items(EvidenceFinding):
        by_card.setdefault(finding.card, []).append(finding.id)
    rows = []
    for paper in corpus.values():
        selected = "project_documents" in paper.providers
        stages = {name: current.get((paper.id, name)) for name in screening.ROUNDS}
        excluded = next((d for d in stages.values() if d and d.outcome == "exclude"), None)
        depth = screening.eligible_depth(protocol, current, paper.id) if protocol else None
        disposition = limits.get(paper.id)
        if disposition and (
            not depth
            or disposition.assessment != current[(paper.id, depth)].id
            or disposition.source_version
            != synthesis.source_text_and_version(record, paper, depth)[1]
        ):
            disposition = None
        card = citable.get(paper.id)
        if paper.retracted:
            relevance["retracted"] += 1
        elif excluded:
            if excluded.criterion in criteria:
                relevance["excluded_by_protocol"] += 1
                excluded_by_criterion[excluded.criterion] += 1
            else:
                relevance["unresolved"] += 1
        else:
            basis = None
            if protocol:
                for stage, observed in (
                    ("full_text", paper.id in full_text),
                    ("abstract", bool(paper.abstract)),
                ):
                    decision = stages[stage]
                    if (
                        observed
                        and decision
                        and decision.outcome == "pass"
                        and decision.criterion in criteria
                        and criteria[decision.criterion] in protocol.include
                    ):
                        basis = f"{stage}_screened"
                        break
                if (
                    basis is None
                    and card
                    and card.criterion in protocol.include
                    and (
                        card.protocol_id in compatible
                        or (not card.protocol_id and not protocol.staged)
                    )
                ):
                    basis = "checked_card"
            if basis:
                relevance["judged_relevant"] += 1
                relevant_by_basis[basis] += 1
            else:
                relevance["unresolved"] += 1
        findings = by_card.get(card.id, []) if card else []
        history = historical.get(paper.id)
        full = stages["full_text"]
        full_owed = full is None or full.outcome == "pending"
        if paper.retracted or excluded:
            action = "excluded"
        elif protocol is None:
            action = "write_protocol"
        elif stages["title"] is None:
            action = "screen_title"
        elif stages["abstract"] is None:
            action = "screen_abstract"
        elif full_owed and (selected or paper.oa_url or protocol.review == "systematic"):
            action = "assess_full_text"
        elif depth and not findings and disposition is None:
            action = "extract"
        elif full_owed:
            action = "assess_full_text"
        elif stages["title"].outcome == "pending":
            action = "screen_title"
        elif stages["abstract"].outcome == "pending":
            action = "screen_abstract"
        else:
            action = "reviewed"
        rows.append(
            {
                "paper_id": paper.id,
                "title": paper.title,
                "selected_document": selected,
                "next_action": action,
                "extract_at": depth,
                "needs_extraction": bool(depth and not findings and disposition is None),
                "recheck": bool(history and history.included and not card
                                and not excluded and not paper.retracted and disposition is None),
                "full_text_access": "read" if paper.id in full_text else "selected_document"
                if selected else "ready" if paper.id in fetched
                else "open_access" if paper.oa_url else "not_indexed",
                "decisions": {
                    name: {
                        "id": decision.id,
                        "outcome": decision.outcome,
                        "criterion": decision.criterion,
                    }
                    for name, decision in stages.items() if decision is not None
                },
                "card": card.id if card else None,
                "findings": findings,
                "extraction_limit": disposition.model_dump(mode="json") if disposition else None,
                "previous_card": history.id if history and history != card else None,
            }
        )  # fmt: skip
    rows.sort(key=lambda row: (
        row["next_action"] in ("reviewed", "excluded"),
        not row["selected_document"],
        not (row["needs_extraction"] or row["recheck"]),
    ))  # fmt: skip
    ready = sum(row["needs_extraction"] for row in rows)
    rechecks = sum(row["recheck"] for row in rows)
    matrix = synthesis.matrix(record)
    matrix_reports = {
        finding["report"]
        for claim in matrix["claims"]
        for study in claim["studies"]
        for finding in study["findings"]
    }
    findings = sum(len(row["findings"]) for row in rows)
    independent = {study["study_id"] for claim in matrix["claims"] for study in claim["studies"]}
    needs_comparison = len(independent) >= 2 and not matrix["comparisons"]
    if matrix["claims"] and not needs_comparison:
        state = "grounded"
    elif scope and not (ready or rechecks or needs_comparison):
        state = "limited"
    else:
        state = "pending"
    start = max(0, offset)
    size = max(1, min(limit, 100))
    return {
        "protocol_id": protocol.id if protocol else None,
        "coverage": {
            "state": state,
            "reports": len(rows),
            "relevance": {
                **{
                    key: relevance[key]
                    for key in (
                        "judged_relevant",
                        "excluded_by_protocol",
                        "unresolved",
                        "retracted",
                    )
                },
                "relevant_by_basis": {
                    key: relevant_by_basis[key]
                    for key in ("full_text_screened", "abstract_screened", "checked_card")
                },
                "excluded_by_criterion": {
                    key: {"criterion": criteria[key], "count": count}
                    for key, count in sorted(excluded_by_criterion.items())
                },
                "full_text_retrieved": len(corpus.keys() & full_text.keys()),
                "evidence_in_matrix": len(corpus.keys() & matrix_reports),
            },
            "claims": len(matrix["claims"]),
            "findings": findings,
            "comparisons": len(matrix["comparisons"]),
            "needs_comparison": needs_comparison,
            "ready_for_extraction": ready,
            "awaiting_recheck": rechecks,
            "extraction_limits": [
                row["extraction_limit"] for row in rows if row["extraction_limit"]
            ],
            "scope_note": scope.reason if scope else None,
            "actions": dict(Counter(row["next_action"] for row in rows)),
        },
        "items": rows[start : start + size],
        "next": start + size if start + size < len(rows) else None,
    }
