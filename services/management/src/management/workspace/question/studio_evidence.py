"""Read-only literature and synthesis projection for the hypothesis studio."""

from collections.abc import Mapping
from typing import Any

from logos_question import cards, phases, review, synthesis
from logos_question.literature import screening


def evidence_summary(record, data) -> dict[str, Any]:
    """Summarize recorded evidence without changing the review or interpreting its links."""
    current = cards.current(record)
    papers = review.found(record)
    statuses = review.statuses(record)
    protocol = review.protocol(record)
    decisions = screening.decisions(record, protocol.id) if protocol and protocol.staged else {}
    by_paper = {card.paper: card for card in current if card.paper}
    sources = []
    for paper_id, paper in papers.items():
        card = by_paper.get(paper_id)
        rows = [
            decisions[(paper_id, name)]
            for name in screening.ROUNDS
            if (paper_id, name) in decisions
        ]
        decision = rows[-1] if rows else None
        sources.append(
            {
                "id": paper_id,
                "title": paper.title,
                "year": paper.year or None,
                "doi": paper.doi or None,
                "authors": paper.authors,
                "status": statuses[paper_id],
                "reason": decision.reason
                if decision and decision.outcome == "exclude"
                else card.reason
                if card
                else decision.reason
                if decision
                else None,
                "decision": (
                    {
                        "id": decision.id,
                        "version": decision.version,
                        "round": decision.round,
                        "outcome": decision.outcome,
                        "criterion": decision.criterion,
                    }
                    if decision
                    else None
                ),
                "card": _card(card),
            }
        )
    # Legacy cards can have no paper identifier or reference a paper no longer in the corpus.
    for card in current:
        if card.paper not in papers:
            sources.append(
                {
                    "id": card.paper or None,
                    "title": card.title,
                    "year": None,
                    "doi": card.doi,
                    "authors": [],
                    "status": "included" if card.included else "excluded",
                    "reason": card.reason,
                    "decision": None,
                    "card": _card(card),
                }
            )
    eligible = {c.id for c in current if c.included and c.quote_checked}
    literature = [_card(c) for c in current if c.id in eligible]
    facts = getattr(record, "facts", None) or {}
    data_entries = [
        {"id": item["id"], "kind": topic, "data_version": getattr(data, "version", None)}
        for topic in ("analyses", "findings", "patterns")
        for item in facts.get(topic, []) or []
        if isinstance(item, Mapping) and item.get("id")
    ]
    links = []
    for hypothesis in phases.current_hypotheses(record):
        refs = list(
            dict.fromkeys(
                [
                    *hypothesis.grounds,
                    *(hypothesis.chain.theory_grounds if hypothesis.chain else []),
                ]
            )
        )
        links.append(
            {
                "hypothesis_id": hypothesis.id,
                "version": hypothesis.version,
                "statement": hypothesis.statement,
                "refs": refs,
                "verified_source_ids": [ref for ref in refs if ref in eligible],
            }
        )
    return {
        "flow": review.prisma(record),
        "screening": {
            key: value
            for key, value in screening.progress(record).items()
            if key in ("protocol_id", "criteria", "reports", "stages", "revisit")
        },
        "sources": sources,
        "verified_literature": literature,
        "data_entries": data_entries,
        "data_version": getattr(data, "version", None),
        "hypothesis_links": links,
        "gaps": [gap.model_dump(mode="json") for gap in synthesis.gaps(record)],
        "stale_card_ids": [
            card.id for card in cards.latest(record) if card.id not in {item.id for item in current}
        ],
    }


def _card(card) -> dict[str, Any] | None:
    if card is None:
        return None
    return {
        "id": card.id,
        "version": card.version,
        "paper_id": card.paper or None,
        "title": card.title,
        "doi": card.doi,
        "included": card.included,
        "reason": card.reason,
        "criterion": card.criterion,
        "quote": card.quote if card.quote_checked and card.included else None,
        "quote_checked": card.quote_checked,
        "evidence_depth": card.evidence_depth or None,
        "based_on": card.based_on,
    }
