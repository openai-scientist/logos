"""Small Run Studio projections of the rapid review's stored results."""

from collections import Counter
from datetime import UTC, datetime
from typing import Any

from logos_contract.activity import hypothesis as activity
from logos_engine import RunContext

from logos_hypothesis.evidence.models import Card, ExclusionReason, Prisma, Record, Screening

SOURCE_LABELS = {
    "arxiv": "arXiv",
    "crossref": "Crossref",
    "openalex": "OpenAlex",
    "semantic_scholar": "Semantic Scholar",
}


def _query_id(round_number: int, query_number: int) -> str:
    return f"r{round_number}-q{query_number}"


def search_started(
    ctx: RunContext, round_number: int, asked: dict[str, list[str]], earlier_sources: set[str]
) -> None:
    scope = "stage-03"
    strategy_id = f"r{round_number}"
    ctx.content(
        activity.SearchStrategy(
            key=f"strategy:{strategy_id}",
            scope=scope,
            strategy=activity.Strategy(id=strategy_id, title=f"Search round {round_number}"),
            review_round=round_number,
        )
    )
    sources = earlier_sources | {s for names in asked.values() for s in names}
    ctx.content(
        activity.SearchSources(
            key="sources",
            scope=scope,
            sources=[activity.Source(id=s, name=SOURCE_LABELS.get(s, s)) for s in sorted(sources)],
            delay_ms=round(ctx.settings.literature_inter_query_delay_sec * 1000),
        )
    )
    for index, query in enumerate(asked, 1):
        query_id = _query_id(round_number, index)
        ctx.content(
            activity.SearchQuery(
                key=f"query:{query_id}",
                scope=scope,
                query=activity.Query(id=query_id, strategy_id=strategy_id, text=query),
            )
        )
    for index, names in enumerate(asked.values(), 1):
        query_id = _query_id(round_number, index)
        for source in names:
            ctx.content(
                activity.LiteratureRequest(
                    key=f"request:{query_id}:{source}",
                    scope="stage-04",
                    query_id=query_id,
                    source_id=source,
                    review_round=round_number,
                )
            )


def _provider_issue(error: str) -> str:
    # Provider exceptions may contain request details. Publish only a fixed description.
    if "circuit breaker" in error and "429" not in error:
        return "Request skipped by provider circuit breaker"
    if "429" in error:
        return "Rate limited (429)"
    return "Provider request failed"


def search_finished(
    ctx: RunContext,
    round_number: int,
    asked: dict[str, list[str]],
    entries: list[dict[str, Any]],
    prisma: Prisma,
    unique: int,
    added: int,
) -> None:
    scope = "stage-04"
    results = {(entry["query"], entry["source"]): entry for entry in entries}
    answered = False
    for index, (query, names) in enumerate(asked.items(), 1):
        query_id = _query_id(round_number, index)
        for source in names:
            result = results.get((query, source))
            hits = result["hits"] if result else 0
            error = result.get("error") if result else None
            issue = _provider_issue(error.removeprefix(f"{query!r}: ")) if error else None
            if result is None:
                issue = "Provider returned no result"
            answered |= issue is None
            ctx.content(
                activity.LiteratureBatch(
                    key=f"hits:{query_id}:{source}",
                    scope=scope,
                    query_id=query_id,
                    source_id=source,
                    hits=hits,
                    issue=issue,
                    review_round=round_number,
                )
            )
    orphan_issues = Counter(entry["source"] for entry in entries if not entry["query"])
    ctx.content(
        activity.LiteratureCollected(
            key="collected",
            scope=scope,
            raw=prisma.identified,
            unique=unique,
            duplicates=prisma.duplicates_removed,
            expansion=activity.Expansion(queries=0, hits=0),
            collected_at=datetime.now(UTC).isoformat(),
            per_source={
                source: {"unattributed_errors": count} for source, count in orphan_issues.items()
            },
            review_round=round_number,
            round_hits=sum(entry["hits"] for entry in entries),
            new_records=added,
            round_answered=answered,
        )
    )


def _citation(record: Record) -> str:
    if not record.authors:
        return record.title
    author = record.authors[0] + (" et al." if len(record.authors) > 1 else "")
    return f"{author}, {record.year}" if record.year else author


def screening_decision(ctx: RunContext, record: Record, decision: Screening) -> None:
    ctx.content(
        activity.EligibilityDecision(
            key=f"eligibility:{record.record_id}",
            scope="stage-05",
            id=record.record_id,
            title=record.title,
            citation=_citation(record),
            included=decision.include,
            score=(
                None
                if decision.reason is ExclusionReason.retracted
                else decision.decisions[-1].score
            ),
            reason=decision.reason,
            venue=record.venue,
            doi=record.doi or None,
            year=record.year or None,
            title_only=decision.title_only,
            review_round=record.found_in_round,
            protocol_version=decision.protocol_version,
        )
    )


def card_extracted(ctx: RunContext, record: Record, card: Card) -> None:
    fields = {
        "method": [card.design.quote],
        "data": [card.population.quote, card.setting.quote, card.sample_size.quote],
        "findings": [effect.quote for effect in card.effects],
    }
    quotes = {name: [q for q in values if q] for name, values in fields.items()}
    ctx.content(
        activity.CardExtracted(
            key=f"card:{card.card_id}",
            scope="stage-06",
            card=activity.Card(
                id=card.card_id,
                paper_id=record.record_id,
                title=record.title,
                citation=_citation(record),
                evidence_scope=card.scope,
                method=" ".join(quotes["method"]),
                data=" ".join(quotes["data"]),
                findings=" ".join(quotes["findings"]),
                quotes={name: q for name, q in quotes.items() if q},
            ),
        )
    )
