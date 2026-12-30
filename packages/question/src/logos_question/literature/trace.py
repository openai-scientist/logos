"""The provenance used to show each literature search."""

from typing import Any

from logos_question.literature.models import SearchReport, utc_now_iso


def explain(
    report: SearchReport,
    *,
    purpose: str,
    target: str,
    filters: dict[str, Any],
) -> dict[str, Any]:
    sources = {
        (source.provider, source.source_id): p.paper_id
        for p in report.papers
        for source in p.source_records
    }
    retrieved = []
    for query, providers in report.ranked.items():
        for name, matches in providers.items():
            for rank, paper in enumerate(matches, start=1):
                for source in paper.source_records:
                    if source.provider == name:
                        retrieved.append(
                            {
                                "query": query,
                                "provider": name,
                                "rank": rank,
                                "source_id": source.source_id,
                                "url": source.url,
                                "retrieved_at": source.retrieved_at,
                                "type_reported": paper.pub_type,
                                "report_id": sources.get((name, source.source_id)),
                            }
                        )
    return {
        "searched_at": utc_now_iso(),
        "purpose": purpose,
        "target": target,
        "filters": filters,
        "per_query": report.per_query,
        **({"held": report.held} if report.held else {}),
        "providers": {name: stats.to_dict() for name, stats in report.per_source.items()},
        "retrieved": retrieved,
        "canonical_reports": [paper.paper_id for paper in report.papers],
    }
