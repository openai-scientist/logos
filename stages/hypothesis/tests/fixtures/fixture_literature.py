"""FixtureLiterature: a scripted LiteraturePort. Not real retrieval."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

from logos_hypothesis.literature.dedup import deduplicate
from logos_hypothesis.literature.models import (
    Author,
    Paper,
    SearchReport,
    SourceRecord,
    SourceStats,
)
from logos_hypothesis.literature.providers.http import ProviderError

OFFTOPIC_MARK = "[offtopic]"

_ON_TOPIC = [
    ("Sleep duration and academic performance in university students", 2019, "Sleep Medicine"),
    (
        "Sleep deprivation impairs working memory before examinations",
        2018,
        "Journal of Sleep Research",
    ),
    ("Irregular sleep schedules and exam scores: a cohort study", 2021, "Nature Human Behaviour"),
    ("A meta-analysis of sleep and student exam outcomes", 2020, "Psychological Bulletin"),
    ("Napping, memory consolidation and exam results", 2017, "Learning and Memory"),
    ("Sleep quality, stress and grades in college freshmen", 2022, "Frontiers in Psychology"),
    ("Circadian preference and exam performance of students", 2016, "Chronobiology International"),
    ("Actigraphy-measured sleep and standardized test scores", 2023, "SLEEP"),
    ("Sleep extension interventions for student exam preparation", 2020, "Sleep Health"),
]
_OFF_TOPIC = [
    ("Adaptive sleep mode scheduling for wireless sensor networks", 2019, "IEEE Sensors Journal"),
    ("Exam timetabling with integer programming", 2018, "Computers & Operations Research"),
    ("Sleep state replay in neural network training pipelines", 2021, "arXiv cs.LG"),
]


def make_fixture_papers(*, with_abstract: bool = True) -> list[Paper]:
    """Twelve papers (nine on topic, three whose titles carry the off-topic marker)."""
    papers: list[Paper] = []
    rows = [(*row, False) for row in _ON_TOPIC] + [(*row, True) for row in _OFF_TOPIC]
    for i, (title, year, venue, off) in enumerate(rows, 1):
        doi = f"10.1000/fixture.{i}"
        papers.append(
            Paper(
                paper_id="",
                title=f"{title} {OFFTOPIC_MARK}" if off else title,
                authors=(Author(f"Alex Fixture{i}"), Author("Sam Example")),
                year=year,
                abstract=(
                    f"We study {title.lower()} using a controlled design with participants "
                    f"and report effects on outcomes (study {i})."
                    if with_abstract
                    else ""
                ),
                venue=venue,
                citation_count=500 - i * 20,
                doi=doi,
                url=f"https://doi.org/{doi}",
                source_records=(
                    SourceRecord(
                        "openalex",
                        f"W{1000 + i}",
                        f"https://openalex.org/W{1000 + i}",
                        "2026-01-01T00:00:00+00:00",
                    ),
                ),
            )
        )
    return papers


class FixtureLiterature:
    """Returns the same scripted papers for every query (duplicates exercise deduplication)."""

    def __init__(
        self,
        papers: list[Paper] | None = None,
        *,
        source_errors: dict[str, str] | None = None,
        outage: Callable[[list[str]], bool] | None = None,
        by_query: dict[str, list[Paper]] | None = None,
        links: dict[str, dict[str, list[Paper]]] | None = None,
        by_doi: dict[str, Paper] | None = None,
        lookup_error: Exception | None = None,
        by_source_id: dict[str, Paper] | None = None,
        doi_titles: dict[str, str] | None = None,
        lookup_errors: dict[str, str] | None = None,
    ) -> None:
        self.papers = make_fixture_papers() if papers is None else papers
        #: A query in this map finds these papers instead of ``papers``.
        self.by_query = by_query or {}
        #: paper_id -> {"references" | "citations": papers}; a paper not in it has no links.
        self.links = links or {}
        self.followed: list[tuple[str, str]] = []
        #: DOI -> the paper a lookup returns; any other DOI is a 404.
        self.by_doi = by_doi or {}
        #: Raised by every lookup (a source that is down in a way the port does not absorb).
        self.lookup_error = lookup_error
        self.looked_up: list[str] = []
        #: Provider id (OpenAlex ``W123``, Semantic Scholar hash) -> the paper an id lookup returns.
        self.by_source_id = by_source_id or {}
        self.looked_up_ids: list[tuple[str, str]] = []
        #: DOI -> the title the DOI registry gives; any other DOI is a registry failure.
        self.doi_titles = doi_titles
        #: DOI -> an error the lookup records for it instead of a 404.
        self.lookup_errors = lookup_errors or {}
        self.source_errors = source_errors or {}
        self.outage = outage
        self.calls: list[list[str]] = []

    async def search(self, queries: list[str], *, limit: int, year_min: int = 0) -> SearchReport:
        self.calls.append(list(queries))
        report = SearchReport(per_source={"openalex": SourceStats(), "arxiv": SourceStats()})
        if self.outage is not None and self.outage(queries):
            report.per_source["openalex"].errors.append("HTTP 429 (rate limited)")
            return report
        for name, message in self.source_errors.items():
            report.per_source.setdefault(name, SourceStats()).errors.append(message)
        collected: list[Paper] = []
        for query in queries:
            found = self.by_query.get(query, self.papers)
            report.per_query[query] = {"openalex": len(found), "arxiv": 0}
            for paper in found:
                collected.append(dataclasses.replace(paper))
                report.per_source["openalex"].papers += 1
            report.per_source["openalex"].requests += 1
        unique, removed = deduplicate(collected)
        report.papers = unique
        report.raw_count = len(collected)
        report.duplicates_removed = removed
        return report

    async def lookup(self, dois: list[str]) -> SearchReport:
        self.looked_up.extend(dois)
        if self.lookup_error is not None:
            raise self.lookup_error
        report = SearchReport(per_source={"openalex": SourceStats()})
        for doi in dois:
            stats = report.per_source["openalex"]
            stats.requests += 1
            if doi in self.by_doi:
                report.papers.append(dataclasses.replace(self.by_doi[doi]))
                stats.papers += 1
            else:
                report.skipped.append(doi)
                stats.errors.append(f"'doi:{doi}': {self.lookup_errors.get(doi, 'HTTP 404')}")
        report.raw_count = len(report.papers)
        return report

    async def title_of_doi(self, doi: str) -> str:
        if doi not in (self.doi_titles or {}):
            raise ProviderError("doi_registry: HTTP 404")
        return (self.doi_titles or {})[doi]

    async def lookup_id(self, provider: str, source_id: str) -> SearchReport:
        self.looked_up_ids.append((provider, source_id))
        if self.lookup_error is not None:
            raise self.lookup_error
        report = SearchReport(per_source={provider: SourceStats(requests=1)})
        if source_id in self.by_source_id:
            report.papers.append(dataclasses.replace(self.by_source_id[source_id]))
            report.per_source[provider].papers += 1
        else:
            report.skipped.append(source_id)
            report.per_source[provider].errors.append(f"'id:{source_id}': HTTP 404")
        report.raw_count = len(report.papers)
        return report

    async def follow(self, seed: Paper, edge: str, *, limit: int) -> SearchReport:
        self.followed.append((seed.paper_id, edge))
        report = SearchReport(per_source={"openalex": SourceStats(requests=1)})
        found = self.links.get(seed.paper_id, {}).get(edge, [])[:limit]
        report.papers, report.duplicates_removed = deduplicate(
            [dataclasses.replace(p) for p in found]
        )
        report.raw_count = len(found)
        return report
