from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from logos_question.literature.models import Paper
from logos_question.literature.search import MultiSourceSearch


def _paper(title: str, doi: str = "10.1000/a", *, year: int = 2020, citations: int = 0) -> Paper:
    return Paper(
        paper_id="",
        title=title,
        doi=doi,
        abstract=f"Abstract for {title}",
        year=year,
        citation_count=citations,
    )


class _Provider:
    name = "demo"

    def __init__(self, papers: list[Paper] | None = None, error: Exception | None = None):
        self.papers = papers or []
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def search(self, query: str, **kwargs: Any) -> list[Paper]:
        self.calls.append({"query": query, **kwargs})
        if self.error:
            raise self.error
        return self.papers


class _LookupProvider(_Provider):
    def __init__(self, papers: list[Paper] | None = None, *, batch: bool = False):
        super().__init__(papers)
        self.lookup_calls: list[Any] = []
        if batch:
            self.LOOKUP_BATCH = 2

    async def lookup(self, doi: str) -> list[Paper]:
        self.lookup_calls.append(doi)
        return [p for p in self.papers if p.doi == doi]

    async def lookup_many(self, dois: list[str]) -> list[Paper]:
        self.lookup_calls.append(list(dois))
        return [p for p in self.papers if p.doi in dois]


@pytest.mark.asyncio
async def test_search_records_unexpected_provider_errors_without_raising():
    provider = _Provider(error=ValueError("bad payload"))
    report = await MultiSourceSearch([provider], inter_query_delay=0).search(["q"], limit=1)
    assert report.papers == []
    assert report.per_source["demo"].errors == ["'q': unexpected ValueError"]


@pytest.mark.asyncio
async def test_lookup_uses_batch_provider_then_falls_back_to_a_single_doi_provider():
    batch = _LookupProvider([_paper("Found one", "10.1000/one")], batch=True)
    single = _LookupProvider([_paper("Found two", "10.1000/two")])
    sleeps: list[float] = []

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    search = MultiSourceSearch([batch, single], inter_query_delay=0.1, sleep=no_sleep)
    report = await search.lookup(["10.1000/one", "10.1000/two", "10.1000/missing"])
    assert [p.title for p in report.papers] == ["Found one", "Found two"]
    assert batch.lookup_calls == [["10.1000/one", "10.1000/two"], ["10.1000/missing"]]
    assert single.lookup_calls == ["10.1000/two", "10.1000/missing"]
    assert sleeps == [0.1, 0.1, 0.1]


def test_dedup_keeps_distinct_reports_with_the_same_title():
    from logos_question.literature.dedup import deduplicate
    from logos_question.literature.models import Author, Paper

    title = "Customer Retention"
    first = Paper("", title, authors=(Author("Alice Lee"),), year=2020)
    second = Paper("", title, authors=(Author("Bob Kim"),), year=2020)
    preprint = Paper(
        "", title, doi="10.1010/Pre", authors=first.authors, year=2020, pub_type="preprint"
    )
    journal = Paper(
        "",
        title,
        doi="10.1010/Journal",
        authors=first.authors,
        year=2020,
        pub_type="journal-article",
    )
    # retracted in one source is retracted, whichever is listed first
    noted = replace(journal, is_retracted=True)
    for listed in ([journal, noted], [noted, journal]):
        assert [p.is_retracted for p in deduplicate(listed)] == [True]
    copies = deduplicate([first, second])
    assert len(copies) == len({p.paper_id for p in copies}) == 2
    reports = deduplicate(
        [
            preprint,
            journal,
            preprint.__class__(
                "",
                title,
                doi="https://doi.org/10.1010/PRE",
                authors=first.authors,
            ),
        ]
    )
    assert len(reports) == 2


async def test_citations_are_followed_in_the_next_source_only_where_the_first_gave_none():
    class Cites(_Provider):
        def __init__(self, name: str, papers: list[Paper]):
            super().__init__(papers)
            self.name = name

        async def related(self, doi: str, direction: str, limit: int):
            self.calls.append({"doi": doi})
            return ([p for p in self.papers if p.doi != doi], 5) if doi == "10.1000/a" else ([], 0)

    first, second = Cites("one", [_paper("Held", "10.1000/x")]), Cites("two", [])
    second.papers = [_paper("Late", "10.1000/y")]
    search = MultiSourceSearch([first, second], inter_query_delay=0)
    report = await search.chase([("p1", "10.1000/a"), ("p2", "10.1000/b")], ["cited_by"], limit=5)
    assert [p.title for p in report.papers] == ["Held"]
    assert [c["doi"] for c in second.calls] == ["10.1000/b"]
