from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from logos_question.cards import found_paper
from logos_question.literature.models import Paper
from logos_question.literature.search import FileCache, MultiSourceSearch, ProviderError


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
async def test_file_cache_round_trips_papers_and_ignores_bad_or_stale_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache = FileCache(tmp_path)
    paper = _paper("Cached")
    cache.put("demo", " Query ", 5, 2010, [paper], date(2020, 1, 2))
    assert cache.get("demo", "query", 5, 2010, date(2020, 1, 2))[0].title == "Cached"
    assert cache.get("demo", "different", 5, 2010) is None
    assert cache.get("demo", "query", 5, 2010) is None  # no date cut: another search
    assert cache.get("demo", "query", 5, 2010, date(2021, 1, 2)) is None
    path = cache._path("demo", "query", 5, 2010, date(2020, 1, 2))
    path.write_text("not json", encoding="utf-8")
    assert cache.get("demo", "query", 5, 2010, date(2020, 1, 2)) is None
    cache.put("demo", "query", 5, 2010, [paper])
    now = time.time()
    monkeypatch.setattr("logos_question.literature.search.time.time", lambda: now + 31 * 86400)
    assert cache.get("demo", "query", 5, 2010) is None


@pytest.mark.asyncio
async def test_search_runs_queries_filters_future_papers_and_deduplicates_titles():
    provider = _Provider(
        [
            _paper("Older", "10.1000/old", year=2019, citations=1),
            _paper("Newer", "10.1000/new", year=2022, citations=5),
            _paper("Newer", "10.1000/new", year=2022, citations=5),
        ]
    )
    search = MultiSourceSearch([provider], inter_query_delay=0, published_before=date(2020, 12, 31))
    report = await search.search(["q"], limit=3, year_min=2010)
    assert [p.title for p in report.papers] == ["Older"]
    assert report.per_query == {"q": {"demo": 1}}
    assert provider.calls[0]["published_before"] == date(2020, 12, 31)


@pytest.mark.asyncio
async def test_provider_failures_are_recorded_and_cached_results_are_served(tmp_path: Path):
    cache = FileCache(tmp_path)
    paper = _paper("Cached")
    cache.put("demo", "q", 1, 0, [paper])
    provider = _Provider(error=ProviderError("service down"))
    search = MultiSourceSearch([provider], inter_query_delay=0, cache=cache)
    report = await search.search(["q"], limit=1)
    assert [p.title for p in report.papers] == ["Cached"]
    assert report.per_source["demo"].served_from_cache == 1
    assert report.per_source["demo"].errors == ["'q': service down"]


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


@pytest.mark.asyncio
async def test_source_selection_asks_only_the_sources_a_query_names():
    named = _Provider([_paper("Asked")])
    other = _Provider([_paper("Never asked")])
    other.name = "other"
    search = MultiSourceSearch([named, other], inter_query_delay=0)
    report = await search.search(["q1"], limit=1, sources={"q1": ["demo"]})
    assert [p.title for p in report.papers] == ["Asked"] and other.calls == []


@pytest.mark.asyncio
async def test_a_paper_looked_up_by_doi_has_an_id_the_record_keeps():
    # a source returns a paper with no id: the lookup gives it the one a search would
    provider = _LookupProvider([_paper("By DOI", "10.1000/doi")])
    report = await MultiSourceSearch([provider], inter_query_delay=0).lookup(["10.1000/doi"])
    (paper,) = report.papers
    assert paper.paper_id and paper.bib_key
    assert found_paper(paper).id == paper.paper_id


@pytest.mark.asyncio
async def test_circuit_breaker_is_recorded_once_when_lookup_stops_asking():
    provider = _LookupProvider([_paper("Found", "10.1000/one")])
    provider.breaker = type("Breaker", (), {"blocks": True})()
    search = MultiSourceSearch([provider], inter_query_delay=0)
    report = await search.lookup(["10.1000/one", "10.1000/two"])
    assert report.papers == []
    assert report.per_source["demo"].errors == ["not asked: circuit breaker open"]


async def test_the_registrar_gives_the_title_a_doi_resolves_to():
    import httpx

    from logos_question.literature.providers.crossref import CrossrefProvider

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.url.params["filter"] == "doi:10.1016/j.ejor.2021.06.053"
        work = {"DOI": "10.1016/j.ejor.2021.06.053", "title": ["The journal's own title"]}
        return httpx.Response(200, json={"message": {"items": [work]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        index = _Provider([_paper("A preprint's title", "10.1016/j.ejor.2021.06.053")])
        search = MultiSourceSearch([index, CrossrefProvider(client, min_interval=0)])
        found = await search.registered("10.1016/J.EJOR.2021.06.053")
    assert found is not None and found.title == "The journal's own title"


async def test_without_the_registrar_a_doi_gives_nothing_to_replace():
    search = MultiSourceSearch([_Provider([_paper("Only an index")])])
    assert await search.registered("10.1000/a") is None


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


async def test_a_source_that_runs_out_its_wait_trips_its_breaker_once_per_search():
    import asyncio

    from logos_question.literature.providers.http import CircuitBreaker

    class _Slow(_Provider):
        async def search(self, query: str, **kwargs: Any) -> list[Paper]:
            await asyncio.sleep(1)
            return []

    slow = _Slow()
    slow.breaker = CircuitBreaker("demo", threshold=2)
    search = MultiSourceSearch([slow], inter_query_delay=0, source_wait=0.01)
    await search.search(["a", "b"], limit=5)
    assert slow.breaker.state == "closed"  # two strings ran out in one search: one failure
    await search.search(["c"], limit=5)
    assert slow.breaker.state == "open"  # the next search that runs out opens it
