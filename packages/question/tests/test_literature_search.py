from __future__ import annotations

from typing import Any

import pytest

from logos_question.cards import found_paper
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


async def test_the_papers_stand_as_the_sources_rank_them_each_source_and_query_in_turn():
    near = [_paper(f"Near {n}", f"10.1/near{n}", citations=0) for n in range(3)]
    famous = [_paper(f"Famous {n}", f"10.1/famous{n}", citations=9000) for n in range(3)]
    one, other = _Provider(near), _Provider([famous[0], near[0], *famous[1:]])
    other.name = "other"
    report = await MultiSourceSearch([one, other], inter_query_delay=0).search(["q"], limit=9)
    assert [p.title for p in report.papers] == [
        "Near 0", "Famous 0", "Near 1", "Near 2", "Famous 1", "Famous 2"]  # fmt: skip


async def test_citations_say_how_many_there_are_beside_those_given():
    class _Cited(_Provider):
        async def related(self, doi, direction, limit):
            return self.papers, 312

    report = await MultiSourceSearch([_Cited([_paper("A")])]).chase(
        [("p1", "10.1/x")], ["cited_by"], limit=1
    )
    assert report.held == {"cited_by:p1": 312} and len(report.papers) == 1


def test_a_query_to_arxiv_asks_for_every_word_unless_its_writer_says_how():
    from logos_question.literature.providers.arxiv import build_search_query

    assert build_search_query("giờ làm-thêm GPA") == "all:giờ AND all:làm-thêm AND all:GPA"
    assert build_search_query("the effect of work") == "all:effect AND all:work"
    assert build_search_query("occupancy OR CO2") == "occupancy OR CO2"
    assert build_search_query("ti:grades AND cat:stat.AP") == "ti:grades AND cat:stat.AP"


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
    assert found_paper(paper).id == paper.paper_id


@pytest.mark.asyncio
async def test_circuit_breaker_is_recorded_once_when_lookup_stops_asking():
    provider = _LookupProvider([_paper("Found", "10.1000/one")])
    provider.breaker = type("Breaker", (), {"blocks": True})()
    search = MultiSourceSearch([provider], inter_query_delay=0)
    report = await search.lookup(["10.1000/one", "10.1000/two"])
    assert report.papers == []
    assert report.per_source["demo"].errors == ["not asked: circuit breaker open"]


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
