from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from logos_contract import Phase
from logos_engine import Step

from logos_hypothesis.engine import _closes_search
from logos_hypothesis.evidence.search import _new_records
from logos_hypothesis.kit import Kit
from logos_hypothesis.literature.models import Paper
from logos_hypothesis.literature.providers.arxiv import ArxivProvider, build_search_query
from logos_hypothesis.literature.providers.crossref import CrossrefProvider
from logos_hypothesis.literature.providers.http import CircuitBreaker, ProviderError
from logos_hypothesis.literature.providers.openalex import OpenAlexProvider, reconstruct_abstract
from logos_hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider
from logos_hypothesis.literature.search import FileCache, MultiSourceSearch, build_literature
from logos_hypothesis.settings import HypothesisSettings

Handler = Callable[[httpx.Request], httpx.Response]


async def no_sleep(_: float) -> None:
    return None


def client_for(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


OPENALEX_PAYLOAD = {
    "results": [
        {
            "id": "https://openalex.org/W123",
            "title": "  Sleep   and Exams ",
            "authorships": [
                {
                    "author": {"display_name": "Ada Lovelace"},
                    "institutions": [{"display_name": "Uni"}],
                }
            ],
            "publication_year": 2021,
            "primary_location": {"source": {"display_name": "Sleep Medicine"}},
            "cited_by_count": 42,
            "doi": "https://doi.org/10.1000/ABC",
            "ids": {
                "openalex": "https://openalex.org/W123",
                "arxiv": "https://arxiv.org/abs/2101.00001",
            },
            "abstract_inverted_index": {"Sleep": [0], "helps": [1], "exams": [2]},
        },
        {"id": "https://openalex.org/W9", "title": "", "authorships": []},
    ]
}

S2_PAYLOAD = {
    "data": [
        {
            "paperId": "abc",
            "title": "Sleep and grades",
            "abstract": "Grades improve.",
            "year": 2020,
            "venue": "NeurIPS Workshop",
            "citationCount": 7,
            "authors": [{"name": "Grace Hopper"}],
            "externalIds": {"DOI": "10.1000/xyz", "ArXiv": "2001.00002"},
            "url": "https://www.semanticscholar.org/paper/abc",
        }
    ]
}

ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2301.12345v2</id>
    <title>Sleep   and
      learning</title>
    <summary>  An abstract
      over lines. </summary>
    <published>2023-01-29T10:00:00Z</published>
    <author><name>Alan Turing</name></author>
    <author><name>Mary Jackson</name></author>
    <arxiv:primary_category term="q-bio.NC"/>
    <arxiv:doi>10.1000/arxiv.1</arxiv:doi>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/1801.00001v1</id>
    <title>Old paper</title>
    <summary>Old.</summary>
    <published>2018-01-01T00:00:00Z</published>
    <author><name>Old Author</name></author>
  </entry>
</feed>"""


async def test_openalex_parsing_and_request_shape() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=OPENALEX_PAYLOAD)

    provider = OpenAlexProvider(
        client_for(handler),
        email="me@example.org",
        api_key="secret",
        sleep=no_sleep,
        min_interval=0,
    )
    papers = await provider.search("sleep exams", limit=500, year_min=2015)

    params = dict(seen[0].url.params)
    assert params["per_page"] == "50" and params["filter"] == "from_publication_date:2015-01-01"
    assert params["mailto"] == "me@example.org"
    paper = papers[0]
    assert paper.title == "Sleep and Exams"
    assert paper.abstract == "Sleep helps exams"
    assert paper.doi == "10.1000/abc" and paper.arxiv_id == "2101.00001"
    assert paper.venue == "Sleep Medicine" and paper.citation_count == 42
    assert paper.source_records[0].provider == "openalex"
    assert paper.source_records[0].source_id == "https://openalex.org/W123"
    assert paper.source_records[0].retrieved_at


def test_reconstruct_abstract_handles_missing_index() -> None:
    assert reconstruct_abstract(None) == ""
    assert reconstruct_abstract({"b": [1], "a": [0]}) == "a b"


async def test_semantic_scholar_parsing_and_api_key_header() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=S2_PAYLOAD)

    provider = SemanticScholarProvider(
        client_for(handler), api_key="k", sleep=no_sleep, min_interval=0
    )
    papers = await provider.search("sleep", limit=10)
    assert seen[0].headers["x-api-key"] == "k"
    assert "k" not in str(seen[0].url)
    assert papers[0].doi == "10.1000/xyz" and papers[0].arxiv_id == "2001.00002"
    assert papers[0].source_records[0].source_id == "abc"


async def test_arxiv_atom_parsing_and_year_filter() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=ATOM)

    provider = ArxivProvider(client_for(handler), sleep=no_sleep, min_interval=0)
    papers = await provider.search("sleep learning", limit=5, year_min=2020)
    assert len(papers) == 1
    paper = papers[0]
    assert paper.arxiv_id == "2301.12345" and paper.year == 2023
    assert paper.title == "Sleep and learning" and paper.abstract == "An abstract over lines."
    assert [a.name for a in paper.authors] == ["Alan Turing", "Mary Jackson"]
    assert paper.venue == "q-bio.NC" and paper.doi == "10.1000/arxiv.1"
    assert dict(seen[0].url.params)["search_query"] == "all:sleep AND all:learning"
    assert paper.source_records[0].provider == "arxiv"


def test_arxiv_query_leaves_stopwords_out() -> None:
    # arXiv does not index stopwords: "all:with" matches nothing and empties the AND
    assert (
        build_search_query("Passage Re-ranking with BERT")
        == "all:Passage AND all:Re-ranking AND all:BERT"
    )
    assert build_search_query("To be or not to be") == "all:not"
    assert build_search_query("The of AND") == "all:The AND all:of AND all:AND"
    assert build_search_query("ti:attention is all you need") == "ti:attention is all you need"


def test_arxiv_query_building() -> None:
    assert build_search_query("ti:transformer AND cat:cs.LG") == "ti:transformer AND cat:cs.LG"
    assert build_search_query("dark-matter portal!") == "all:dark-matter AND all:portal"


async def test_429_is_retried_then_succeeds() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json=OPENALEX_PAYLOAD)

    provider = OpenAlexProvider(client_for(handler), sleep=no_sleep, min_interval=0)
    assert await provider.search("q", limit=5)
    assert attempts["n"] == 2


async def test_server_errors_exhaust_retries_with_a_clean_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    provider = OpenAlexProvider(
        client_for(handler), api_key="topsecret", sleep=no_sleep, max_retries=2, min_interval=0
    )
    with pytest.raises(ProviderError) as info:
        await provider.search("q", limit=5)
    assert "HTTP 503" in str(info.value) and "topsecret" not in str(info.value)


async def test_client_errors_are_not_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400)

    provider = OpenAlexProvider(client_for(handler), sleep=no_sleep, min_interval=0)
    with pytest.raises(ProviderError):
        await provider.search("q", limit=5)
    assert calls["n"] == 1


async def test_timeouts_and_transport_errors_are_provider_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    provider = ArxivProvider(client_for(handler), sleep=no_sleep, max_retries=2, min_interval=0)
    with pytest.raises(ProviderError, match="timeout"):
        await provider.search("q", limit=5)


async def test_semantic_scholar_circuit_breaker_stops_requests() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429)

    provider = SemanticScholarProvider(
        client_for(handler),
        sleep=no_sleep,
        min_interval=0,
        max_retries=5,
        breaker=CircuitBreaker("s2", threshold=2, cooldown_sec=1000),
    )
    with pytest.raises(ProviderError, match="after 5 attempts"):
        await provider.search("first", limit=5)
    assert calls["n"] == 5  # one query is one failure, however many attempts it takes
    with pytest.raises(ProviderError, match="circuit breaker opened"):
        await provider.search("second", limit=5)
    first_calls = calls["n"]
    assert first_calls == 6
    with pytest.raises(ProviderError, match="circuit breaker open"):
        await provider.search("third", limit=5)
    assert calls["n"] == first_calls  # no request while the breaker is open


async def test_a_retry_that_succeeds_clears_the_count_of_the_breaker() -> None:
    answers = iter([429, 200, 429, 200, 429, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(answers)
        return httpx.Response(status, json={"data": []} if status == 200 else None)

    provider = SemanticScholarProvider(
        client_for(handler),
        sleep=no_sleep,
        min_interval=0,
        max_retries=2,
        breaker=CircuitBreaker("s2", threshold=2, cooldown_sec=1000),
    )
    for query in ("a", "b", "c"):
        assert await provider.search(query, limit=5) == []
    assert provider.breaker.state == "closed"


async def test_a_search_asks_only_the_sources_named_for_each_query() -> None:
    first, second = StubProvider("openalex"), StubProvider("arxiv")
    search = MultiSourceSearch([first, second], inter_query_delay=0, sleep=no_sleep)
    report = await search.search(
        ["q1", "q2"], limit=5, sources={"q1": ["openalex"], "q2": ["arxiv"]}
    )
    assert first.calls == ["q1"] and second.calls == ["q2"]
    assert report.per_query == {"q1": {"openalex": 0}, "q2": {"arxiv": 0}}
    # positive control: without the argument every source is asked for every query
    await search.search(["q3"], limit=5)
    assert first.calls[-1] == second.calls[-1] == "q3"


async def test_a_search_closes_the_client_it_made_and_not_one_it_was_given() -> None:
    made = build_literature(HypothesisSettings(literature_sources=["crossref"]))
    client = made._providers[0]._client  # type: ignore[attr-defined]
    assert not client.is_closed  # positive control: it is open until it is closed
    await made.aclose()
    assert client.is_closed
    given = client_for(lambda _request: httpx.Response(200))
    await build_literature(
        HypothesisSettings(literature_sources=["crossref"]), client=given
    ).aclose()
    assert not given.is_closed


def _run(run_id: str) -> SimpleNamespace:
    return SimpleNamespace(run_id=run_id, settings=HypothesisSettings())


async def test_a_run_keeps_one_search_until_it_is_closed() -> None:
    made: list[MultiSourceSearch] = []

    def factory(_ctx: Any, _settings: HypothesisSettings) -> MultiSourceSearch:
        made.append(MultiSourceSearch([StubProvider("openalex")], close=_closer(made)))
        return made[-1]

    closed: list[int] = []

    def _closer(_made: list[MultiSourceSearch]) -> Any:
        async def close() -> None:
            closed.append(len(_made))

        return close

    kit = Kit(literature=factory)
    first = kit.literature_of(_run("a"))  # type: ignore[arg-type]
    assert kit.literature_of(_run("a")) is first  # type: ignore[arg-type]
    assert kit.literature_of(_run("b")) is not first  # type: ignore[arg-type]
    await kit.close_literature("a")
    assert closed == [2]
    assert kit.literature_of(_run("a")) is not first  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("last", "fails", "closes"),
    [(False, False, False), (True, False, True), (False, True, True), (True, True, True)],
)
async def test_the_search_closes_when_the_run_ends_or_stops(last, fails, closes) -> None:
    closed: list[str] = []

    class _Kit:
        async def close_literature(self, run_id: str) -> None:
            closed.append(run_id)

    async def work(_ctx: Any) -> str:
        if fails:
            raise RuntimeError("stopped")
        return "done"

    step = Step("work", "Work", Phase.drafting, work)
    wrapped = _closes_search(step, _Kit(), last)  # type: ignore[arg-type]
    ctx = SimpleNamespace(run_id="r")
    if fails:
        with pytest.raises(RuntimeError):
            await wrapped.run(ctx)  # type: ignore[arg-type]
    else:
        assert await wrapped.run(ctx) == "done"  # type: ignore[arg-type]
    assert closed == (["r"] if closes else [])


async def test_a_quota_that_resets_much_later_stops_further_requests() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, headers={"Retry-After": "62378"})

    provider = OpenAlexProvider(client_for(handler), sleep=no_sleep, min_interval=0)
    with pytest.raises(ProviderError, match="Retry-After 62378s too long"):
        await provider.search("q", limit=5)
    for _ in range(5):
        with pytest.raises(ProviderError, match="circuit breaker open"):
            await provider.search("another query", limit=5)
    assert calls["n"] == 1  # asked once; the later queries never reach the server


def test_a_breaker_opened_for_a_long_wait_stays_open(monkeypatch: pytest.MonkeyPatch) -> None:
    now = {"t": 1000.0}
    monkeypatch.setattr(
        "logos_hypothesis.literature.providers.http.time.monotonic", lambda: now["t"]
    )
    breaker = CircuitBreaker("x", cooldown_sec=120)
    breaker.open_for(3600)
    now["t"] += 600
    assert not breaker.allow()
    now["t"] += 3000
    assert breaker.allow() and breaker.state == "half_open"


def test_circuit_breaker_recovers_after_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    now = {"t": 0.0}
    monkeypatch.setattr(
        "logos_hypothesis.literature.providers.http.time.monotonic", lambda: now["t"]
    )
    breaker = CircuitBreaker("x", threshold=1, cooldown_sec=10)
    assert breaker.on_failure() is True and not breaker.allow()
    now["t"] = 11.0
    assert breaker.allow() and breaker.state == "half_open"
    breaker.on_success()
    assert breaker.state == "closed"


# -- MultiSourceSearch -----------------------------------------------------------


class StubProvider:
    def __init__(self, name: str, papers: list[Paper] | None = None, error: str = "") -> None:
        self.name = name
        self._papers = papers or []
        self._error = error
        self.calls: list[str] = []

    async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]:
        self.calls.append(query)
        if self._error:
            raise ProviderError(self._error)
        return self._papers


def paper(title: str, provider: str, doi: str = "", cites: int = 0) -> Paper:
    from logos_hypothesis.literature.models import SourceRecord

    return Paper(
        paper_id="",
        title=title,
        doi=doi,
        citation_count=cites,
        source_records=(
            SourceRecord(provider, f"{provider}-{title[:4]}", "", "2026-01-01T00:00:00+00:00"),
        ),
    )


class LookupStub:
    """A source that looks a DOI up, behind its own circuit breaker."""

    def __init__(self, name: str, breaker: CircuitBreaker, papers: dict[str, Paper]) -> None:
        self.name = name
        self.breaker = breaker
        self._papers = papers
        self.asked: list[str] = []

    async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]:
        return []

    async def lookup(self, doi: str) -> list[Paper]:
        self.asked.append(doi)
        return [self._papers[doi]] if doi in self._papers else []


async def test_a_lookup_skips_a_source_whose_breaker_is_open_and_spends_no_wait_on_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = {"t": 0.0}
    monkeypatch.setattr(
        "logos_hypothesis.literature.providers.http.time.monotonic", lambda: now["t"]
    )
    limited = CircuitBreaker("openalex", cooldown_sec=120)
    limited.open_for(3600)  # a daily quota that ran out
    first = LookupStub("openalex", limited, {})
    found = {d: paper(f"Paper {d}", "crossref", d) for d in ("10.1/a", "10.1/b", "10.1/c")}
    second = LookupStub("crossref", CircuitBreaker("crossref"), found)
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    search = MultiSourceSearch([first, second], inter_query_delay=1.0, sleep=sleep)
    report = await search.lookup(["10.1/a", "10.1/b", "10.1/c"])
    assert first.asked == [] and second.asked == ["10.1/a", "10.1/b", "10.1/c"]
    assert [p.doi for p in report.papers] == ["10.1/a", "10.1/b", "10.1/c"]
    assert waits == [1.0, 1.0]  # one wait between each two requests sent, none for the skipped
    assert report.per_source["openalex"].errors == ["not asked: circuit breaker open"]
    assert limited.state == "open"  # skipping never moves the breaker to half-open
    # once the breaker has cooled down, the source is asked again
    now["t"] += 3601
    await search.lookup(["10.1/d"])
    assert first.asked == ["10.1/d"]


class BatchStub(LookupStub):
    """A source that also looks many DOIs up in one request."""

    LOOKUP_BATCH = 2

    def __init__(self, name: str, breaker: CircuitBreaker, papers: dict[str, Paper]) -> None:
        super().__init__(name, breaker, papers)
        self.batches: list[list[str]] = []

    async def lookup_many(self, dois: list[str]) -> list[Paper]:
        self.batches.append(list(dois))
        return [self._papers[d] for d in dois if d in self._papers]


async def test_a_lookup_asks_a_batch_source_once_per_batch_and_the_next_source_for_the_rest():
    dois = ["10.1/a", "10.1/B", "10.1/c", "10.1/d", "10.1/e"]
    # the batch source answers with its own spelling of the DOI; the match ignores case
    first = BatchStub(
        "openalex",
        CircuitBreaker("openalex"),
        {d: paper(f"Paper {d}", "openalex", d.lower()) for d in ("10.1/a", "10.1/B", "10.1/d")},
    )
    second = LookupStub(
        "semantic_scholar",
        CircuitBreaker("semantic_scholar"),
        {"10.1/c": paper("Paper c", "semantic_scholar", "10.1/c")},
    )
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    search = MultiSourceSearch([first, second], inter_query_delay=1.0, sleep=sleep)
    report = await search.lookup(dois)

    assert first.batches == [["10.1/a", "10.1/B"], ["10.1/c", "10.1/d"], ["10.1/e"]]
    assert first.asked == []  # never one request per DOI
    assert second.asked == ["10.1/c", "10.1/e"]  # only what the first had no record of
    assert [p.doi for p in report.papers] == ["10.1/a", "10.1/b", "10.1/c", "10.1/d"]
    assert waits == [1.0] * 4  # five requests sent, one wait between each two


async def test_openalex_looks_many_dois_up_in_one_filtered_request() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=OPENALEX_PAYLOAD)

    provider = OpenAlexProvider(client_for(handler), sleep=no_sleep, min_interval=0)
    papers = await provider.lookup_many(["10.1000/abc", "10.2/x,y", "10.3/z"])

    assert len(seen) == 1
    params = dict(seen[0].url.params)
    # a DOI with a comma would split the filter, so it is not asked
    assert params["filter"] == "doi:https://doi.org/10.1000/abc|https://doi.org/10.3/z"
    assert params["per_page"] == "2"
    assert papers[0].doi == "10.1000/abc" and papers[0].abstract == "Sleep helps exams"


async def test_the_sources_of_a_search_answer_side_by_side_and_keep_the_query_order() -> None:
    started = asyncio.Event()

    class Waiting(StubProvider):
        async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]:
            await asyncio.wait_for(started.wait(), timeout=1)  # only if the other runs meanwhile
            return await super().search(query, limit=limit, year_min=year_min)

    class Starting(StubProvider):
        async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]:
            started.set()
            return await super().search(query, limit=limit, year_min=year_min)

    first = Waiting("openalex", [paper("From openalex", "openalex", "10.1/o")])
    second = Starting("arxiv", [paper("From arxiv", "arxiv", "10.1/x")])
    report = await MultiSourceSearch([first, second], inter_query_delay=0, sleep=no_sleep).search(
        ["q1", "q2"], limit=5
    )
    assert first.calls == second.calls == ["q1", "q2"]
    assert list(report.per_query) == ["q1", "q2"]
    assert list(report.ranked["q1"]) == ["openalex", "arxiv"]


async def test_per_source_errors_are_recorded_and_other_sources_still_answer() -> None:
    good = StubProvider("openalex", [paper("Sleep and exams", "openalex", "10.1/a")])
    bad = StubProvider("semantic_scholar", error="semantic_scholar: HTTP 429")
    search = MultiSourceSearch([good, bad], inter_query_delay=0, sleep=no_sleep)
    report = await search.search(["q1", "q2"], limit=5)

    assert [p.title for p in report.papers] == ["Sleep and exams"]
    assert report.per_source["openalex"].papers == 2
    assert len(report.per_source["semantic_scholar"].errors) == 2
    assert report.per_query["q1"] == {"openalex": 1, "semantic_scholar": 0}
    assert report.errors and "429" in report.errors[0]


async def test_papers_without_a_title_are_dropped() -> None:
    provider = StubProvider("openalex", [paper("", "openalex"), paper("Real title", "openalex")])
    report = await MultiSourceSearch([provider], inter_query_delay=0, sleep=no_sleep).search(
        ["q"], limit=5
    )
    assert [p.title for p in report.papers] == ["Real title"]


async def test_cache_is_used_only_when_a_provider_fails(tmp_path: Path) -> None:
    cache = FileCache(tmp_path / "cache")
    working = StubProvider("openalex", [paper("Cached result", "openalex", "10.1/c")])
    await MultiSourceSearch([working], inter_query_delay=0, cache=cache, sleep=no_sleep).search(
        ["q"], limit=5
    )

    broken = StubProvider("openalex", error="openalex: HTTP 503")
    report = await MultiSourceSearch(
        [broken], inter_query_delay=0, cache=cache, sleep=no_sleep
    ).search(["q"], limit=5)
    assert [p.title for p in report.papers] == ["Cached result"]
    stats = report.per_source["openalex"]
    assert stats.served_from_cache == 1 and stats.errors  # the failure is still on record

    other = await MultiSourceSearch(
        [broken], inter_query_delay=0, cache=cache, sleep=no_sleep
    ).search(["other"], limit=5)
    assert other.papers == []


def test_build_literature_takes_keys_only_from_the_run_never_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("S2_API_KEY", "s2-env-secret")
    cfg = HypothesisSettings(literature_sources=["semantic_scholar", "arxiv"])
    search = build_literature(cfg, cache_root=Path("cache-root"), client=httpx.AsyncClient())
    names: list[Any] = [p.name for p in search._providers]
    assert names == ["semantic_scholar", "arxiv"]
    assert search._providers[0]._api_key == ""
    keyed = build_literature(
        cfg, client=httpx.AsyncClient(), api_keys={"semantic_scholar": "s2-run-key"}
    )
    assert keyed._providers[0]._api_key == "s2-run-key"


# A recorded Crossref answer: one work with a JATS abstract, one with no abstract and a year only.
CROSSREF_PAYLOAD = {
    "status": "ok",
    "message": {
        "total-results": 2,
        "items": [
            {
                "DOI": "10.1000/ABC.1",
                "title": ["Class   size and reading"],
                "author": [
                    {"given": "Ada", "family": "Lovelace", "affiliation": [{"name": "Uni"}]},
                    {"name": "Consortium"},
                ],
                "issued": {"date-parts": [[2019, 5, 7]]},
                "container-title": ["Journal of Education"],
                "is-referenced-by-count": 12,
                "abstract": (
                    "<jats:title>Abstract</jats:title><jats:p>Smaller classes raised scores "
                    "by 0.2 &amp; more.</jats:p>"
                ),
                "URL": "http://dx.doi.org/10.1000/abc.1",
            },
            {
                "DOI": "10.1000/abc.2",
                "title": ["Housing costs"],
                "issued": {"date-parts": [[2020]]},
            },
        ],
    },
}


async def test_crossref_parsing_request_shape_and_no_personal_address() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=CROSSREF_PAYLOAD)

    provider = CrossrefProvider(client_for(handler), sleep=no_sleep, min_interval=0)
    papers = await provider.search(
        "class size", limit=500, year_min=2015, published_before=date(2024, 1, 31)
    )

    request = seen[0]
    params = dict(request.url.params)
    assert params["rows"] == "100" and params["query"] == "class size"
    assert params["filter"] == "from-pub-date:2015,until-pub-date:2024-01-31"
    assert "mailto" not in params and "@" not in str(request.url)
    assert (
        "@" not in request.headers["user-agent"] and "mailto" not in request.headers["user-agent"]
    )
    first, second = papers
    assert first.title == "Class size and reading" and first.doi == "10.1000/abc.1"
    assert first.abstract == "Smaller classes raised scores by 0.2 & more."
    assert [a.name for a in first.authors] == ["Ada Lovelace", "Consortium"]
    assert first.venue == "Journal of Education" and first.citation_count == 12
    assert first.year == 2019 and first.published == "2019-05-07"
    assert first.source_records[0].provider == "crossref"
    assert second.abstract == "" and second.year == 2020 and second.published == ""


async def test_a_crossref_failure_is_a_failed_source_never_zero_hits() -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad filter")

    def no_list(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok", "message": {}})

    for handler in (broken, no_list):
        provider = CrossrefProvider(client_for(handler), sleep=no_sleep, min_interval=0)
        report = await MultiSourceSearch([provider], sleep=no_sleep).search(["q one"], limit=5)
        stats = report.per_source["crossref"]
        assert stats.errors and stats.papers == 0
        assert report.errors and report.errors[0].startswith("crossref: 'q one'")


async def test_a_crossref_record_without_abstract_has_none_and_is_counted_by_screening() -> None:
    provider = CrossrefProvider(
        client_for(lambda r: httpx.Response(200, json=CROSSREF_PAYLOAD)),
        sleep=no_sleep,
        min_interval=0,
    )
    report = await MultiSourceSearch([provider], sleep=no_sleep).search(["q"], limit=5)
    records = _new_records(report.papers, [], 1)
    assert sorted(bool(r.abstract) for r in records) == [False, True]
    assert report.per_query["q"] == {"crossref": 2}


def test_crossref_runs_by_default_and_needs_no_key() -> None:
    cfg = HypothesisSettings()
    assert "crossref" in cfg.literature_sources
    search = build_literature(cfg, client=httpx.AsyncClient())
    assert "crossref" in [p.name for p in search._providers]


async def test_openalex_reads_the_retraction_flag_and_asks_for_it() -> None:
    seen: list[httpx.Request] = []
    payload = {
        "results": [
            {"id": "https://openalex.org/W1", "title": "Retracted one", "is_retracted": True},
            {"id": "https://openalex.org/W2", "title": "Sound one", "is_retracted": False},
            {"id": "https://openalex.org/W3", "title": "No flag given"},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=payload)

    provider = OpenAlexProvider(client_for(handler), sleep=no_sleep, min_interval=0)
    papers = await provider.search("q", limit=5)
    assert "is_retracted" in seen[0].url.params["select"]
    assert {p.title: p.is_retracted for p in papers} == {
        "Retracted one": True,
        "Sound one": False,
        "No flag given": False,
    }
