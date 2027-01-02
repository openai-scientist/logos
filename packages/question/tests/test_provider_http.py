"""A source whose quota resets much later is not asked again, and says when it resets."""

import asyncio

import httpx
import pytest

from logos_question.literature.providers.crossref import CrossrefProvider
from logos_question.literature.providers.europepmc import EuropePmcProvider
from logos_question.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    request_with_retry,
)
from logos_question.literature.providers.semantic_scholar import SemanticScholarProvider
from logos_question.literature.search import MultiSourceSearch


def test_a_spent_daily_quota_stops_the_source_at_once_and_says_when_it_resets():
    asked = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url)
        # a short Retry-After beside a quota that resets hours later: the reset wins
        return httpx.Response(429, headers={"Retry-After": "1", "X-RateLimit-Reset": "44966"})

    async def go() -> None:
        breaker = CircuitBreaker("openalex")
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            with pytest.raises(ProviderError, match=r"no API key configured.*resets in 12\.5 h"):
                await request_with_retry(
                    client, "GET", "https://x.test/works", provider="openalex",
                    breaker=breaker, keyed=False,
                )  # fmt: skip
        assert breaker.blocks

    asyncio.run(go())
    assert len(asked) == 1  # no retry spent on a quota that resets hours later


@pytest.mark.parametrize(
    "answer",
    [
        lambda: httpx.Response(400, text="bad filter"),
        lambda: httpx.Response(200, json={"status": "ok", "message": {}}),
    ],
)
async def test_a_crossref_failure_is_a_failed_source_never_zero_hits(answer):
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: answer()))

    async def no_sleep(_: float) -> None:
        return None

    provider = CrossrefProvider(client, sleep=no_sleep, min_interval=0)
    report = await MultiSourceSearch([provider], sleep=no_sleep).search(["q one"], limit=5)
    stats = report.per_source["crossref"]
    assert stats.errors and stats.papers == 0
    assert report.errors and report.errors[0].startswith("crossref: 'q one'")


async def test_europe_pmc_gives_the_abstract_in_plain_text_and_where_the_whole_text_is():
    asked = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.params["query"])
        return httpx.Response(200, json={"resultList": {"result": [
            {"id": "123", "source": "MED", "doi": "10.1/A", "pmcid": "PMC77", "isOpenAccess": "Y",
             "title": "Salt &amp; sleep.", "authorString": "Le A, Tran B.", "pubYear": "2019",
             "abstractText": "<h4>Methods</h4>We asked.", "citedByCount": 4,
             "pubTypeList": {"pubType": ["Retracted Publication", "Journal Article"]}},
            {"id": "124", "source": "MED", "title": "Closed work", "pmcid": "PMC78",
             "isOpenAccess": "N"},
        ]}})  # fmt: skip

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    one, closed = await EuropePmcProvider(client, min_interval=0).search(
        "salt", limit=5, year_min=2010
    )
    assert (one.title, one.abstract, one.doi) == ("Salt & sleep", "Methods We asked.", "10.1/a")
    assert one.is_retracted and [a.name for a in one.authors] == ["Le A", "Tran B"]
    assert one.oa_urls[0].endswith("/PMC77/fullTextXML") and closed.oa_urls == ()
    assert "2010-01-01" in asked[0]


async def test_abstracts_of_many_dois_are_asked_in_one_request():
    asked = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if "ebi.ac.uk" in request.url.host:
            return httpx.Response(200, json={"resultList": {"result": []}})
        return httpx.Response(200, json=[
            None, {"paperId": "p", "title": "T", "abstract": "A.",
                   "externalIds": {"DOI": "10.1/A"}},
        ])  # fmt: skip

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    both = [kind(client, min_interval=0) for kind in (EuropePmcProvider, SemanticScholarProvider)]
    search = MultiSourceSearch(both, inter_query_delay=0)
    report = await search.lookup(["10.1/a", "10.1/b"])
    assert [(p.doi, p.abstract) for p in report.papers] == [("10.1/a", "A.")]
    first, second = asked
    assert first.url.params["query"] == 'DOI:"10.1/a" OR DOI:"10.1/b"'
    assert second.method == "POST" and b"DOI:10.1/b" in second.content
