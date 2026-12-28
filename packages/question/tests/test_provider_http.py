"""A source whose quota resets much later is not asked again, and says when it resets."""

import asyncio

import httpx
import pytest

from logos_question.literature.providers.crossref import CrossrefProvider
from logos_question.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    request_with_retry,
)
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


async def test_crossref_looks_a_doi_up_under_the_doi_and_nothing_else():
    def answer(request: httpx.Request) -> httpx.Response:
        assert request.url.params["filter"] == "doi:10.1016/j.ejor.2021.06.053"
        work = {"DOI": "10.1016/j.ejor.2021.06.053", "title": ["The journal's own title"]}
        return httpx.Response(200, json={"message": {"items": [work]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        crossref = CrossrefProvider(client, min_interval=0)
        (found,) = await crossref.lookup("10.1016/J.EJOR.2021.06.053")
    assert found.title == "The journal's own title"
