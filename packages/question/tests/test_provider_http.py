"""A source whose quota resets much later is not asked again, and says when it resets."""

import asyncio

import httpx
import pytest

from logos_question.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    request_with_retry,
)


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
