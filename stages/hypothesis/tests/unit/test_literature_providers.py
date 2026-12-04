from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from logos_hypothesis.literature.providers.crossref import CrossrefProvider
from logos_hypothesis.literature.search import MultiSourceSearch, build_literature
from logos_hypothesis.settings import HypothesisSettings

Handler = Callable[[httpx.Request], httpx.Response]


async def no_sleep(_: float) -> None:
    return None


def client_for(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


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


async def test_a_source_past_its_wait_is_recorded_and_does_not_hold_the_others() -> None:
    import asyncio

    class Slow:
        name = "slow"

        async def search(self, query: str, **_: Any) -> list[Any]:
            await asyncio.sleep(30)
            return []

    class Quick:
        name = "quick"

        async def search(self, query: str, **_: Any) -> list[Any]:
            return []

    search = MultiSourceSearch([Slow(), Quick()], inter_query_delay=0, source_wait=0.05)
    report = await asyncio.wait_for(search.search(["a b", "c d"], limit=5), timeout=5)
    assert [
        e.split(": ", 1)[1].startswith("not answered") for e in report.per_source["slow"].errors
    ] == [True, True]
    assert report.per_source["quick"].errors == []
