"""Multi-query, multi-provider search with per-source error recording and optional cache."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import httpx

from logos_hypothesis.literature.dedup import deduplicate
from logos_hypothesis.literature.models import Paper, SearchReport, SourceStats
from logos_hypothesis.literature.providers.arxiv import ArxivProvider
from logos_hypothesis.literature.providers.crossref import CrossrefProvider
from logos_hypothesis.literature.providers.http import ProviderError
from logos_hypothesis.literature.providers.openalex import OpenAlexProvider
from logos_hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider
from logos_hypothesis.settings import HypothesisSettings

logger = logging.getLogger(__name__)

_MAX_STALE_SEC = 30 * 86400.0  # cached results are only a fallback when a provider fails
#: The error a lookup records once for a provider it did not ask because its breaker is open.
_BLOCKED = "not asked: circuit breaker open"


class Provider(Protocol):
    name: str

    async def search(
        self, query: str, *, limit: int, year_min: int = 0, published_before: date | None = None
    ) -> list[Paper]: ...


class FileCache:
    """Small JSON cache keyed by (provider, query, limit, year_min, published_before)."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def _path(
        self, provider: str, query: str, limit: int, year_min: int, before: date | None
    ) -> Path:
        raw = f"{provider}|{query.strip().lower()}|{limit}|{year_min}"
        if before is not None:  # a run without the filter keeps its old key
            raw += f"|{before.isoformat()}"
        return self._root / f"{hashlib.sha256(raw.encode()).hexdigest()[:20]}.json"

    def get(
        self, provider: str, query: str, limit: int, year_min: int, before: date | None = None
    ) -> list[Paper] | None:
        path = self._path(provider, query, limit, year_min, before)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if time.time() - float(data.get("timestamp", 0)) > _MAX_STALE_SEC:
            return None
        return [Paper.from_dict(p) for p in data.get("papers", []) if isinstance(p, dict)]

    def put(
        self,
        provider: str,
        query: str,
        limit: int,
        year_min: int,
        papers: list[Paper],
        before: date | None = None,
    ) -> None:
        path = self._path(provider, query, limit, year_min, before)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"timestamp": time.time(), "papers": [p.to_dict() for p in papers]}
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            logger.debug("literature cache write failed", exc_info=True)


class MultiSourceSearch:
    """Implements :class:`LiteraturePort` over a list of providers."""

    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        inter_query_delay: float = 1.0,
        cache: FileCache | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        published_before: date | None = None,
        close: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        if not providers:
            raise ValueError("at least one literature provider is required")
        self._providers = list(providers)
        self._delay = inter_query_delay
        self._cache = cache
        self._sleep = sleep
        self._published_before = published_before
        self._close = close

    async def aclose(self) -> None:
        """Close the HTTP client this search made; one it was given stays open for its owner."""
        if self._close is not None:
            await self._close()

    async def search(
        self,
        queries: list[str],
        *,
        limit: int,
        year_min: int = 0,
        published_before: date | None = None,
        sources: Mapping[str, Collection[str]] | None = None,
    ) -> SearchReport:
        """``published_before`` (inclusive) keeps papers dated on or before it; it defaults to the
        value the search was built with. ``sources`` names the sources to ask for each query, and
        a source it does not name for a query is not asked and not reported; None asks them all."""
        before = published_before or self._published_before
        report = SearchReport(per_source={p.name: SourceStats() for p in self._providers})
        collected: list[Paper] = []
        for index, query in enumerate(queries):
            if index > 0 and self._delay > 0:
                await self._sleep(self._delay)
            counts = report.per_query.setdefault(query, {})
            for provider in self._providers:
                if sources is not None and provider.name not in sources.get(query, ()):
                    continue
                papers = await self._query_provider(
                    provider, query, limit, year_min, before, report
                )
                counts[provider.name] = len(papers)
                report.ranked.setdefault(query, {})[provider.name] = papers
                collected.extend(papers)
        titled = [p for p in collected if p.title.strip()]
        unique = deduplicate(titled)
        unique.sort(key=lambda p: (p.citation_count, p.year), reverse=True)
        report.papers = unique
        return report

    async def _query_provider(
        self,
        provider: Provider,
        query: str,
        limit: int,
        year_min: int,
        before: date | None,
        report: SearchReport,
    ) -> list[Paper]:
        async def fetch() -> list[Paper]:
            # Only a dated search passes the argument, so a provider written without it still works.
            extra = {"published_before": before} if before else {}
            return await provider.search(query, limit=limit, year_min=year_min, **extra)

        return await self._guarded(provider.name, query, fetch, limit, year_min, before, report)

    async def _guarded(
        self,
        name: str,
        key: str,
        fetch: Callable[[], Awaitable[list[Paper]]],
        limit: int,
        year_min: int,
        before: date | None,
        report: SearchReport,
    ) -> list[Paper]:
        """One provider request: a failure is recorded (and served from the cache when possible),
        never raised."""
        stats = report.per_source[name]
        stats.requests += 1
        try:
            papers = await fetch()
            if before:
                papers = [p for p in papers if p.is_published_by(before)]
        except ProviderError as exc:
            stats.errors.append(f"{key!r}: {exc}")
            cached = self._cache.get(name, key, limit, year_min, before) if self._cache else None
            if cached:
                stats.served_from_cache += len(cached)
                stats.papers += len(cached)
                return cached
            return []
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            stats.errors.append(f"{key!r}: unexpected {type(exc).__name__}")
            return []
        stats.papers += len(papers)
        if self._cache:
            self._cache.put(name, key, limit, year_min, papers, before)
        return papers

    async def lookup(self, dois: Sequence[str]) -> SearchReport:
        """The papers with these DOIs. Each DOI is asked of the providers in order until one has
        a record. A DOI no provider could give has no paper; why is in ``per_source`` errors (a
        404 is such an error), so the caller can state the gap. A provider whose circuit breaker
        is open is not asked, and the wait between requests comes only before a request sent:
        a quota that ran out would otherwise cost one wait per DOI and give nothing."""
        before = self._published_before
        report = SearchReport(per_source={p.name: SourceStats() for p in self._providers})
        finders = [p for p in self._providers if hasattr(p, "lookup")]
        calls = 0
        for doi in dois:
            found: list[Paper] = []
            for provider in finders:
                breaker = getattr(provider, "breaker", None)
                if breaker is not None and breaker.blocks:
                    errors = report.per_source[provider.name].errors
                    if not errors or errors[-1] != _BLOCKED:
                        errors.append(_BLOCKED)
                    continue
                if calls > 0 and self._delay > 0:
                    await self._sleep(self._delay)
                calls += 1
                fetch = _lookup_call(provider, doi)
                key = f"doi:{doi}"
                found = await self._guarded(provider.name, key, fetch, 1, 0, before, report)
                if found:
                    break
            if found:
                report.papers.append(dataclasses.replace(found[0], doi=found[0].doi or doi))
        return report


def _lookup_call(provider: Any, doi: str) -> Callable[[], Awaitable[list[Paper]]]:
    async def fetch() -> list[Paper]:
        return await provider.lookup(doi)

    return fetch


def build_literature(
    settings: HypothesisSettings,
    *,
    cache_root: Path | None = None,
    client: httpx.AsyncClient | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    api_keys: Mapping[str, str] | None = None,
) -> MultiSourceSearch:
    """Create the configured providers.

    ``api_keys`` maps a provider name to its key (the keys come with the run). A source without
    an entry runs without a key; no environment variable is read.
    """
    http = client or httpx.AsyncClient(
        timeout=settings.literature_timeout_sec, follow_redirects=True
    )
    common: dict[str, Any] = {
        "timeout": settings.literature_timeout_sec,
        "max_retries": settings.literature_max_retries,
        "sleep": sleep,
    }
    providers: list[Provider] = []
    for name in settings.literature_sources:
        if name == "openalex":
            providers.append(
                OpenAlexProvider(
                    http,
                    email=settings.openalex_email,
                    api_key=(api_keys or {}).get("openalex", ""),
                    **common,
                )
            )
        elif name == "crossref":
            providers.append(CrossrefProvider(http, **common))
        elif name == "semantic_scholar":
            providers.append(
                SemanticScholarProvider(
                    http,
                    api_key=(api_keys or {}).get("semantic_scholar", ""),
                    **common,
                )
            )
        elif name == "arxiv":
            providers.append(ArxivProvider(http, **common))
    cache = (
        FileCache(cache_root / "literature") if settings.literature_cache and cache_root else None
    )
    return MultiSourceSearch(
        providers,
        inter_query_delay=settings.literature_inter_query_delay_sec,
        cache=cache,
        sleep=sleep,
        published_before=settings.literature_published_before,
        close=None if client is not None else http.aclose,
    )
