"""Multi-query, multi-provider search with per-source error recording and optional cache."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from logos_hypothesis.literature.dedup import deduplicate
from logos_hypothesis.literature.models import Paper, SearchReport, SourceStats
from logos_hypothesis.literature.providers.arxiv import BASE_URL as ARXIV_URL
from logos_hypothesis.literature.providers.arxiv import ArxivProvider
from logos_hypothesis.literature.providers.doi_registry import DoiRegistry
from logos_hypothesis.literature.providers.http import ProviderError
from logos_hypothesis.literature.providers.openalex import BASE_URL as OPENALEX_URL
from logos_hypothesis.literature.providers.openalex import OpenAlexProvider
from logos_hypothesis.literature.providers.semantic_scholar import BASE_URL as S2_URL
from logos_hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider
from logos_hypothesis.settings import HypothesisSettings

logger = logging.getLogger(__name__)

SOURCE_INFO: dict[str, tuple[str, str]] = {
    "openalex": ("OpenAlex", OPENALEX_URL),
    "semantic_scholar": ("Semantic Scholar", S2_URL),
    "arxiv": ("arXiv", ARXIV_URL),
}
#: Sources whose records carry no citation count: their 0 means unknown, not uncited.
NO_CITATION_COUNTS = frozenset({"arxiv"})
_MAX_STALE_SEC = 30 * 86400.0  # cached results are only a fallback when a provider fails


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
        registry: DoiRegistry | None = None,
    ) -> None:
        if not providers:
            raise ValueError("at least one literature provider is required")
        self._registry = registry
        self._providers = list(providers)
        self._delay = inter_query_delay
        self._cache = cache
        self._sleep = sleep
        self._published_before = published_before

    async def search(
        self,
        queries: list[str],
        *,
        limit: int,
        year_min: int = 0,
        published_before: date | None = None,
    ) -> SearchReport:
        """``published_before`` (inclusive) keeps papers dated on or before it; it defaults to the
        value the search was built with."""
        before = published_before or self._published_before
        report = SearchReport(per_source={p.name: SourceStats() for p in self._providers})
        collected: list[Paper] = []
        for index, query in enumerate(queries):
            if index > 0 and self._delay > 0:
                await self._sleep(self._delay)
            counts = report.per_query.setdefault(query, {})
            for provider in self._providers:
                papers = await self._query_provider(
                    provider, query, limit, year_min, before, report
                )
                counts[provider.name] = len(papers)
                collected.extend(papers)
        report.raw_count = len(collected)
        titled = [p for p in collected if p.title.strip()]
        report.dropped_without_title = len(collected) - len(titled)
        unique, removed = deduplicate(titled)
        unique.sort(key=lambda p: (p.citation_count, p.year), reverse=True)
        report.papers = unique
        report.duplicates_removed = removed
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

    async def expand(self, seeds: Sequence[Paper], *, per_seed: int) -> SearchReport:
        """The references and citing works of ``seeds`` (at most ``per_seed`` of each).

        A seed is looked up in OpenAlex by its OpenAlex id or DOI, else in Semantic Scholar by its
        id or DOI; a seed with neither (an arXiv-only paper) is skipped. A failed request is a
        gap in ``per_source[...].errors``."""
        before = self._published_before
        by_name = {p.name: p for p in self._providers}
        report = SearchReport(per_source={p.name: SourceStats() for p in self._providers})
        collected: list[Paper] = []
        calls = 0
        for seed in seeds:
            target = _seed_target(seed, by_name)
            if target is None:
                report.skipped.append(seed.paper_id or seed.title)
                continue
            provider, ref = target
            for edge in ("references", "citations"):
                if calls > 0 and self._delay > 0:
                    await self._sleep(self._delay)
                calls += 1
                fetch = _edge_call(provider, edge, ref, per_seed, before)
                key = f"{edge}:{ref}"
                papers = await self._guarded(provider.name, key, fetch, per_seed, 0, before, report)
                report.per_query.setdefault(key, {})[provider.name] = len(papers)
                collected.extend(papers)
        report.raw_count = len(collected)
        titled = [p for p in collected if p.title.strip()]
        report.dropped_without_title = len(collected) - len(titled)
        unique, removed = deduplicate(titled)
        unique.sort(key=lambda p: (p.citation_count, p.year), reverse=True)
        report.papers = unique
        report.duplicates_removed = removed
        return report

    async def lookup(self, dois: Sequence[str]) -> SearchReport:
        """The papers with these DOIs. Each DOI is asked of the providers in order until one has
        a record. A DOI no provider could give is in ``skipped``; why is in ``per_source`` errors
        (a 404 is such an error), so the caller can state the gap."""
        before = self._published_before
        report = SearchReport(per_source={p.name: SourceStats() for p in self._providers})
        finders = [p for p in self._providers if hasattr(p, "lookup")]
        calls = 0
        for doi in dois:
            found: list[Paper] = []
            for provider in finders:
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
            else:
                report.skipped.append(doi)
        report.raw_count = len(report.papers)
        return report

    async def title_of_doi(self, doi: str) -> str:
        """The title of the work with this DOI, from the DOI registry. Raises
        :class:`ProviderError` when it cannot be had."""
        if self._registry is None:
            raise ProviderError("doi_registry: not configured")
        return await self._registry.title(doi)

    async def lookup_id(self, provider: str, source_id: str) -> SearchReport:
        """The paper with this id in one provider's own scheme (an OpenAlex work id or a Semantic
        Scholar paper id). A provider that is not configured, or cannot look ids up, leaves the id
        in ``skipped``; a failed request is a gap in ``per_source[...].errors``, as in
        :meth:`lookup`."""
        before = self._published_before
        report = SearchReport(per_source={p.name: SourceStats() for p in self._providers})
        target = next((p for p in self._providers if p.name == provider), None)
        if target is None or not hasattr(target, "lookup_id"):
            report.skipped.append(source_id)
            return report
        fetch = _lookup_id_call(target, source_id)
        found = await self._guarded(provider, f"id:{source_id}", fetch, 1, 0, before, report)
        report.papers = found[:1]
        if not found:
            report.skipped.append(source_id)
        report.raw_count = len(report.papers)
        return report

    async def follow(
        self, seed: Paper, edge: Literal["references", "citations"], *, limit: int
    ) -> SearchReport:
        """One link direction of ``seed`` (at most ``limit`` works): what it cites, or what cites
        it. Resolves the seed like :meth:`expand`; a seed no provider can look up is in
        ``skipped``."""
        before = self._published_before
        report = SearchReport(per_source={p.name: SourceStats() for p in self._providers})
        target = _seed_target(seed, {p.name: p for p in self._providers})
        if target is None:
            report.skipped.append(seed.paper_id or seed.title)
            return report
        provider, ref = target
        key = f"{edge}:{ref}"
        fetch = _edge_call(provider, edge, ref, limit, before)
        papers = await self._guarded(provider.name, key, fetch, limit, 0, before, report)
        report.per_query.setdefault(key, {})[provider.name] = len(papers)
        report.raw_count = len(papers)
        titled = [p for p in papers if p.title.strip()]
        report.dropped_without_title = len(papers) - len(titled)
        report.papers, report.duplicates_removed = deduplicate(titled)
        report.papers.sort(key=lambda p: (p.citation_count, p.year), reverse=True)
        return report


def _lookup_call(provider: Any, doi: str) -> Callable[[], Awaitable[list[Paper]]]:
    async def fetch() -> list[Paper]:
        return await provider.lookup(doi)

    return fetch


def _lookup_id_call(provider: Any, source_id: str) -> Callable[[], Awaitable[list[Paper]]]:
    async def fetch() -> list[Paper]:
        return await provider.lookup_id(source_id)

    return fetch


def _edge_call(
    provider: Any, edge: str, ref: str, limit: int, before: date | None
) -> Callable[[], Awaitable[list[Paper]]]:
    async def fetch() -> list[Paper]:
        # OpenAlex filters by date in the request; Semantic Scholar's lists are filtered after.
        extra = {"published_before": before} if provider.name == "openalex" else {}
        return await getattr(provider, edge)(ref, limit=limit, **extra)

    return fetch


def _seed_target(seed: Paper, providers: Mapping[str, Any]) -> tuple[Any, str] | None:
    """The configured provider that can follow ``seed``'s links, with the id it understands."""
    records = {r.provider: r.source_id for r in seed.source_records if r.source_id}
    openalex = providers.get("openalex")
    if openalex is not None:
        if records.get("openalex"):
            return openalex, records["openalex"].rstrip("/").rsplit("/", 1)[-1]
        if seed.doi:
            return openalex, f"doi:{seed.doi}"
    s2 = providers.get("semantic_scholar")
    if s2 is not None:
        if records.get("semantic_scholar"):
            return s2, records["semantic_scholar"]
        if seed.doi:
            return s2, f"DOI:{seed.doi}"
    return None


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
        registry=DoiRegistry(
            http,
            timeout=settings.literature_timeout_sec,
            max_retries=settings.literature_max_retries,
            sleep=sleep,
        ),
    )
