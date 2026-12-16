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

from logos_question.literature.dedup import deduplicate, identify
from logos_question.literature.models import (
    Paper,
    SearchReport,
    SourceStats,
    normalise_doi,
)
from logos_question.literature.providers.arxiv import ArxivProvider
from logos_question.literature.providers.crossref import CrossrefProvider
from logos_question.literature.providers.http import ProviderError
from logos_question.literature.providers.openalex import OpenAlexProvider
from logos_question.literature.providers.semantic_scholar import SemanticScholarProvider

logger = logging.getLogger(__name__)

_MAX_STALE_SEC = 30 * 86400.0  # cached results are only a fallback when a provider fails
#: The error a lookup records once for a provider it did not ask because its breaker is open.
_BLOCKED = "not asked: circuit breaker open"
#: The error a query records when its source used the whole wait of a search call: the other
#: sources are not held for it, and the query is asked again in a later round like a rate limit.
WAIT_SPENT = (
    "not answered: the technical safety limit on this source's time in one search call was reached"
)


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
        source_wait: float = 0.0,
    ) -> None:
        if not providers:
            raise ValueError("at least one literature provider is required")
        self._providers = list(providers)
        self._delay = inter_query_delay
        self._cache = cache
        self._sleep = sleep
        self._published_before = published_before
        self._close = close
        self._source_wait = source_wait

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
        on_source: Callable[[str, Mapping[str, list[Paper]]], None] | None = None,
    ) -> SearchReport:
        """``on_source`` is told, as each source finishes its queries, the source and its papers
        for each query it was asked, so work that needs only those papers can start before the
        slowest source ends; it changes nothing in the report. ``published_before`` (inclusive)
        keeps papers dated on or before it; it defaults to the value the search was built with.
        ``sources`` names the sources to ask for each query, and a source it does not name for a
        query is not asked and not reported; None asks them all. The sources run side by side,
        and a source sends up to its documented number of requests at once (``concurrency``),
        each source keeping its own spacing and breaker. The answers are put together in query
        order, so the result is the same as asking one after another.
        A source that is not asked (``skipped``) is stated once, not once for each string."""
        before = published_before or self._published_before
        asked = [
            p
            for p in self._providers
            if sources is None or any(p.name in sources.get(q, ()) for q in queries)
        ]
        report = SearchReport(per_source={p.name: SourceStats() for p in asked})
        answers: dict[tuple[str, str], list[Paper]] = {}

        async def ask(provider: Provider) -> None:
            named = [q for q in queries if sources is None or provider.name in sources.get(q, ())]
            if not named:
                return
            started = time.monotonic()
            # Requests of one source go out together up to the number its documentation allows
            # at once; the provider's own spacing keeps them under its rate, so no pause is
            # added between two strings here.
            gate = asyncio.Semaphore(max(1, int(getattr(provider, "concurrency", 1))))
            spent = False

            async def one(query: str) -> None:
                nonlocal spent
                async with gate:
                    left = (
                        self._source_wait - (time.monotonic() - started)
                        if self._source_wait
                        else None
                    )
                    if left is not None and left <= 0:
                        report.per_source[provider.name].errors.append(f"{query!r}: {WAIT_SPENT}")
                        answers[(query, provider.name)] = []
                        spent = True
                        return
                    try:
                        answers[(query, provider.name)] = await asyncio.wait_for(
                            self._query_provider(provider, query, limit, year_min, before, report),
                            left,
                        )
                    except TimeoutError:
                        report.per_source[provider.name].errors.append(f"{query!r}: {WAIT_SPENT}")
                        answers[(query, provider.name)] = []
                        spent = True

            await asyncio.gather(*(one(q) for q in named))
            # a source that used up its time failed this search, as a throttled one does: its
            # breaker counts it once, so a source that keeps running out is not waited on again
            breaker = getattr(provider, "breaker", None)
            if spent and breaker is not None:
                breaker.on_failure()
            if on_source is not None:
                try:
                    on_source(
                        provider.name,
                        {
                            q: answers[(q, provider.name)]
                            for q in named
                            if (q, provider.name) in answers
                        },
                    )
                except Exception:  # noqa: BLE001 - early work never breaks the search
                    logger.warning("on_source failed for %s", provider.name, exc_info=True)

        await asyncio.gather(*(ask(p) for p in asked))
        collected: list[Paper] = []
        for query in queries:
            counts = report.per_query.setdefault(query, {})
            for provider in asked:
                if (papers := answers.get((query, provider.name))) is None:
                    continue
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

    async def chase(
        self,
        seeds: Sequence[tuple[str, str]],
        directions: Sequence[str],
        *,
        limit: int,
        only: Collection[str] | None = None,
    ) -> SearchReport:
        """The citations of the seeds, a (record id, DOI) each: for every direction
        (``references`` or ``cited_by``) the papers a source that can follow citations returns.
        Each request is a query named ``<direction>:<record id>`` in the report, like a search
        string, so the log and the screening treat the papers as any found by a search. ``only``
        names the sources that may be asked; None: all."""
        before = self._published_before
        asked = [p for p in self._providers if only is None or p.name in only]
        report = SearchReport(per_source={p.name: SourceStats() for p in asked})
        finders = [p for p in asked if hasattr(p, "related")]
        if not finders and asked:
            report.per_source[asked[0].name].errors.append(
                "no source of this review can follow citations"
            )
        for provider in finders:
            gate = asyncio.Semaphore(max(1, int(getattr(provider, "concurrency", 1))))

            async def one(
                record_id: str,
                doi: str,
                direction: str,
                provider: Any = provider,
                gate: asyncio.Semaphore = gate,
            ):
                query = f"{direction}:{record_id}"
                async with gate:
                    papers = await self._guarded(
                        provider.name,
                        query,
                        _related(provider, doi, direction, limit),
                        limit,
                        0,
                        before,
                        report,
                    )
                report.per_query.setdefault(query, {})[provider.name] = len(papers)
                report.ranked.setdefault(query, {})[provider.name] = papers
                report.papers.extend(papers)

            await asyncio.gather(
                *(one(r, d, direction) for r, d in seeds for direction in directions)
            )
        report.papers = deduplicate([p for p in report.papers if p.title.strip()])
        return report

    async def lookup(
        self, dois: Sequence[str], *, only: Collection[str] | None = None
    ) -> SearchReport:
        """The papers with these DOIs. Each DOI is asked of the providers in order until one has
        a record. A DOI no provider could give has no paper; why is in ``per_source`` errors (a
        404 is such an error), so the caller can state the gap. A provider whose circuit breaker
        is open is not asked, and the wait between requests comes only before a request sent:
        a quota that ran out would otherwise cost one wait per DOI and give nothing. A provider
        that can look up many DOIs in one request (``lookup_many``) is asked once per batch: a
        screening round asks for up to a few hundred DOIs, and one request each cost minutes.
        ``only`` names the sources that may be asked; None: all."""
        before = self._published_before
        asked = [p for p in self._providers if only is None or p.name in only]
        report = SearchReport(per_source={p.name: SourceStats() for p in asked})
        finders = [p for p in asked if hasattr(p, "lookup")]
        found: dict[str, Paper] = {}
        calls = 0

        async def ask(provider: Any, key: str, fetch: Callable[[], Awaitable[list[Paper]]]):
            nonlocal calls
            if calls > 0 and self._delay > 0:
                await self._sleep(self._delay)
            calls += 1
            return await self._guarded(provider.name, key, fetch, 1, 0, before, report)

        for provider in finders:
            batch = getattr(provider, "lookup_many", None)
            size = int(getattr(provider, "LOOKUP_BATCH", 0) or 0)
            todo = [d for d in dois if d not in found]
            if batch is not None and size > 0:
                for start in range(0, len(todo), size):
                    if self._blocked(provider, report):
                        break
                    chunk = todo[start : start + size]
                    papers = await ask(
                        provider, f"doi:{chunk[0]}+{len(chunk)}", _many(batch, chunk)
                    )
                    by_doi = {normalise_doi(p.doi): p for p in papers if p.doi}
                    for doi in chunk:
                        if (hit := by_doi.get(normalise_doi(doi))) is not None:
                            found[doi] = hit
                continue
            for doi in todo:
                if self._blocked(provider, report):
                    break
                papers = await ask(provider, f"doi:{doi}", _lookup_call(provider, doi))
                if papers:
                    found[doi] = papers[0]
        report.papers = identify(
            dataclasses.replace(found[d], doi=found[d].doi or d) for d in dois if d in found
        )
        return report

    async def registered(self, doi: str) -> Paper | None:
        """The record of the registrar of ``doi`` (Crossref), or None when it is not one of the
        providers, has no such DOI or cannot answer: a card then keeps what the search said."""
        registrar = next((p for p in self._providers if p.name == "crossref"), None)
        breaker = getattr(registrar, "breaker", None)
        if registrar is None or not doi or (breaker is not None and breaker.blocks):
            return None
        try:
            papers = await registrar.lookup(doi)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - a registrar that fails changes nothing
            return None
        return papers[0] if papers else None

    @staticmethod
    def _blocked(provider: Any, report: SearchReport) -> bool:
        """Whether the provider's circuit breaker is open; the first time in a row it says so in
        the errors of the source."""
        breaker = getattr(provider, "breaker", None)
        if breaker is None or not breaker.blocks:
            return False
        errors = report.per_source[provider.name].errors
        if not errors or errors[-1] != _BLOCKED:
            errors.append(_BLOCKED)
        return True


def _lookup_call(provider: Any, doi: str) -> Callable[[], Awaitable[list[Paper]]]:
    async def fetch() -> list[Paper]:
        return await provider.lookup(doi)

    return fetch


def _related(
    provider: Any, doi: str, direction: str, limit: int
) -> Callable[[], Awaitable[list[Paper]]]:
    async def fetch() -> list[Paper]:
        return await provider.related(doi, direction, limit)

    return fetch


def _many(
    batch: Callable[[list[str]], Awaitable[list[Paper]]], dois: list[str]
) -> Callable[[], Awaitable[list[Paper]]]:
    async def fetch() -> list[Paper]:
        return await batch(dois)

    return fetch


class LiteratureSettings(Protocol):
    """The settings the search reads; any object with these attributes will do."""

    literature_timeout_sec: float
    literature_max_retries: int
    literature_sources: Sequence[str]
    literature_source_wait_sec: float
    openalex_email: str
    literature_cache: bool
    literature_inter_query_delay_sec: float
    literature_published_before: Any


def build_literature(
    settings: LiteratureSettings,
    *,
    cache_root: Path | None = None,
    client: httpx.AsyncClient | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    api_keys: Mapping[str, str] | None = None,
) -> MultiSourceSearch:
    """Create the configured providers.

    ``api_keys`` maps a provider name to its key (the keys come with the run); no environment
    variable is read. A source with a key of its own asks with it; without one it asks at the
    public rate its documentation allows (Semantic Scholar), and a rate limit is asked again in a
    later round.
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
        source_wait=settings.literature_source_wait_sec,
    )
