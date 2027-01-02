"""Multi-query, multi-provider search with per-source error recording."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from itertools import zip_longest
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
from logos_question.literature.providers.europepmc import EuropePmcProvider
from logos_question.literature.providers.http import ProviderError
from logos_question.literature.providers.openalex import OpenAlexProvider
from logos_question.literature.providers.semantic_scholar import SemanticScholarProvider

#: The error a lookup records once for a provider it did not ask because its breaker is open.
_BLOCKED = "not asked: circuit breaker open"
#: The error a query records when its source used the whole wait of a search call: the other
#: sources are not held for it, and the query is asked again in a later round like a rate limit.
WAIT_SPENT = (
    "not answered: the technical safety limit on this source's time in one search call was reached"
)


class Provider(Protocol):
    name: str

    async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]: ...


def in_turn[T](ranked: Mapping[str, Mapping[str, Sequence[T]]]) -> list[T]:
    """The answers (query -> source -> papers) in the order the sources gave them, taken in turn:
    the first of every source for every query, then the second of each, and so on."""
    answers = [papers for by_source in ranked.values() for papers in by_source.values()]
    return [paper for row in zip_longest(*answers) for paper in row if paper is not None]


class MultiSourceSearch:
    """Implements :class:`LiteraturePort` over a list of providers."""

    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        inter_query_delay: float = 1.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        close: Callable[[], Awaitable[None]] | None = None,
        source_wait: float = 0.0,
    ) -> None:
        if not providers:
            raise ValueError("at least one literature provider is required")
        self._providers = list(providers)
        self._delay = inter_query_delay
        self._sleep = sleep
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
        sources: Mapping[str, Collection[str]] | None = None,
    ) -> SearchReport:
        """``sources`` names the sources to ask for each query, and a source it does not name for a
        query is not asked and not reported; None asks them all. The sources run side by side,
        and a source sends up to its documented number of requests at once (``concurrency``),
        each source keeping its own spacing and breaker. The answers are put together in query
        order, so the result is the same as asking one after another, and the papers stand in the
        sources' own order, each source and each query in turn (``in_turn``).
        A source that is not asked (``skipped``) is stated once, not once for each string."""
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
                            self._query_provider(provider, query, limit, year_min, report),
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

        await asyncio.gather(*(ask(p) for p in asked))
        for query in queries:
            counts = report.per_query.setdefault(query, {})
            for provider in asked:
                if (papers := answers.get((query, provider.name))) is None:
                    continue
                counts[provider.name] = len(papers)
                report.ranked.setdefault(query, {})[provider.name] = papers
        report.papers = deduplicate(p for p in in_turn(report.ranked) if p.title.strip())
        return report

    async def _query_provider(
        self,
        provider: Provider,
        query: str,
        limit: int,
        year_min: int,
        report: SearchReport,
    ) -> list[Paper]:
        async def fetch() -> list[Paper]:
            return await provider.search(query, limit=limit, year_min=year_min)

        return await self._guarded(provider.name, query, fetch, report)

    async def _guarded(
        self,
        name: str,
        key: str,
        fetch: Callable[[], Awaitable[list[Paper]]],
        report: SearchReport,
    ) -> list[Paper]:
        """One provider request: a failure is recorded, never raised."""
        stats = report.per_source[name]
        stats.requests += 1
        try:
            papers = await fetch()
        except ProviderError as exc:
            stats.errors.append(f"{key!r}: {exc}")
            return []
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            stats.errors.append(f"{key!r}: unexpected {type(exc).__name__}")
            return []
        stats.papers += len(papers)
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
        (``references`` or ``cited_by``) the papers of the first source that has any.
        Each request is a query named ``<direction>:<record id>`` in the report, like a search
        string, so the log and the screening treat the papers as any found by a search. ``only``
        names the sources that may be asked; None: all. ``report.held`` says how many papers the
        source has in that direction beside those it gave (most cited first)."""
        asked = [p for p in self._providers if only is None or p.name in only]
        report = SearchReport(per_source={p.name: SourceStats() for p in asked})
        report.ranked = {f"{direction}:{r}": {} for r, _ in seeds for direction in directions}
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
                if any(report.ranked[query].values()):
                    return

                async def fetch() -> list[Paper]:
                    papers, report.held[query] = await provider.related(doi, direction, limit)
                    return papers

                async with gate:
                    papers = await self._guarded(provider.name, query, fetch, report)
                report.per_query.setdefault(query, {})[provider.name] = len(papers)
                report.ranked[query][provider.name] = papers

            await asyncio.gather(
                *(one(r, d, direction) for r, d in seeds for direction in directions)
            )
        report.papers = deduplicate(p for p in in_turn(report.ranked) if p.title.strip())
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
            return await self._guarded(provider.name, key, fetch, report)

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
    literature_inter_query_delay_sec: float


def build_literature(
    settings: LiteratureSettings,
    *,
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
        elif name == "europepmc":
            providers.append(EuropePmcProvider(http, **common))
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
    return MultiSourceSearch(
        providers,
        inter_query_delay=settings.literature_inter_query_delay_sec,
        sleep=sleep,
        close=None if client is not None else http.aclose,
        source_wait=settings.literature_source_wait_sec,
    )
