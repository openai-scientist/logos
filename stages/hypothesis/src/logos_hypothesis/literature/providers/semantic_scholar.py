"""Semantic Scholar paper search with a circuit breaker for the free tier."""

from __future__ import annotations

import asyncio
import logging
from datetime import date
from typing import Any
from urllib.parse import quote

import httpx

from logos_hypothesis.literature.models import Author, Paper, SourceRecord, normalise_doi
from logos_hypothesis.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    RateSpacer,
    Sleep,
    request_with_retry,
)

logger = logging.getLogger(__name__)

PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper"
BASE_URL = f"{PAPER_URL}/search"
FIELDS = (
    "paperId,title,abstract,year,venue,citationCount,authors,externalIds,url,publicationDate,"
    "journal,publicationTypes,openAccessPdf"
)
MAX_PER_REQUEST = 100


class SemanticScholarProvider:
    name = "semantic_scholar"
    #: The free tier allows one request a second, so one at a time.
    concurrency = 1

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str = "",
        timeout: float = 30.0,
        max_retries: int = 3,
        min_interval: float | None = None,
        sleep: Sleep = asyncio.sleep,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._timeout = timeout
        self._max_retries = max_retries
        self._sleep = sleep
        interval = min_interval if min_interval is not None else (0.3 if api_key else 1.5)
        self._spacer = RateSpacer(interval, sleep)
        self.breaker = breaker or CircuitBreaker("semantic_scholar")

    async def _get(self, url: str, params: dict[str, Any]) -> Any:
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["x-api-key"] = self._api_key
        response = await request_with_retry(
            self._client,
            "GET",
            url,
            provider=self.name,
            params=params,
            headers=headers,
            max_retries=self._max_retries,
            timeout=self._timeout,
            breaker=self.breaker,
            spacer=self._spacer,
            sleep=self._sleep,
            keyed=bool(self._api_key),
        )
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError("semantic_scholar: invalid JSON response") from exc

    @staticmethod
    def _parse_items(items: Any) -> list[Paper]:
        papers: list[Paper] = []
        for item in items if isinstance(items, list) else []:
            try:
                papers.append(parse_paper(item))
            except (KeyError, TypeError, ValueError, AttributeError):
                logger.debug("skipping unparsable Semantic Scholar entry")
        return papers

    async def search(
        self, query: str, *, limit: int, year_min: int = 0, published_before: date | None = None
    ) -> list[Paper]:
        params: dict[str, Any] = {
            "query": query,
            "limit": str(min(limit, MAX_PER_REQUEST)),
            "fields": FIELDS,
        }
        if year_min > 0:
            params["year"] = f"{year_min}-"
        if published_before is not None:
            params["publicationDateOrYear"] = f":{published_before.isoformat()}"
        body = await self._get(BASE_URL, params)
        return self._parse_items(body.get("data", []) if isinstance(body, dict) else [])

    async def lookup(self, doi: str) -> list[Paper]:
        """The paper with this DOI: one paper, or none when Semantic Scholar has no record of it."""
        body = await self._get(f"{PAPER_URL}/DOI:{quote(doi, safe='')}", {"fields": FIELDS})
        return self._parse_items([body]) if isinstance(body, dict) else []


def parse_paper(item: dict[str, Any]) -> Paper:
    external = item.get("externalIds") or {}
    authors = tuple(
        Author(name=str(a.get("name")).strip())
        for a in item.get("authors") or []
        if isinstance(a, dict) and str(a.get("name") or "").strip()
    )
    journal = item.get("journal") or {}
    types = [str(t) for t in item.get("publicationTypes") or [] if t]
    source_id = str(item.get("paperId") or "")
    url = str(item.get("url") or "").strip()
    record = SourceRecord(provider="semantic_scholar", source_id=source_id, url=url)
    return Paper(
        oa_url=str((item.get("openAccessPdf") or {}).get("url") or "").strip(),
        paper_id="",
        title=str(item.get("title") or "").strip(),
        authors=authors,
        year=int(item.get("year") or 0),
        published=str(item.get("publicationDate") or ""),
        abstract=str(item.get("abstract") or "").strip(),
        venue=str(item.get("venue") or "").strip(),
        citation_count=int(item.get("citationCount") or 0),
        volume=str(journal.get("volume") or "").strip(),
        pages=str(journal.get("pages") or "").strip(),
        pub_type=types[0] if types else "",
        doi=normalise_doi(str(external.get("DOI") or "")),
        arxiv_id=str(external.get("ArXiv") or "").strip(),
        url=url,
        source_records=(record,),
    )
