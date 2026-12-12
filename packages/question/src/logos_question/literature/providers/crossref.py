"""Crossref works search: a source with no key that covers every field."""

from __future__ import annotations

import asyncio
import html
import logging
import re
from datetime import date
from typing import Any

import httpx

from logos_question.literature.models import (
    Author,
    Paper,
    SourceRecord,
    normalise_doi,
)
from logos_question.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    RateSpacer,
    Sleep,
    request_with_retry,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://api.crossref.org/works"
MAX_PER_REQUEST = 100
_SELECT = (
    "DOI,title,author,issued,container-title,is-referenced-by-count,abstract,URL,"
    "volume,issue,page,type"
)
#: A generic client name. No person's address is sent, so the request uses the public pool.
USER_AGENT = "logos-hypothesis/0.1 (+https://github.com/openai-scientist/logos)"
_TAG = re.compile(r"<[^>]+>")


class CrossrefProvider:
    name = "crossref"
    #: The public pool (no contact address sent) allows 5 requests a second and one at a time.
    concurrency = 1

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        timeout: float = 30.0,
        max_retries: int = 3,
        min_interval: float = 0.2,
        sleep: Sleep = asyncio.sleep,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._max_retries = max_retries
        self._sleep = sleep
        self._spacer = RateSpacer(min_interval, sleep)
        self.breaker = breaker or CircuitBreaker("crossref")

    async def _get(self, params: dict[str, Any]) -> Any:
        """The JSON body of one GET, with the shared retry, spacing and breaker."""
        response = await request_with_retry(
            self._client,
            "GET",
            BASE_URL,
            provider=self.name,
            params=params,
            headers={"Accept": "application/json", "User-Agent": USER_AGENT},
            max_retries=self._max_retries,
            timeout=self._timeout,
            breaker=self.breaker,
            spacer=self._spacer,
            sleep=self._sleep,
        )
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError("crossref: invalid JSON response") from exc

    async def search(
        self, query: str, *, limit: int, year_min: int = 0, published_before: date | None = None
    ) -> list[Paper]:
        params: dict[str, Any] = {
            "query": query,
            "rows": str(min(limit, MAX_PER_REQUEST)),
            "select": _SELECT,
        }
        filters = []
        if year_min > 0:
            filters.append(f"from-pub-date:{year_min}")
        if published_before is not None:
            filters.append(f"until-pub-date:{published_before.isoformat()}")
        if filters:
            params["filter"] = ",".join(filters)
        body = await self._get(params)
        message = body.get("message") if isinstance(body, dict) else None
        items = message.get("items") if isinstance(message, dict) else None
        if not isinstance(items, list):
            # An answer without a list of works is a failed request, never zero hits.
            raise ProviderError("crossref: response has no list of works")
        return _parsed(items)

    async def lookup(self, doi: str) -> list[Paper]:
        """The work registered under ``doi``. Most DOIs are registered here, so this record is
        what the DOI resolves to: another index may carry a preprint's title under it."""
        params = {"filter": f"doi:{normalise_doi(doi)}", "rows": "1", "select": _SELECT}
        body = await self._get(params)
        message = body.get("message") if isinstance(body, dict) else None
        items = message.get("items") if isinstance(message, dict) else None
        if not isinstance(items, list):
            raise ProviderError("crossref: response has no list of works")
        return _parsed(items[:1])


def _parsed(items: list[Any]) -> list[Paper]:
    """The works that parse; one that does not is skipped, never a failed request."""
    papers: list[Paper] = []
    for item in items:
        try:
            papers.append(parse_work(item))
        except (AttributeError, KeyError, TypeError, ValueError):
            logger.debug("skipping unparsable Crossref work")
    return papers


def clean_abstract(raw: str) -> str:
    """Crossref abstracts are JATS markup: drop the tags and the leading ``Abstract`` label."""
    text = html.unescape(_TAG.sub(" ", raw))
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^abstract\b[:.]?\s*", "", text, flags=re.IGNORECASE)


def _first(value: Any) -> str:
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value or "")


def _author(raw: Any) -> Author | None:
    """The author as Crossref names them, or None for an entry that names nobody."""
    if not isinstance(raw, dict):
        return None
    given, family = str(raw.get("given") or ""), str(raw.get("family") or "")
    name = " ".join(part for part in (given, family) if part) or str(raw.get("name") or "").strip()
    if not name:
        return None
    return Author(
        name=name, affiliation=str(((raw.get("affiliation") or [{}])[0] or {}).get("name") or "")
    )


def parse_work(item: dict[str, Any]) -> Paper:
    title = re.sub(r"\s+", " ", _first(item.get("title"))).strip()
    authors = tuple(a for a in map(_author, item.get("author") or []) if a is not None)
    parts = ((item.get("issued") or {}).get("date-parts") or [[]])[0] or []
    year = int(parts[0]) if parts and parts[0] else 0
    published = ""
    if len(parts) >= 3 and parts[1] and parts[2]:
        published = date(int(parts[0]), int(parts[1]), int(parts[2])).isoformat()
    doi = normalise_doi(str(item.get("DOI") or ""))
    url = f"https://doi.org/{doi}" if doi else str(item.get("URL") or "")
    record = SourceRecord(provider="crossref", source_id=doi, url=url)
    return Paper(
        paper_id="",
        title=title,
        authors=authors,
        year=year,
        published=published,
        abstract=clean_abstract(str(item.get("abstract") or "")),
        venue=_first(item.get("container-title")).strip(),
        citation_count=int(item.get("is-referenced-by-count") or 0),
        volume=str(item.get("volume") or "").strip(),
        issue=str(item.get("issue") or "").strip(),
        pages=str(item.get("page") or "").strip(),
        pub_type=str(item.get("type") or "").strip(),
        doi=doi,
        url=url,
        source_records=(record,),
    )
