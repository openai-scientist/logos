"""OpenAlex works search."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date
from typing import Any
from urllib.parse import quote

import httpx

from logos_hypothesis.literature.models import (
    Author,
    Paper,
    SourceRecord,
    normalise_doi,
)
from logos_hypothesis.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    RateSpacer,
    Sleep,
    request_with_retry,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://api.openalex.org/works"
MAX_PER_REQUEST = 50
_SELECT = (
    "id,title,authorships,publication_year,primary_location,"
    "cited_by_count,doi,ids,abstract_inverted_index,type,publication_date,is_retracted"
)


class OpenAlexProvider:
    name = "openalex"

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        email: str = "",
        api_key: str = "",
        timeout: float = 30.0,
        max_retries: int = 3,
        min_interval: float = 0.2,
        sleep: Sleep = asyncio.sleep,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._client = client
        self._email = email
        self._api_key = api_key
        self._timeout = timeout
        self._max_retries = max_retries
        self._sleep = sleep
        self._spacer = RateSpacer(min_interval, sleep)
        self.breaker = breaker or CircuitBreaker("openalex")

    async def _get(self, url: str, params: dict[str, Any]) -> Any:
        """The JSON body of one GET, with the shared retry, spacing and breaker."""
        params = dict(params)
        if self._email:
            params["mailto"] = self._email
        if self._api_key:
            params["api_key"] = self._api_key
        agent = (
            f"logos-hypothesis/0.1 (mailto:{self._email})"
            if self._email
            else "logos-hypothesis/0.1"
        )
        response = await request_with_retry(
            self._client,
            "GET",
            url,
            provider=self.name,
            params=params,
            headers={"Accept": "application/json", "User-Agent": agent},
            max_retries=self._max_retries,
            timeout=self._timeout,
            breaker=self.breaker,
            spacer=self._spacer,
            sleep=self._sleep,
        )
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError("openalex: invalid JSON response") from exc

    @staticmethod
    def _parse_results(body: Any) -> list[Paper]:
        results = body.get("results", []) if isinstance(body, dict) else []
        papers: list[Paper] = []
        for item in results if isinstance(results, list) else []:
            try:
                papers.append(parse_work(item))
            except (KeyError, TypeError, ValueError):
                logger.debug("skipping unparsable OpenAlex work %s", item.get("id", "?"))
        return papers

    async def search(
        self, query: str, *, limit: int, year_min: int = 0, published_before: date | None = None
    ) -> list[Paper]:
        params: dict[str, Any] = {
            "search": query,
            "per_page": str(min(limit, MAX_PER_REQUEST)),
            "select": _SELECT,
        }
        filters = []
        if year_min > 0:
            filters.append(f"from_publication_date:{year_min}-01-01")
        if published_before is not None:
            filters.append(f"to_publication_date:{published_before.isoformat()}")
        if filters:
            params["filter"] = ",".join(filters)
        return self._parse_results(await self._get(BASE_URL, params))

    async def lookup(self, doi: str) -> list[Paper]:
        """The work with this DOI: one paper, or none when OpenAlex has no record of it."""
        work = await self._get(f"{BASE_URL}/doi:{quote(doi, safe='')}", {"select": _SELECT})
        return self._parse_results({"results": [work]}) if isinstance(work, dict) else []

    async def lookup_id(self, work_id: str) -> list[Paper]:
        """The work with this OpenAlex id (``W123``): one paper, or none when there is no record."""
        work = await self._get(f"{BASE_URL}/{work_id}", {"select": _SELECT})
        return self._parse_results({"results": [work]}) if isinstance(work, dict) else []

    async def references(
        self, ref: str, *, limit: int, published_before: date | None = None
    ) -> list[Paper]:
        """The works ``ref`` cites. ``ref`` is an OpenAlex id (``W123``) or ``doi:<doi>``."""
        work = await self._get(f"{BASE_URL}/{ref}", {"select": "id,referenced_works"})
        cited = work.get("referenced_works") if isinstance(work, dict) else None
        ids = [_short_id(w) for w in cited or [] if isinstance(w, str)][:limit]
        if not ids:
            return []
        return await self._list(f"openalex:{'|'.join(ids)}", limit, published_before)

    async def citations(
        self, ref: str, *, limit: int, published_before: date | None = None
    ) -> list[Paper]:
        """The first page of the works that cite ``ref`` (an OpenAlex id or ``doi:<doi>``)."""
        if not ref.startswith("W"):  # the cites filter needs the OpenAlex id
            work = await self._get(f"{BASE_URL}/{ref}", {"select": "id"})
            ref = _short_id(str(work.get("id") or "")) if isinstance(work, dict) else ""
            if not ref:
                return []
        return await self._list(f"cites:{ref}", limit, published_before)

    async def _list(self, flt: str, limit: int, before: date | None) -> list[Paper]:
        if before is not None:
            flt += f",to_publication_date:{before.isoformat()}"
        params = {"filter": flt, "per_page": str(min(limit, MAX_PER_REQUEST)), "select": _SELECT}
        return self._parse_results(await self._get(BASE_URL, params))


def _short_id(openalex_id: str) -> str:
    """``https://openalex.org/W123`` -> ``W123``."""
    return openalex_id.rstrip("/").rsplit("/", 1)[-1]


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    words: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        words.extend((pos, word) for pos in positions)
    words.sort(key=lambda item: item[0])
    return " ".join(word for _, word in words)


def parse_work(item: dict[str, Any]) -> Paper:
    title = re.sub(r"\s+", " ", str(item.get("title") or "")).strip()
    authors = tuple(
        Author(
            name=str((a.get("author") or {}).get("display_name") or "Unknown"),
            affiliation=str(((a.get("institutions") or [{}])[0] or {}).get("display_name") or ""),
        )
        for a in item.get("authorships") or []
        if isinstance(a, dict)
    )
    source_info = (item.get("primary_location") or {}).get("source") or {}
    venue = str(source_info.get("display_name") or "").strip()
    if venue and re.match(r"^[a-z]{2,}\.[A-Z]{2}$", venue):
        venue = ""
    doi = normalise_doi(str(item.get("doi") or ""))
    ids = item.get("ids") or {}
    openalex_id = str(ids.get("openalex") or item.get("id") or "").strip()
    arxiv_id = ""
    match = re.search(r"(\d{4}\.\d{4,5})", str(ids.get("arxiv") or ""))
    if match:
        arxiv_id = match.group(1)
    if arxiv_id:
        url = f"https://arxiv.org/abs/{arxiv_id}"
    elif doi:
        url = f"https://doi.org/{doi}"
    else:
        url = openalex_id
    record = SourceRecord(provider="openalex", source_id=openalex_id, url=openalex_id or url)
    return Paper(
        paper_id="",
        title=title,
        authors=authors,
        year=int(item.get("publication_year") or 0),
        published=str(item.get("publication_date") or ""),
        abstract=reconstruct_abstract(item.get("abstract_inverted_index")),
        venue=venue,
        citation_count=int(item.get("cited_by_count") or 0),
        is_retracted=item.get("is_retracted") is True,
        doi=doi,
        arxiv_id=arxiv_id,
        url=url,
        source_records=(record,),
    )
