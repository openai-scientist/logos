"""OpenAlex works search."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any
from urllib.parse import quote

import httpx

from logos_question.literature.models import (
    Author,
    Paper,
    SourceRecord,
    normalise_doi,
    open_first,
)
from logos_question.literature.providers.europepmc import full_text_url
from logos_question.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    RateSpacer,
    Sleep,
    request_with_retry,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://api.openalex.org/works"
MAX_PER_REQUEST = 50
#: The most DOIs one lookup request asks; the filter allows 100, and 50 keeps the URL short.
LOOKUP_BATCH = 50
_SELECT = (
    "id,title,authorships,publication_year,primary_location,"
    "cited_by_count,doi,ids,abstract_inverted_index,type,is_retracted,biblio,"
    "open_access,best_oa_location,locations"
)


class OpenAlexProvider:
    name = "openalex"
    #: Requests in flight at once. OpenAlex documents 10 requests a second and no limit on
    #: concurrent ones; the spacer keeps the rate under half of that.
    concurrency = 4
    LOOKUP_BATCH = LOOKUP_BATCH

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
            keyed=bool(self._api_key),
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

    async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]:
        params: dict[str, Any] = {
            "search": query,
            "per_page": str(min(limit, MAX_PER_REQUEST)),
            "select": _SELECT,
        }
        if year_min > 0:
            params["filter"] = f"from_publication_date:{year_min}-01-01"
        return self._parse_results(await self._get(BASE_URL, params))

    async def related(self, doi: str, direction: str, limit: int) -> tuple[list[Paper], int]:
        """The works this work cites (``references``) or the works that cite it (``cited_by``),
        most cited first, and how many there are. The DOI is resolved to the OpenAlex id first; an
        unknown DOI gives none."""
        work = await self._get(f"{BASE_URL}/doi:{quote(doi, safe='')}", {"select": "id"})
        found = str(work.get("id") or "").rsplit("/", 1)[-1] if isinstance(work, dict) else ""
        if not found:
            return [], 0
        params = {
            "filter": (f"cited_by:{found}" if direction == "references" else f"cites:{found}"),
            "per_page": str(min(limit, MAX_PER_REQUEST)),
            "sort": "cited_by_count:desc",
            "select": _SELECT,
        }
        body = await self._get(BASE_URL, params)
        papers = self._parse_results(body)
        held = (body.get("meta") or {}).get("count") if isinstance(body, dict) else None
        return papers, int(held or len(papers))

    async def lookup(self, doi: str) -> list[Paper]:
        """The work with this DOI: one paper, or none when OpenAlex has no record of it."""
        work = await self._get(f"{BASE_URL}/doi:{quote(doi, safe='')}", {"select": _SELECT})
        return self._parse_results({"results": [work]}) if isinstance(work, dict) else []

    async def lookup_many(self, dois: list[str]) -> list[Paper]:
        """The works with these DOIs in one request: the DOI filter takes up to 100 values joined
        by ``|``. A DOI that holds ``|`` or ``,`` would split the filter and is not asked; one
        OpenAlex has no record of has no paper."""
        values = [d for d in dois if "|" not in d and "," not in d][:LOOKUP_BATCH]
        if not values:
            return []
        params = {
            "filter": "doi:" + "|".join(f"https://doi.org/{d}" for d in values),
            "per_page": str(len(values)),
            "select": _SELECT,
        }
        return self._parse_results(await self._get(BASE_URL, params))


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
            name=str((a.get("author") or {}).get("display_name")).strip(),
            affiliation=str(((a.get("institutions") or [{}])[0] or {}).get("display_name") or ""),
        )
        for a in item.get("authorships") or []
        if isinstance(a, dict) and str((a.get("author") or {}).get("display_name") or "").strip()
    )
    biblio = item.get("biblio") or {}
    first_page, last_page = (str(biblio.get(k) or "").strip() for k in ("first_page", "last_page"))
    pages = f"{first_page}-{last_page}" if first_page and last_page else first_page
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
    access = item.get("open_access") or {}
    places = [
        place
        for place in (item.get("best_oa_location"), *(item.get("locations") or []))
        if place and place.get("is_oa") is not False
    ]
    copies = [
        *(place.get("pdf_url") for place in places),
        f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else "",
        access.get("oa_url"),
        *(place.get("landing_page_url") for place in places),
    ]
    # the open text a public archive holds answers where a publisher's site refuses a program
    copies.append(full_text_url(" ".join(str(u) for u in (ids.get("pmcid"), *copies) if u)))
    return Paper(
        oa_urls=tuple(open_first(copies)) if access.get("is_oa") is True else (),
        paper_id="",
        title=title,
        authors=authors,
        year=int(item.get("publication_year") or 0),
        abstract=reconstruct_abstract(item.get("abstract_inverted_index")),
        venue=venue,
        citation_count=int(item.get("cited_by_count") or 0),
        is_retracted=item.get("is_retracted") is True,
        volume=str(biblio.get("volume") or "").strip(),
        issue=str(biblio.get("issue") or "").strip(),
        pages=pages,
        pub_type=str(item.get("type") or "").strip(),
        doi=doi,
        arxiv_id=arxiv_id,
        url=url,
        source_records=(record,),
    )
