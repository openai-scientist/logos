"""Europe PMC search: medicine, nutrition, psychology and public health, with abstracts, and the
whole text of the open articles as XML. No key is needed."""

from __future__ import annotations

import asyncio
import html
import re
from typing import Any

import httpx

from logos_question.literature.models import Author, Paper, SourceRecord, normalise_doi
from logos_question.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    RateSpacer,
    Sleep,
    request_with_retry,
)

BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
MAX_PER_REQUEST = 50
#: The most DOIs one lookup request asks: more would make the address too long.
LOOKUP_BATCH = 25
_TAG = re.compile(r"<[^>]+>")
_PMC = re.compile(r"PMC\d+", re.I)


def full_text_url(text: str) -> str:
    """Where the open text of the article a PMC id or address names can be read; empty for none."""
    named = _PMC.search(text or "")
    return f"{BASE_URL}/{named[0].upper()}/fullTextXML" if named else ""


class EuropePmcProvider:
    name = "europepmc"
    concurrency = 2
    LOOKUP_BATCH = LOOKUP_BATCH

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
        self._client, self._timeout, self._max_retries = client, timeout, max_retries
        self._sleep, self._spacer = sleep, RateSpacer(min_interval, sleep)
        self.breaker = breaker or CircuitBreaker("europepmc")

    async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]:
        asked = query + (f" AND (FIRST_PDATE:[{year_min}-01-01 TO 3000-01-01])" if year_min else "")
        response = await request_with_retry(
            self._client, "GET", f"{BASE_URL}/search", provider=self.name,
            params={"query": asked, "format": "json", "resultType": "core",
                    "pageSize": str(min(limit, MAX_PER_REQUEST))},
            headers={"Accept": "application/json", "User-Agent": "logos-question/0.1"},
            max_retries=self._max_retries, timeout=self._timeout, breaker=self.breaker,
            spacer=self._spacer, sleep=self._sleep,
        )  # fmt: skip
        try:
            rows = response.json()["resultList"]["result"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError("europepmc: response has no list of works") from exc
        return [parse_work(row) for row in rows if row.get("title")]


    async def lookup(self, doi: str) -> list[Paper]:
        """The article with this DOI: one paper, or none when Europe PMC has no record of it."""
        return await self.lookup_many([doi])

    async def lookup_many(self, dois: list[str]) -> list[Paper]:
        """The articles with these DOIs in one request."""
        asked = " OR ".join(f'DOI:"{d}"' for d in dois if '"' not in d)
        return await self.search(asked, limit=MAX_PER_REQUEST) if asked else []


def _plain(text: Any) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", str(text or "")))).strip()


def parse_work(row: dict[str, Any]) -> Paper:
    doi, pmcid = normalise_doi(str(row.get("doi") or "")), str(row.get("pmcid") or "")
    source_id = str(row.get("id") or doi)
    url = f"https://europepmc.org/article/{row.get('source') or 'MED'}/{source_id}"
    kinds = [str(k) for k in (row.get("pubTypeList") or {}).get("pubType") or []]
    return Paper(
        paper_id="",
        title=_plain(row["title"]).rstrip("."),
        authors=tuple(Author(name=a.strip(" .")) for a in
                      str(row.get("authorString") or "").split(",") if a.strip(" .")),
        year=int(row.get("pubYear") or 0),
        abstract=_plain(row.get("abstractText")),
        venue=str(((row.get("journalInfo") or {}).get("journal") or {}).get("title") or ""),
        citation_count=int(row.get("citedByCount") or 0),
        is_retracted=any(k.casefold() == "retracted publication" for k in kinds),
        pub_type="review" if any("review" in k.casefold() for k in kinds)
        else "journal-article",
        doi=doi,
        url=url,
        oa_urls=(full_text_url(pmcid),) if pmcid and row.get("isOpenAccess") == "Y" else (),
        source_records=(SourceRecord(provider="europepmc", source_id=source_id, url=url),),
    )  # fmt: skip
