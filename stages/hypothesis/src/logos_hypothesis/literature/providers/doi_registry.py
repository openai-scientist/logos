"""The title of a work from its DOI, asked of the DOI registry (Crossref and DataCite, no key)."""

from __future__ import annotations

import asyncio
import re
from urllib.parse import quote

import httpx

from logos_hypothesis.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    Sleep,
    request_with_retry,
)

BASE_URL = "https://doi.org"
_CSL_JSON = "application/vnd.citationstyles.csl+json"
_DOI = re.compile(r"10\.\d{4,9}/\S+")


class DoiRegistry:
    name = "doi_registry"

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        timeout: float = 30.0,
        max_retries: int = 3,
        sleep: Sleep = asyncio.sleep,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._max_retries = max_retries
        self._sleep = sleep
        self.breaker = breaker or CircuitBreaker("doi_registry", cooldown_sec=180.0)

    async def title(self, doi: str) -> str:
        """The work's title. Raises :class:`ProviderError` when the registry cannot give one."""
        if not _DOI.fullmatch(doi) or any(part == ".." for part in doi.split("/")):
            raise ProviderError(f"{self.name}: not a DOI")
        response = await request_with_retry(
            self._client,
            "GET",
            f"{BASE_URL}/{quote(doi, safe='/')}",
            provider=self.name,
            headers={"Accept": _CSL_JSON},
            max_retries=self._max_retries,
            timeout=self._timeout,
            breaker=self.breaker,
            sleep=self._sleep,
        )
        try:
            value = response.json().get("title")
        except (ValueError, AttributeError) as exc:
            raise ProviderError(f"{self.name}: invalid response") from exc
        if isinstance(value, list):
            value = value[0] if value else ""
        title = re.sub(r"\s+", " ", value).strip() if isinstance(value, str) else ""
        if not title:
            raise ProviderError(f"{self.name}: the DOI record has no title")
        return title
