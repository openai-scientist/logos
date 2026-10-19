"""A small synchronous OpenAlex client for the case builder."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

BASE_URL = "https://api.openalex.org"
KEY_ENV = "OPENALEX_API_KEY"
_RETRY_STATUS = {500, 502, 503, 504}


class OpenAlexError(RuntimeError):
    pass


class OpenAlex:
    """``email`` joins the polite pool; the key is read from the environment, never printed."""

    def __init__(self, *, email: str = "", client: httpx.Client | None = None) -> None:
        self._email = email
        self._key = os.environ.get(KEY_ENV, "")
        self._client = client or httpx.Client(timeout=60.0, follow_redirects=True)

    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        query = dict(params)
        if self._email:
            query["mailto"] = self._email
        if self._key:
            query["api_key"] = self._key
        for attempt in range(4):
            response = self._client.get(f"{BASE_URL}/{path}", params=query)
            if response.status_code in _RETRY_STATUS:
                time.sleep(2.0 * (attempt + 1))
                continue
            if response.status_code == 429:
                raise OpenAlexError(
                    "OpenAlex answered 429: the daily budget is used up. "
                    f"Set {KEY_ENV} to a free OpenAlex key, or retry after midnight UTC."
                )
            if response.status_code != 200:
                raise OpenAlexError(f"OpenAlex answered {response.status_code} for /{path}")
            return response.json()
        raise OpenAlexError(f"OpenAlex failed for /{path} after 4 tries")

    def works(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        return list(self.get("works", params).get("results", []))

    def works_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """The works for these short OpenAlex ids, 50 per request."""
        out: list[dict[str, Any]] = []
        for start in range(0, len(ids), 50):
            chunk = ids[start : start + 50]
            out.extend(
                self.works(
                    {
                        "filter": "openalex:" + "|".join(chunk),
                        "per_page": "50",
                        "select": "id,doi,title,publication_year",
                    }
                )
            )
        return out
