"""What every source client shares: the normalized hit, the source protocol and file formats.

Reading a file's format and the digest its source published is the connector core's: a node reads
the same repositories and has to reach the same answer about the same file. The names stay
importable from here because every source client in this package is written against them.
"""

import re
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx
from logos_connectors.files import (
    OPEN_FORMATS,
    ZIP,
    file_format,
    named_with_format,
    published_digests,
)
from logos_contract.artifacts.discovery import Access, CandidateColumn, CandidateFile

__all__ = [
    "OPEN_FORMATS",
    "TIMEOUT",
    "ZIP",
    "Hit",
    "Source",
    "clean_text",
    "file_format",
    "get_json",
    "host_of",
    "named_with_format",
    "plain_query",
    "published_digests",
]

#: Seconds a source waits for one request.
TIMEOUT = 20.0

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
_QUERY_NOISE = re.compile(r"[^\w\s\-]", re.UNICODE)


@dataclass(frozen=True)
class Hit:
    """A normalized search result before screening."""

    source: str  # a key of IMPORT_HOSTS, or "datacite" for a record no source can download
    repository: str
    record_id: str
    doi: str | None
    title: str
    description: str
    source_url: str
    access: Access
    access_note: str | None
    license: str | None
    files: tuple[CandidateFile, ...]
    n_rows: int | None
    n_columns: int | None
    columns: tuple[CandidateColumn, ...]


class Source(Protocol):
    key: str

    def search(self, client: httpx.Client, query: str, limit: int) -> list[Hit]:
        """Return at most ``limit`` normalized hits. Raise on a failed request."""
        ...

    def enrich(self, client: httpx.Client, hit: Hit) -> Hit:
        """Add the columns and counts the source publishes. Return ``hit`` when it has none."""
        ...


def host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def clean_text(text: str | None) -> str:
    """Plain text of a title or abstract that may carry HTML tags."""
    return _SPACE.sub(" ", _TAG.sub(" ", text or "")).strip()


def plain_query(query: str) -> str:
    """A query without the characters that search engines read as syntax."""
    return _SPACE.sub(" ", _QUERY_NOISE.sub(" ", query)).strip()


def get_json(client: httpx.Client, url: str, **kwargs: Any) -> Any:
    """GET a JSON document; raise ``httpx.HTTPError`` on a transport or status error."""
    response = client.get(url, timeout=TIMEOUT, follow_redirects=True, **kwargs)
    response.raise_for_status()
    return response.json()
