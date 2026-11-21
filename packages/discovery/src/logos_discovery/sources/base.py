"""What every source client shares: the normalized hit, the source protocol and file formats."""

import json
import re
import time
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Protocol
from urllib.parse import unquote, urlparse

import httpx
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
]

#: Seconds a source waits for one request.
TIMEOUT = 20.0

#: File formats the Platform takes on upload.
OPEN_FORMATS = frozenset({"csv", "tsv", "xlsx", "sav", "zsav", "dta"})
#: A zip the Platform also takes on upload; it is usable only once its listing shows a data file.
ZIP = "zip"

_DECLARED = {
    "csv": "csv",
    "text/csv": "csv",
    "application/csv": "csv",
    "tsv": "tsv",
    "tab": "tsv",
    "text/tab-separated-values": "tsv",
    "text/tsv": "tsv",
    "xlsx": "xlsx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "sav": "sav",
    "application/x-spss-sav": "sav",
    "application/x-spss-portable": "sav",
    "zsav": "zsav",
    "dta": "dta",
    "application/x-stata": "dta",
    "application/x-stata-dta": "dta",
    "application/x-stata-13": "dta",
    "application/x-stata-14": "dta",
    "application/x-stata-15": "dta",
}
_EXTENSIONS = {"csv": "csv", "tsv": "tsv", "tab": "tsv", "xlsx": "xlsx", "sav": "sav",
               "zsav": "zsav", "dta": "dta"}  # fmt: skip
_ARCHIVES = frozenset({"zip", "gz", "bz2", "xz", "7z", "tar", "rar", "tgz"})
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


def file_format(filename: str | None = None, declared: str | None = None) -> str | None:
    """The upload format of a file, from its declared format or MIME type, then its extension.

    Return ``ZIP`` for a zip file, whatever the portal declares for it, and None for any other
    archive or a format outside OPEN_FORMATS.
    """
    suffix = ""
    if filename:
        suffix = PurePosixPath(unquote(urlparse(filename).path or filename)).suffix.lower()
        suffix = suffix.lstrip(".")
        if suffix == ZIP:
            return ZIP
        if suffix in _ARCHIVES:
            return None
    if declared:
        found = _DECLARED.get(declared.strip().lower().split(";")[0])
        if found:
            return found
    return _EXTENSIONS.get(suffix)


def named_with_format(filename: str, fmt: str, fallback: str) -> str:
    """A filename that ends in ``fmt``; the Platform reads the format from the extension."""
    name = unquote(PurePosixPath(urlparse(filename).path or filename).name)
    path = PurePosixPath(name)
    if path.suffix.lower() == f".{fmt}":
        return name
    return f"{path.stem or fallback}.{fmt}"


def host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def clean_text(text: str | None) -> str:
    """Plain text of a title or abstract that may carry HTML tags."""
    return _SPACE.sub(" ", _TAG.sub(" ", text or "")).strip()


def plain_query(query: str) -> str:
    """A query without the characters that search engines read as syntax."""
    return _SPACE.sub(" ", _QUERY_NOISE.sub(" ", query)).strip()


#: The largest JSON document a source may send; a search answer is far smaller.
MAX_JSON_BYTES = 16 * 1024 * 1024
#: The longest a JSON document may take to arrive whole: ``TIMEOUT`` bounds each read only, so a
#: server that sends a byte now and then would otherwise hold the search.
JSON_DEADLINE = 3 * TIMEOUT


def get_json(client: httpx.Client, url: str, **kwargs: Any) -> Any:
    """GET a JSON document; raise ``httpx.HTTPError`` on a transport or status error, or on a
    document larger than ``MAX_JSON_BYTES`` or slower than ``JSON_DEADLINE``, which is not read to
    its end."""
    deadline = time.monotonic() + JSON_DEADLINE
    with client.stream("GET", url, timeout=TIMEOUT, follow_redirects=True, **kwargs) as response:
        response.raise_for_status()
        body = bytearray()
        for chunk in response.iter_bytes():
            body += chunk
            if len(body) > MAX_JSON_BYTES:
                raise httpx.DecodingError(
                    "the JSON document is too large", request=response.request
                )
            if time.monotonic() > deadline:
                raise httpx.ReadTimeout(
                    "the JSON document took too long to arrive", request=response.request
                )
    return json.loads(body)
