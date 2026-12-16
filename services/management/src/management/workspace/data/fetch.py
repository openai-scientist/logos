"""Public datasets for the data agent: search and metadata on OpenML and UCI, and the download.

Search and metadata: OpenML through the ``openml`` package (``list_datasets``, ``get_dataset``
without its data); UCI through the endpoints of ``ucimlrepo`` (its functions print a table or read
the data with pandas straight from the URL, so only its endpoints are used, through the client
below).

The download runs here, in management, never in the sandbox (which has no network): HTTPS only,
only to a host of the allowed list, each hop checked by ``network_guard`` (no internal address), a
redirect followed only to the same host, at most ``max_bytes``. Nothing is kept before the whole
file has passed. Each refusal is a ``FetchRefused`` with its reason.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode, urljoin, urlsplit

import httpx
from logos_contract import IMPORT_HOSTS
from logos_dataset.layers import DATA_SUFFIXES
from ucimlrepo.fetch import API_BASE_URL as UCI_DATASET_URL
from ucimlrepo.fetch import API_LIST_URL as UCI_LIST_URL

from management.connections.connectors.base import ConnectorError
from management.connections.connectors.network_guard import Resolver, resolve_public_host

#: The hosts a download may reach unless ``app.state.workspace_data_hosts`` names others: the
#: Platform's OpenML import hosts and UCI's.
DEFAULT_HOSTS = (*sorted(IMPORT_HOSTS["openml"]), "archive.ics.uci.edu")
#: The page of a UCI dataset (it redirects to its name). OpenML's page is drawn by a script and
#: holds no text; its whole description comes with the metadata (``openml_described``).
UCI_PAGE = "https://archive.ics.uci.edu/dataset/{id}"
MAX_REDIRECTS = 3
SECONDS = 60.0


class FetchRefused(Exception):  # noqa: N818 - it names what happened
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Fetched:
    url: str
    fetched_at: str
    sha256: str
    data: bytes = field(repr=False)


@dataclass(frozen=True)
class Candidate:
    """A dataset of a catalogue, by the metadata its API gives (never a row)."""

    source: str  # openml or uci
    id: str
    name: str
    version: int | None
    rows: int | None
    columns: int | None
    license: str | None
    target: str | None = None
    url: str | None = None  # where its data is downloaded from
    description_url: str | None = None
    column_types: dict[str, int] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.source}:{self.id}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "source": self.source,
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "rows": self.rows,
            "columns": self.columns,
            "license": self.license,
            "target": self.target,
            "url": self.url,
            "column_types": dict(self.column_types),
        }


@dataclass(frozen=True)
class Fetcher:
    hosts: tuple[str, ...] = DEFAULT_HOSTS
    max_bytes: int = 200 * 1024 * 1024
    transport: httpx.AsyncBaseTransport | None = field(default=None, repr=False)
    resolver: Resolver | None = field(default=None, repr=False)

    async def _check(self, url: str) -> None:
        parts = urlsplit(url)
        if parts.scheme != "https":
            raise FetchRefused("only https is allowed")
        host = (parts.hostname or "").lower()
        if host not in self.hosts:
            raise FetchRefused(f"the host {host or '?'} is not in the allowed list")
        try:
            await resolve_public_host(host, parts.port or 443, resolver=self.resolver)
        except ConnectorError as error:
            raise FetchRefused("the host resolves to an address that is not public") from error

    async def get(self, url: str) -> Fetched:
        """The bytes at ``url``, whole, or ``FetchRefused``; nothing is kept on a refusal."""
        first = (urlsplit(url).hostname or "").lower()
        async with httpx.AsyncClient(
            transport=self.transport, timeout=SECONDS, follow_redirects=False
        ) as client:
            for _ in range(MAX_REDIRECTS + 1):
                await self._check(url)
                async with client.stream("GET", url) as response:
                    if response.is_redirect:
                        target = urljoin(url, response.headers.get("location", ""))
                        if (urlsplit(target).hostname or "").lower() != first:
                            raise FetchRefused("a redirect to another host is not followed")
                        url = target
                        continue
                    if response.status_code != 200:
                        raise FetchRefused(f"the server answered {response.status_code}")
                    declared = response.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > self.max_bytes:
                        raise FetchRefused("the file is larger than the limit")
                    chunks, size = [], 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > self.max_bytes:
                            raise FetchRefused("the file is larger than the limit")
                        chunks.append(chunk)
                    data = b"".join(chunks)
                    return Fetched(
                        url=url,
                        fetched_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                        sha256=hashlib.sha256(data).hexdigest(),
                        data=data,
                    )
        raise FetchRefused("too many redirects")

    async def json(self, url: str) -> Any:
        fetched = await self.get(url)
        try:
            return json.loads(fetched.data)
        except ValueError as error:
            raise FetchRefused("the catalogue did not answer JSON") from error


def tables_in(data: bytes) -> list[str]:
    """The data files of a zip package; empty when ``data`` is no zip."""
    if not zipfile.is_zipfile(io.BytesIO(data)):
        return []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return sorted(
            info.filename
            for info in archive.infolist()
            if not info.is_dir() and info.filename.lower().endswith(DATA_SUFFIXES)
        )


def member(data: bytes, name: str, max_bytes: int) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        info = archive.getinfo(name)
        if info.file_size > max_bytes:
            raise FetchRefused("the table in the package is larger than the limit")
        return archive.read(name)


# ---- the catalogues --------------------------------------------------------------------------


def _int(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def openml_search(name: str, limit: int = 10) -> list[Candidate]:
    """OpenML datasets whose name is ``name``, every version, through the ``openml`` package."""
    import openml

    found = openml.datasets.list_datasets(data_name=name, output_format="dataframe")
    out = []
    for row in found.head(limit).to_dict("records"):
        out.append(
            Candidate(
                source="openml",
                id=str(row.get("did")),
                name=str(row.get("name")),
                version=_int(row.get("version")),
                rows=_int(row.get("NumberOfInstances")),
                columns=_int(row.get("NumberOfFeatures")),
                license=None,
                column_types={
                    "numeric": _int(row.get("NumberOfNumericFeatures")) or 0,
                    "symbolic": _int(row.get("NumberOfSymbolicFeatures")) or 0,
                },
            )
        )
    return out


def openml_described(dataset_id: str) -> tuple[Candidate, str]:
    """The metadata of one OpenML dataset and its description page as text (the catalogue's own
    words: name, version, licence, citation, description), no data. Empty when it has none."""
    import openml

    d = openml.datasets.get_dataset(
        int(dataset_id),
        download_data=False,
        download_qualities=False,
        download_features_meta_data=False,
    )
    url = d.url
    if url and urlsplit(url).netloc == "openml.org":
        # OpenML redirects its bare host to www; use the canonical host so downloads
        # retain the Fetcher's same-host redirect rule.
        url = urlsplit(url)._replace(netloc="www.openml.org").geturl()
    candidate = Candidate(
        source="openml",
        id=str(d.dataset_id),
        name=str(d.name),
        version=_int(d.version),
        rows=None,
        columns=None,
        license=d.licence,
        target=d.default_target_attribute,
        url=url,
        description_url=f"https://www.openml.org/api/v1/json/data/{d.dataset_id}",
    )
    parts = [
        f"{label}: {text}"
        for label, text in (
            ("Name", getattr(d, "name", None)),
            ("Creator", getattr(d, "creator", None)),
            ("Collection date", getattr(d, "collection_date", None)),
            ("Citation", getattr(d, "citation", None)),
            ("Original data", getattr(d, "original_data_url", None)),
            ("Description", getattr(d, "description", None)),
        )
        if isinstance(text, str) and text.strip()
    ]
    has_text = any(p.startswith(("Description", "Creator", "Citation")) for p in parts)
    return candidate, "\n\n".join(parts) if has_text else ""


async def uci_search(fetcher: Fetcher, name: str) -> list[Candidate]:
    listed = await fetcher.json(UCI_LIST_URL + "?" + urlencode({"search": name}))
    return [
        Candidate(source="uci", id=str(d.get("id")), name=str(d.get("name")), version=None,
                  rows=None, columns=None, license=None)
        for d in listed.get("data") or []
    ]  # fmt: skip


async def uci_candidate(fetcher: Fetcher, dataset_id: str) -> tuple[Candidate, str]:
    """The metadata of one UCI dataset and its description as text."""
    answer = await fetcher.json(UCI_DATASET_URL + "?" + urlencode({"id": dataset_id}))
    data = answer.get("data") or {}
    variables = data.get("variables") or []
    types: dict[str, int] = {}
    for v in variables:
        kind = str(v.get("type") or "unknown").lower()
        types[kind] = types.get(kind, 0) + 1
    target = next((str(v.get("name")) for v in variables if v.get("role") == "Target"), None)
    info = data.get("additional_info") or {}
    description = "\n\n".join(
        str(part)
        for part in (
            data.get("abstract"),
            info.get("summary"),
            info.get("variable_info"),
            *(
                f"{v.get('name')}: {v.get('description')}"
                for v in variables
                if v.get("description")
            ),
        )
        if part
    )
    candidate = Candidate(
        source="uci",
        id=str(data.get("uci_id") or dataset_id),
        name=str(data.get("name")),
        version=None,
        rows=_int(data.get("num_instances")),
        columns=_int(data.get("num_features")),
        license=data.get("license"),
        target=target,
        url=data.get("data_url"),
        column_types=types,
    )
    return candidate, description


async def description_page(fetcher: Fetcher, candidate: Candidate) -> Fetched | None:
    """The HTML page that describes the dataset, or None when the catalogue has none to give."""
    if candidate.source != "uci":
        return None
    try:
        return await fetcher.get(UCI_PAGE.format(id=candidate.id))
    except (FetchRefused, httpx.HTTPError):
        return None


def ambiguous(candidates: Iterable[Candidate], chosen: Candidate) -> bool:
    """Whether the search found more than one dataset of the chosen one's name."""
    same = [c for c in candidates if c.name.casefold() == chosen.name.casefold()]
    return len(same) > 1
