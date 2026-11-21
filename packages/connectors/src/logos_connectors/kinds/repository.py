"""Reading one record of a public repository, the same way everywhere it is read from.

A repository answers two questions about a record: what is in it, and give me one of its files.
That is ``describe`` and ``fetch``, so a repository is a source like any other, and the Platform
and a node reach the same answer about the same record through the same code.

Each repository differs only in how a record is addressed and how its JSON is shaped. That
difference is a ``Reader``: one method that turns a record id into a normalised record, given a
reader of JSON it does not own. Everything else — the card, the streaming, the digest check, the
manifest, and which status means which refusal — is shared, which is why a new repository is a
reader and not a connector.

A reader is handed its ``get`` rather than a client, so a repository needing two calls to list a
record's files costs one more ``await`` and no new machinery, and no reader can choose its own
timeout, redirect policy or failure vocabulary.

Searching is not here. A search returns candidates to rank, which is the discovery package's
work; this reads a record the search already chose.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx
from logos_contract.connectors import (
    NAME_MAX,
    TEXT_MAX,
    DescribeCard,
    DescribeFile,
    SourceKind,
)

from logos_connectors import manifest
from logos_connectors.base import Snapshot, chunks_to
from logos_connectors.errors import ConnectorError
from logos_connectors.files import file_format, named_with_format, published_digests
from logos_connectors.licence import classify
from logos_connectors.registry import lookup

__all__ = [
    "Get",
    "Reader",
    "Record",
    "RecordRef",
    "RepositoryFile",
    "RepositorySource",
    "clean_text",
    "readable",
]

#: Bytes read from the source at a time. Large enough that a dataset-sized file is not thousands
#: of awaits, small enough that a refusal on size stops early.
CHUNK = 1 << 16
#: The largest file a repository fetch stores, before any caller's own narrower limit.
MAX_FETCH_BYTES = 1 << 30
#: Seconds one request to a repository may take.
TIMEOUT = 30.0

_TAG_OPEN = "<"
_TAG_CLOSE = ">"


def clean_text(text: object, limit: int = TEXT_MAX) -> str | None:
    """Plain text of a title or abstract a repository wrote, capped.

    Repository text is data, never instruction, and it arrives with HTML in it often enough that
    stripping tags belongs on the one path rather than in each reader.
    """
    if not isinstance(text, str):
        return None
    out: list[str] = []
    depth = 0
    for character in text:
        if character == _TAG_OPEN:
            depth += 1
        elif character == _TAG_CLOSE:
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(character)
    plain = " ".join("".join(out).split())
    return plain[:limit] or None


@dataclass(frozen=True)
class RecordRef:
    """What to describe or fetch: one record, and which of its files.

    ``filename`` is how a caller names the file it already chose. Without one, a fetch takes the
    record's first readable file, which is what a record with a single data file always means.
    """

    record_id: str
    filename: str | None = None


@dataclass(frozen=True)
class RepositoryFile:
    """One readable file of a record, as the repository describes it."""

    filename: str
    format: str
    url: str
    size_bytes: int | None = None
    published_sha256: str | None = None
    published_md5: str | None = None


@dataclass(frozen=True)
class Record:
    """A record normalised out of whichever shape its repository publishes."""

    record_id: str
    title: str | None = None
    description: str | None = None
    licence: str | None = None
    source_url: str | None = None
    files: tuple[RepositoryFile, ...] = ()


#: Reads a JSON document from an address, refusing in the shared vocabulary.
type Get = Callable[[str], Awaitable[Any]]


class Reader(Protocol):
    """How one repository is addressed and how its JSON is shaped."""

    key: str
    #: An address this installation answers without a credential, to prove it is still there.
    probe_url: str

    async def read(self, get: Get, record_id: str) -> Record:
        """One record, normalised. Raise ``ConnectorError`` when it is not a record."""
        ...


@dataclass
class RepositorySource:
    """One public repository, read through its own API.

    The client is the caller's: a Platform request and a node both already own one, with their own
    limits and their own allowed hosts, and a connector that made its own would escape both.
    """

    reader: Reader
    client: httpx.AsyncClient
    kind: SourceKind = field(init=False)

    def __post_init__(self) -> None:
        self.kind = lookup(self.reader.key)

    async def check(self) -> None:
        """Read the address this repository answers without a credential.

        A repository has no session to open, so what is worth proving is that this installation
        answers its own API at all: a portal that has moved or been turned off fails here rather
        than halfway through a download.
        """
        await self._json(self.reader.probe_url, expect_record=False)

    async def describe(self, ref: RecordRef) -> DescribeCard:
        record = await self.reader.read(self._json, ref.record_id)
        return DescribeCard(
            source_kind=self.kind.key,
            record_id=record.record_id[:NAME_MAX],
            title=clean_text(record.title, NAME_MAX),
            description=clean_text(record.description),
            licence=clean_text(record.licence, NAME_MAX),
            licence_class=classify(record.licence),
            files=[
                DescribeFile(
                    filename=file.filename[:NAME_MAX],
                    format=file.format,
                    url=file.url[:TEXT_MAX],
                    size_bytes=file.size_bytes,
                    published_sha256=file.published_sha256,
                    published_md5=file.published_md5,
                )
                for file in record.files
            ],
            size_bytes=sum(f.size_bytes or 0 for f in record.files) or None,
            as_of=datetime.now(UTC),
        )

    @asynccontextmanager
    async def fetch(
        self, ref: RecordRef, destination: Path, *, max_bytes: int = MAX_FETCH_BYTES
    ) -> AsyncIterator[Snapshot]:
        """Store one file of the record and write the manifest that says where it came from."""
        record = await self.reader.read(self._json, ref.record_id)
        file = _chosen(record, ref.filename)
        async with self.client.stream(
            "GET", file.url, timeout=TIMEOUT, follow_redirects=True
        ) as response:
            _raise_for(response.status_code)
            stored = await chunks_to(
                destination,
                response.aiter_bytes(CHUNK),
                max_bytes=max_bytes,
                published_sha256=file.published_sha256,
                published_md5=file.published_md5,
            )
        written = manifest.build(
            filename=file.filename,
            path=destination,
            format=file.format,
            size_bytes=destination.stat().st_size,
            sha256=stored.digests.sha256,
            source_kind=self.kind.key,
            checksum_state=stored.checksum_state,
            title=clean_text(record.title, NAME_MAX),
            record_id=record.record_id[:NAME_MAX],
            source_url=record.source_url,
            licence=clean_text(record.licence, NAME_MAX),
            licence_class=classify(record.licence),
            published_sha256=file.published_sha256,
            published_md5=file.published_md5,
        )
        manifest.write(written, destination)
        yield Snapshot(
            path=destination,
            size_bytes=destination.stat().st_size,
            sha256=stored.digests.sha256,
            manifest=written,
        )

    async def _json(self, url: str, *, expect_record: bool = True) -> Any:
        try:
            response = await self.client.get(url, timeout=TIMEOUT, follow_redirects=True)
        except httpx.TimeoutException:
            raise ConnectorError("timeout") from None
        except httpx.HTTPError:
            raise ConnectorError("unreachable") from None
        _raise_for(response.status_code, expect_record=expect_record)
        try:
            return response.json()
        except ValueError:
            raise ConnectorError("source_malformed" if expect_record else "unreachable") from None


def _chosen(record: Record, filename: str | None) -> RepositoryFile:
    """The file a fetch stores. A name that is not in the record is a refusal, not a guess."""
    if not record.files:
        raise ConnectorError("source_not_found")
    if filename is None:
        return record.files[0]
    for file in record.files:
        if file.filename == filename:
            return file
    raise ConnectorError("source_not_found")


def _raise_for(status: int, *, expect_record: bool = True) -> None:
    """One status, one reason in the shared vocabulary; no server text reaches a message."""
    if status < 400:
        return
    if status in (401, 403):
        raise ConnectorError("permission_denied")
    if status == 404:
        raise ConnectorError("source_not_found" if expect_record else "unreachable")
    if status == 429:
        raise ConnectorError("rate_limited")
    raise ConnectorError("unreachable")


def readable(
    *,
    filename: object,
    url: object,
    declared: object = None,
    size: object = None,
    digest: object = None,
    algorithm: str | None = None,
    fallback: str = "file",
) -> RepositoryFile | None:
    """One file of a record, or None when it is not in a format a dataset may arrive in.

    Readers hand their own field names to this so that the format rule, the naming rule and the
    digest rule are applied once rather than six times.
    """
    if not isinstance(filename, str) or not isinstance(url, str) or not url.startswith("http"):
        return None
    fmt = file_format(filename, declared if isinstance(declared, str) else None)
    if fmt is None:
        return None
    sha256, md5 = published_digests(digest, algorithm)
    return RepositoryFile(
        filename=named_with_format(filename, fmt, fallback),
        format=fmt,
        url=url,
        size_bytes=size if isinstance(size, int) and size >= 0 else None,
        published_sha256=sha256,
        published_md5=md5,
    )

