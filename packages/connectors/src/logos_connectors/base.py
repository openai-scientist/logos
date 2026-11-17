"""The three verbs every data source answers, and what a fetch leaves behind.

``check`` connects and does something trivial. ``describe`` says what is in there, in named fields
only. ``fetch`` stores the bytes and writes the manifest that says where they came from. Searching
is deliberately absent: only a repository can be searched, and a search returns candidates to rank
rather than a source to read, so it stays with the code that does the ranking.

A source is generic in the thing it is pointed at, so each family keeps the reference type it
already validates — a table and a schema, a SQL statement, a time span, a repository record — and
the core does not re-model any of them.

``fetch`` is an asynchronous context manager, like the row reader it replaces: leaving the block
closes whatever the source opened, however far the transfer got, including after a failure.
"""

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from logos_contract.connectors import (
    ChecksumState,
    DescribeCard,
    SnapshotManifest,
    SourceKind,
)

from logos_connectors.checksum import Digests, Hashing, compare
from logos_connectors.errors import ConnectorError
from logos_connectors.types import Column, RowStream, TableRef

__all__ = [
    "Column",
    "RowStream",
    "Snapshot",
    "Source",
    "Stored",
    "TableRef",
    "chunks_to",
]


@dataclass(frozen=True)
class Stored:
    """A file that was written and then held to what its source published."""

    digests: Digests
    checksum_state: ChecksumState


@dataclass(frozen=True)
class Snapshot:
    """What one fetch stored: the file, its digest and its provenance.

    ``sha256`` is of the bytes as stored, which is the identity of this snapshot. What the source
    published, and whether the two agreed, is in the manifest.
    """

    path: Path
    size_bytes: int
    sha256: str
    manifest: SnapshotManifest


class Source[Ref](Protocol):
    """A data source of one kind, pointed at things of type ``Ref``.

    Every method raises ``ConnectorError`` when anything fails, and none of them bounds its own
    total time: the caller wraps the call in a deadline, and a cancelled call leaves no connection
    behind.
    """

    kind: SourceKind

    async def check(self) -> None:
        """Connect and do something trivial, to prove the source can be reached and read."""

    async def describe(self, ref: Ref) -> DescribeCard:
        """What is there: tables, columns, counts, licence. Never a value of the data."""

    def fetch(self, ref: Ref, destination: Path) -> AbstractAsyncContextManager[Snapshot]:
        """Store the data at ``destination`` and describe what was stored.

        Raises rather than returning when the stored bytes disagree with the digest the source
        published, and leaves nothing behind when it does.
        """


async def chunks_to(
    destination: Path,
    chunks: AsyncIterator[bytes],
    *,
    max_bytes: int | None = None,
    published_sha256: str | None = None,
    published_md5: str | None = None,
) -> Stored:
    """Write a stream to a file, digest it on the way, and hold it to what the source published.

    One pass: a dataset-sized file costs as much to re-read as it did to download.

    Nothing is left on disk unless the file is complete and, where the source published a digest,
    turned out to be the file that digest describes. The removal lives here rather than in each
    connector so that no connector can forget it: a partial file and a file that is not what it
    claims to be are both indistinguishable from a good one once a later reader picks them up.
    """
    hashing = Hashing()
    written = 0
    try:
        with destination.open("wb") as handle:
            async for chunk in chunks:
                written += len(chunk)
                if max_bytes is not None and written > max_bytes:
                    raise ConnectorError("source_too_large")
                handle.write(chunk)
                hashing.update(chunk)
        digests = hashing.done()
        state = compare(
            digests, published_sha256=published_sha256, published_md5=published_md5
        )
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return Stored(digests=digests, checksum_state=state)
