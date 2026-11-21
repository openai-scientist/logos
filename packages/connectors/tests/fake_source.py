"""A source that exists only so the conformance test has something to run against.

It plants a canary in every place a real source could leak a cell value from: a column name, a
title, a description. The conformance test then proves the canary never reaches a describe card
through anything but the field that is supposed to carry it.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from logos_contract.connectors import DescribeCard, DescribeColumn, DescribeTable, SourceKind

from logos_connectors import manifest
from logos_connectors.base import Snapshot, chunks_to
from logos_connectors.errors import ConnectorError
from logos_connectors.licence import classify

#: A value that must never appear in a describe card. A real source would hold it in a cell.
CANARY = "canary-cell-value-0ff"

ROWS = f"name,note\nada,{CANARY}\ngrace,plain\n".encode()

FAKE_KIND = SourceKind(
    key="fake",
    family="repository",
    runs_on="platform",
    needs_credential=False,
    checksum="sha256",
)


@dataclass(frozen=True)
class FakeRef:
    """What to describe or fetch: one record of the fake repository."""

    record_id: str = "r1"
    filename: str = "people.csv"


@dataclass
class FakeSource:
    """A fake repository. ``reachable`` and ``published_sha256`` let a test choose the failure."""

    kind: SourceKind = field(default_factory=lambda: FAKE_KIND)
    reachable: bool = True
    licence: str | None = "CC-BY-4.0"
    #: What the source claims the file is. ``None`` is a source that publishes no digest at all.
    published_sha256: str | None = None
    body: bytes = ROWS

    async def check(self) -> None:
        if not self.reachable:
            raise ConnectorError("unreachable")

    async def describe(self, ref: FakeRef) -> DescribeCard:
        return DescribeCard(
            source_kind=self.kind.key,
            record_id=ref.record_id,
            title="People of computing",
            description="One row per person.",
            licence=self.licence,
            licence_class=classify(self.licence),
            tables=[
                DescribeTable(
                    name="people",
                    columns=[DescribeColumn(name="name"), DescribeColumn(name="note")],
                    n_rows=2,
                )
            ],
            n_rows=2,
            as_of=datetime.now(UTC),
        )

    @asynccontextmanager
    async def fetch(self, ref: FakeRef, destination: Path) -> AsyncIterator[Snapshot]:
        async def body() -> AsyncIterator[bytes]:
            yield self.body

        stored = await chunks_to(
            destination, body(), published_sha256=self.published_sha256
        )
        digests = stored.digests
        yield Snapshot(
            path=destination,
            size_bytes=digests.size_bytes,
            sha256=digests.sha256,
            manifest=manifest.build(
                filename=ref.filename,
                path=destination,
                format="csv",
                size_bytes=digests.size_bytes,
                sha256=digests.sha256,
                source_kind=self.kind.key,
                checksum_state=stored.checksum_state,
                title="People of computing",
                record_id=ref.record_id,
                licence=self.licence,
                licence_class=classify(self.licence),
                published_sha256=self.published_sha256,
            ),
        )
