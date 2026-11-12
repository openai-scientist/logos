"""The provenance written beside every snapshot, in the Data Package shape.

The shape is Data Package so the usual tools read and validate it without anything bespoke. What
it answers is narrower than that standard allows: which kind of source, which record of it, under
which terms, verified against the source's own digest or not, and when.

A query is recorded by its digest only. The text of a query holds the values it filters on, and a
filter value is a cell value by another name.
"""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from logos_contract.connectors import (
    ChecksumState,
    LicenceClass,
    ManifestLicence,
    ManifestResource,
    ManifestSource,
    SnapshotManifest,
)

__all__ = ["build", "query_digest", "resource_name", "write"]


def query_digest(query: str) -> str:
    """A stable digest of a query, so two fetches of the same query are recognisable as such."""
    return hashlib.sha256(query.strip().encode()).hexdigest()


def resource_name(filename: str) -> str:
    """A Data Package resource name: lower case, no spaces, no suffix."""
    stem = Path(filename).stem.strip().lower()
    cleaned = "".join(character if character.isalnum() else "-" for character in stem)
    return "-".join(part for part in cleaned.split("-") if part) or "resource"


def build(
    *,
    filename: str,
    path: Path,
    format: str,
    size_bytes: int,
    sha256: str,
    source_kind: str,
    checksum_state: ChecksumState,
    title: str | None = None,
    record_id: str | None = None,
    source_url: str | None = None,
    licence: str | None = None,
    licence_class: LicenceClass = "unknown",
    published_sha256: str | None = None,
    published_md5: str | None = None,
    query: str | None = None,
    as_of: datetime | None = None,
) -> SnapshotManifest:
    """The manifest of one stored file."""
    name = resource_name(filename)
    return SnapshotManifest(
        name=name,
        resources=[
            ManifestResource(
                name=name,
                path=path.name,
                format=format,
                bytes=size_bytes,
                hash=f"sha256:{sha256}",
            )
        ],
        licenses=[ManifestLicence(name=licence)] if licence else [],
        sources=[ManifestSource(title=title or name, path=source_url)],
        source_kind=source_kind,
        record_id=record_id,
        query_digest=query_digest(query) if query else None,
        licence_class=licence_class,
        checksum_state=checksum_state,
        published_sha256=published_sha256,
        published_md5=published_md5,
        as_of=as_of or datetime.now(UTC),
    )


def write(manifest: SnapshotManifest, destination: Path) -> Path:
    """Write the manifest beside the file it describes, under the Data Package name."""
    target = destination.parent / "datapackage.json"
    target.write_text(
        manifest.model_dump_json(indent=2, by_alias=True, exclude_none=True), encoding="utf-8"
    )
    return target
