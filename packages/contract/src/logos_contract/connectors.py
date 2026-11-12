"""Wire types of the connector core: what a data source is, what it may say about itself, and
what a fetch leaves behind.

A source describes itself with a ``DescribeCard``. The card is a whitelist, not a filter: a field
has to be named here to travel, so a source that starts returning something new cannot carry a
cell value into the Platform by accident. There is no sample, no example row and no value range
anywhere in it; counts are aggregates of a column, never one of its values. Text a source wrote
is data, never instruction, so every text field is length-capped and arrives cleaned.

A fetch writes a ``SnapshotManifest`` beside the bytes it stored. The manifest is the Data Package
shape, so the usual tools validate it, and it answers where the data came from: which source kind,
which record, which licence, and the digest of the query that produced it. The query text itself
never appears, because it can hold a filter value.
"""

from datetime import datetime
from typing import Literal

from pydantic import ConfigDict, Field

from logos_contract.base import ContractModel

__all__ = [
    "ChecksumAlgorithm",
    "ChecksumState",
    "DescribeCard",
    "DescribeColumn",
    "DescribeFile",
    "DescribeTable",
    "LicenceClass",
    "ManifestLicence",
    "ManifestResource",
    "ManifestSource",
    "RunsOn",
    "SnapshotManifest",
    "SourceFamily",
    "SourceKind",
]

#: What kind of thing a source is. A ``repository`` publishes records of files; ``file_storage``
#: holds files the researcher put there; ``database`` and ``api`` answer queries; ``time_series``
#: answers a series per indicator; ``mcp`` is a tool server that reads data on request.
SourceFamily = Literal["repository", "file_storage", "database", "api", "time_series", "mcp"]
#: Where a source may be read from. ``platform`` only, ``node`` only (its data never leaves the
#: researcher's machine), or ``both``.
RunsOn = Literal["platform", "node", "both"]
#: How a source lets a fetch be verified: the digest it publishes with a file, or ``none`` when it
#: publishes nothing to compare against.
ChecksumAlgorithm = Literal["sha256", "md5", "none"]
#: What the terms of a dataset allow. ``open`` and ``attribution`` may be redistributed, the second
#: with a credit; ``no_redistribution`` may not be copied to shared storage at all;
#: ``unknown`` means nobody has read the terms yet.
LicenceClass = Literal["open", "attribution", "no_redistribution", "unknown"]
#: Whether a stored snapshot matches what its source published. ``unverifiable`` is a state, not a
#: failure: the source published no digest, so there was nothing to compare.
ChecksumState = Literal["verified", "unverifiable", "mismatch"]

#: Caps on text a source wrote. Long enough for a real title or a licence name, short enough that
#: no prose, no table and no instruction fits.
NAME_MAX = 200
TEXT_MAX = 2000


class SourceKind(ContractModel):
    """One entry of the source registry: what the core knows about a kind of source before it
    talks to one."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    key: str = Field(min_length=1, max_length=64)  # "zenodo", "postgres", "worldbank", ...
    family: SourceFamily
    runs_on: RunsOn
    needs_credential: bool
    checksum: ChecksumAlgorithm


class DescribeColumn(ContractModel):
    """A column as its source names it. Counts only: no value of the column appears here."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str = Field(min_length=1, max_length=NAME_MAX)
    type: str | None = Field(default=None, max_length=NAME_MAX)  # the source's own type word
    nullable: bool | None = None
    n_missing: int | None = Field(default=None, ge=0)
    n_distinct: int | None = Field(default=None, ge=0)


class DescribeTable(ContractModel):
    """A table, view or sheet a source offers."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str = Field(min_length=1, max_length=NAME_MAX)
    schema_name: str | None = Field(default=None, max_length=NAME_MAX)
    columns: list[DescribeColumn] = Field(default_factory=list)
    n_rows: int | None = Field(default=None, ge=0)
    size_bytes: int | None = Field(default=None, ge=0)


class DescribeFile(ContractModel):
    """A file a source offers, with whatever digest the source publishes for it."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    filename: str = Field(min_length=1, max_length=NAME_MAX)
    format: str = Field(min_length=1, max_length=32)  # csv, tsv, xlsx, sav, zsav, dta, zip
    url: str | None = Field(default=None, max_length=TEXT_MAX)
    size_bytes: int | None = Field(default=None, ge=0)
    member: str | None = Field(default=None, max_length=NAME_MAX)  # for a zip: the data file
    member_size_bytes: int | None = Field(default=None, ge=0)
    published_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    published_md5: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class DescribeCard(ContractModel):
    """What a source says about itself, in the only fields allowed to travel.

    ``extra="forbid"`` is the whitelist: a source returning a field this model does not name fails
    rather than passing the field on. Every nested model forbids extras for the same reason.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    source_kind: str = Field(min_length=1, max_length=64)  # the ``key`` of a ``SourceKind``
    record_id: str | None = Field(default=None, max_length=NAME_MAX)
    title: str | None = Field(default=None, max_length=NAME_MAX)
    description: str | None = Field(default=None, max_length=TEXT_MAX)
    licence: str | None = Field(default=None, max_length=NAME_MAX)
    licence_class: LicenceClass = "unknown"
    tables: list[DescribeTable] = Field(default_factory=list)
    files: list[DescribeFile] = Field(default_factory=list)
    n_rows: int | None = Field(default=None, ge=0)
    size_bytes: int | None = Field(default=None, ge=0)
    as_of: datetime


class ManifestResource(ContractModel):
    """One stored file of a snapshot, in the Data Package resource shape."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str = Field(min_length=1, max_length=NAME_MAX)
    path: str = Field(min_length=1, max_length=TEXT_MAX)
    format: str = Field(min_length=1, max_length=32)
    size_bytes: int = Field(ge=0, alias="bytes")
    # The digest of the bytes as stored, written the way a Data Package writes one:
    # "sha256:<hex>". ``checksum_state`` says whether it was compared with the source's own.
    hash: str = Field(pattern=r"^(sha256|md5):[0-9a-f]{32,64}$")


class ManifestLicence(ContractModel):
    """The terms of the data, in the Data Package licence shape."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str | None = Field(default=None, max_length=NAME_MAX)  # "CC-BY-4.0"
    title: str | None = Field(default=None, max_length=NAME_MAX)
    path: str | None = Field(default=None, max_length=TEXT_MAX)


class ManifestSource(ContractModel):
    """Where the data came from, in the Data Package source shape."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    title: str = Field(min_length=1, max_length=NAME_MAX)
    path: str | None = Field(default=None, max_length=TEXT_MAX)


class SnapshotManifest(ContractModel):
    """The provenance of one fetch, stored beside the bytes it fetched.

    A reader can answer from this alone: which source kind, which record of it, under which terms,
    verified or not, and when. It holds no query text and no cell value.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    profile: Literal["data-package"] = "data-package"
    name: str = Field(min_length=1, max_length=NAME_MAX)
    resources: list[ManifestResource] = Field(min_length=1)
    licenses: list[ManifestLicence] = Field(default_factory=list)
    sources: list[ManifestSource] = Field(default_factory=list)
    source_kind: str = Field(min_length=1, max_length=64)
    record_id: str | None = Field(default=None, max_length=NAME_MAX)
    # The digest of the query that produced the data, never the query itself: a query holds the
    # values it filters on. Two fetches of the same query share this digest.
    query_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    licence_class: LicenceClass = "unknown"
    checksum_state: ChecksumState
    # What the source published, when it published anything, so the comparison can be repeated.
    published_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    published_md5: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    as_of: datetime
