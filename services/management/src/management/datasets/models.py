from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    or_,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (
        CheckConstraint(
            "approval_status IN ('pending', 'approved', 'rejected')",
            name="ck_datasets_approval_status",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="RESTRICT"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    name_edited: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    description: Mapped[str | None] = mapped_column(Text)
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )
    # A dataset uploaded by a member who is not a Project Manager waits for a manager's decision.
    approval_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="approved", server_default="approved"
    )
    approval_decided_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    approval_decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    approval_note: Mapped[str | None] = mapped_column(Text)


Index("uq_datasets_project_name", Dataset.project_id, func.lower(Dataset.name), unique=True)


VERSION_KINDS = ("original", "intake", "published")
VERSION_STATUSES = ("active", "superseded", "withdrawn")


class DatasetVersion(Base):
    """One version of a dataset's data, of one ``kind``:

    - ``original``: one file, uploaded or read from a data connection, as received. It says the
      bytes are the ones taken in, nothing about the data's history: whether it was processed
      before it came (raw or cleaned) is the data Workspace's conclusion, with its evidence;
    - ``intake``: the original file as a typed table with the ledger of the cells kept as text;
      its parent is the original version, and it exists only when it gives back every cell of the
      file. Its table is not stored: it is built again from the original file and checked against
      ``output_sha256``;
    - ``published``: a table the Platform built from its parent (an intake or a published version)
      and a recipe, after its integrity checks; frozen, with its quality label.

    Each kind is numbered on its own within the dataset. The content never changes; only
    ``status`` does (``superseded`` by a newer published version of the same line, ``withdrawn``
    with a reason), each change audited. Deleted only with its dataset when no run used it, so a
    run can always be traced to its input.
    """

    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint(
            "dataset_id",
            "kind",
            "version_number",
            "sheet",
            name="uq_dataset_versions_kind_number",
        ),
        CheckConstraint(
            "kind IN ('original', 'intake', 'published')", name="ck_dataset_versions_kind"
        ),
        CheckConstraint(
            "status IN ('active', 'superseded', 'withdrawn')", name="ck_dataset_versions_status"
        ),
        CheckConstraint(
            "(kind = 'original') = (parent_version_id IS NULL)", name="ck_dataset_versions_parent"
        ),
        CheckConstraint(
            "source_type IN ('upload', 'connection', 'public')",
            name="ck_dataset_versions_source_type",
        ),
        CheckConstraint("layout IN ('file', 'package')", name="ck_dataset_versions_layout"),
        # An intake keeps no file: its table is built again from its raw file and checked
        # against `output_sha256` whenever it is read.
        CheckConstraint(
            "storage_key IS NOT NULL OR kind = 'intake'",
            name="ck_dataset_versions_location",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    dataset_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("datasets.id", ondelete="RESTRICT"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    # None for an Intake: its table is built again from its raw file.
    storage_key: Mapped[str | None] = mapped_column(String(400), unique=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    name_suggestion: Mapped[dict | None] = mapped_column(JSON)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    layout: Mapped[str] = mapped_column(
        String(16), nullable=False, default="file", server_default="file"
    )
    descriptor: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    descriptor_key: Mapped[str | None] = mapped_column(String(400))
    package_sha256: Mapped[str | None] = mapped_column(String(64))
    combine_summary: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    relation_suggestions: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    # Hash of the data, not of the bytes: a file saved again with its rows in another order, other
    # line ends or another encoding keeps it. None when the format has none.
    content_sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    column_names: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    source_type: Mapped[str] = mapped_column(
        String(16), nullable=False, default="upload", server_default="upload"
    )
    # For a version read from a connection: which one, what was read and when. A copy rather
    # than a foreign key, so deleting the connection leaves the version as it was. For a public
    # dataset: the host, the record, the licence, the citation and the file it came from.
    source_details: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    #: what the original holds that a plain UTF-8 table would not, kept as found at upload
    #: (``CsvSummary.exceptions``): it is taken, never refused for it
    exceptions: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    #: the sheet of the original workbook an Intake is the table of; "" for any other version
    sheet: Mapped[str] = mapped_column(String(255), nullable=False, default="", server_default="")
    #: the columns whose first rows hold a value that reads as personal (an email, a phone
    #: number), found at upload before any agent reads the data
    personal_values: Mapped[list[str] | None] = mapped_column(JSON)
    kind: Mapped[str] = mapped_column(
        String(16), nullable=False, default="original", server_default="original"
    )
    # The direct parent: the original file of an intake, the version a published one was built on.
    parent_version_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="CASCADE"), index=True
    )
    recipe_sha256: Mapped[str | None] = mapped_column(String(64))
    # The hash of the table (`logos_dataset.layers.frame_sha256`); None for a raw file.
    output_sha256: Mapped[str | None] = mapped_column(String(64))
    checks_version: Mapped[str | None] = mapped_column(String(32))
    # A published version's label: its text, its limitations and its claim level.
    quality_label: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="active", server_default="active"
    )
    status_reason: Mapped[str | None] = mapped_column(Text)
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class DatasetVersionResource(Base):
    """One file retained as part of a dataset package version."""

    __tablename__ = "dataset_version_resources"
    __table_args__ = (
        UniqueConstraint("version_id", "name", name="uq_dataset_version_resources_name"),
        CheckConstraint(
            "role IN ('primary', 'stack', 'lookup', 'aside')",
            name="ck_dataset_version_resources_role",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    version_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    path: Mapped[str] = mapped_column(String(400), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(400), nullable=False)
    format: Mapped[str] = mapped_column(String(32), nullable=False)
    mediatype: Mapped[str | None] = mapped_column(String(255))
    bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    md5: Mapped[str] = mapped_column(String(32), nullable=False)
    row_count: Mapped[int | None] = mapped_column(Integer)
    column_names: Mapped[list[str] | None] = mapped_column(JSON)
    schema_: Mapped[dict[str, Any] | None] = mapped_column("schema", JSON)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    key: Mapped[str | None] = mapped_column(String(255))
    position: Mapped[int] = mapped_column(Integer, nullable=False)


def same_data_as(sha256: str, content_sha256: str | None):
    """The one test of "the same data" between dataset versions: the same file bytes, or the same
    content hash (the data saved again). Everything that asks whether a look at one file spent
    another uses it."""
    same = [DatasetVersion.sha256 == sha256]
    if content_sha256:
        same.append(DatasetVersion.content_sha256 == content_sha256)
    return or_(*same)


class DatasetColumnClassification(Base):
    """A person's decision that one column of a dataset holds personal data, or does not.

    Kept per dataset, by column name, so it carries over to the next version. A column without a
    row is still judged from its header and its cells when a preview is masked.
    """

    __tablename__ = "dataset_column_classifications"
    __table_args__ = (
        UniqueConstraint("dataset_id", "column_name", name="uq_dataset_column_classifications"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    dataset_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    column_name: Mapped[str] = mapped_column(String(255), nullable=False)
    personal: Mapped[bool] = mapped_column(Boolean, nullable=False)
    decided_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


CLASSIFICATIONS = ("public", "internal", "confidential", "restricted")


class DatasetClassification(Base):
    """One change of a dataset's classification; rows are only added. A raise is in force at
    once; a lowering only once its `data_release` approval is approved. The newest row in force
    decides; a dataset with none is `internal`."""

    __tablename__ = "dataset_classifications"
    __table_args__ = (
        CheckConstraint(
            "level IN ('public', 'internal', 'confidential', 'restricted')",
            name="ck_dataset_classifications_level",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    dataset_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False, index=True)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False, index=True)
    level: Mapped[str] = mapped_column(String(20), nullable=False)
    reason: Mapped[str | None] = mapped_column(Text)
    approval_request_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    created_by_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class DataUseGrant(Base):
    """Leave to use one dataset of one project for a stated purpose until a date. In force only
    while its `data_use` approval is approved, it is not revoked and not expired; it never
    renews itself and never reaches another project."""

    __tablename__ = "data_use_grants"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False, index=True)
    dataset_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False, index=True)
    purpose: Mapped[str] = mapped_column(Text, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    digest: Mapped[str] = mapped_column(String(64), nullable=False)
    approval_request_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    requested_by_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_by_user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))


class TableCheck(Base):
    """One check of a table, computed once per table and kept for whoever reads that table next:
    the upload's profile, and the Data Workspace's Survey. A table is named by its hash, so the
    same content uploaded twice, or under another name, reads the same results. The key is the
    table, the check and what its result depends on (the checker's version, its parameters, the
    rows it reads and the roles it reads); a change of any of them is another row."""

    __tablename__ = "table_checks"
    __table_args__ = (
        UniqueConstraint(
            "table_sha256",
            "check",
            "checker_version",
            "params_hash",
            "row_scope",
            "role_hash",
            name="uq_table_checks_key",
        ),
        Index("ix_table_checks_status", "status"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    table_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    check: Mapped[str] = mapped_column(String(64), nullable=False)
    checker_version: Mapped[str] = mapped_column(String(32), nullable=False)
    params_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="-")
    row_scope: Mapped[str] = mapped_column(String(16), nullable=False, default="all")
    role_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    error_kind: Mapped[str | None] = mapped_column(String(120))
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    computed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DatasetProfileView(Base):
    """Who saw what a column holds (its distribution or its common values) in a dataset
    version's profile, and when first. The upload profile shows every column, the future outcome
    among them, before any seal: a Data Workspace that later seals on that column says so."""

    __tablename__ = "dataset_profile_views"
    __table_args__ = (
        UniqueConstraint("version_id", "column", "user_id", name="uq_dataset_profile_views"),
        Index("ix_dataset_profile_views_dataset_column", "dataset_id", "column"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    dataset_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    version_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    column: Mapped[str] = mapped_column(String(255), nullable=False)
    user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    first_viewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
