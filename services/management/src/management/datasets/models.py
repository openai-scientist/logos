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
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="RESTRICT"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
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


Index("uq_datasets_project_name", Dataset.project_id, func.lower(Dataset.name), unique=True)


class DatasetVersion(Base):
    """One CSV file, uploaded or read from a data connection.

    Never changed, and deleted only with its dataset when no run used it, so a run can always
    be traced to its input.
    """

    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "version_number", name="uq_dataset_versions_number"),
        CheckConstraint(
            "source_type IN ('upload', 'connection', 'public')",
            name="ck_dataset_versions_source_type",
        ),
        CheckConstraint("storage IN ('platform', 'local')", name="ck_dataset_versions_storage"),
        CheckConstraint(
            "disclosure IN ('standard', 'strict')", name="ck_dataset_versions_disclosure"
        ),
        # Only a local runner applies a disclosure level; nothing limits a Platform file. A
        # Platform-held version marked 'strict' would therefore claim a protection that is never
        # in force, so the pair is constrained the way storage and location already are.
        CheckConstraint(
            "disclosure = 'standard' OR storage = 'local'",
            name="ck_dataset_versions_disclosure_storage",
        ),
        CheckConstraint(
            "(storage = 'platform' AND storage_key IS NOT NULL) "
            "OR (storage = 'local' AND runner_id IS NOT NULL)",
            name="ck_dataset_versions_location",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    dataset_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("datasets.id", ondelete="RESTRICT"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    # None for a local version: its file stays on the researcher's machine.
    storage_key: Mapped[str | None] = mapped_column(String(400), unique=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    # Hash of the data, not of the bytes: a file saved again with its rows in another order, other
    # line ends or another encoding keeps it. None when the format has none or the file is local.
    content_sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    column_names: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    source_type: Mapped[str] = mapped_column(
        String(16), nullable=False, default="upload", server_default="upload"
    )
    storage: Mapped[str] = mapped_column(
        String(16), nullable=False, default="platform", server_default="platform"
    )
    runner_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("runners.id", ondelete="RESTRICT")
    )
    # How much of a local file's summary may leave the runner; a Platform file is not limited.
    disclosure: Mapped[str] = mapped_column(
        String(16), nullable=False, default="standard", server_default="standard"
    )
    # For a version read from a connection: which one, what was read and when. A copy rather
    # than a foreign key, so deleting the connection leaves the version as it was. For a public
    # dataset: the host, the record, the licence, the citation and the file it came from.
    source_details: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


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


class DatasetUseRequest(Base):
    """A member's request to use a dataset, with the purpose they give, and its answer.

    The steward is the member who uploaded the dataset when the request was made. An approved
    request is a data-use grant; the Platform records it and the run service may read it.
    """

    __tablename__ = "dataset_use_requests"
    __table_args__ = (
        CheckConstraint(
            "status IN ('requested', 'approved', 'rejected', 'cancelled')",
            name="ck_dataset_use_requests_status",
        ),
        # A person has one open request per dataset.
        Index(
            "uq_dataset_use_requests_open",
            "dataset_id",
            "requester_user_id",
            unique=True,
            postgresql_where=text("status = 'requested'"),
            sqlite_where=text("status = 'requested'"),
        ),
        Index("ix_dataset_use_requests_project_status", "project_id", "status"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    dataset_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    requester_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    steward_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    purpose: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="requested", server_default="requested"
    )
    decided_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    decision_note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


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
