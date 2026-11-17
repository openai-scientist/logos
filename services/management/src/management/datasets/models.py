from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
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
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession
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

    Source metadata never changes, and a version is deleted only with its dataset when no run
    used it, so a run can always be traced to its input. A local version also keeps its latest
    verified data card release.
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
    # The verified, rounded data card released by the Local Node.
    local_card: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


async def _latest_versions(db: AsyncSession, dataset_ids: list[UUID]) -> dict[UUID, DatasetVersion]:
    if not dataset_ids:
        return {}
    newest = (
        select(DatasetVersion.dataset_id, func.max(DatasetVersion.version_number).label("number"))
        .where(DatasetVersion.dataset_id.in_(dataset_ids))
        .group_by(DatasetVersion.dataset_id)
        .subquery()
    )
    rows = await db.scalars(
        select(DatasetVersion).join(
            newest,
            (DatasetVersion.dataset_id == newest.c.dataset_id)
            & (DatasetVersion.version_number == newest.c.number),
        )
    )
    return {version.dataset_id: version for version in rows}
