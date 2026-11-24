from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import DateTime, ForeignKey, Index, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


class Runner(Base):
    """A runner on a researcher's own machine, bound to one project.

    It proves who it is with a token that is shown once; only the digest is stored. It reads
    the files of its local datasets in place, so no file or row ever reaches the Platform.
    """

    __tablename__ = "runners"
    __table_args__ = (Index("ix_runners_project", "project_id"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="RESTRICT"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    token_digest: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class CloudWorkerSeen(Base):
    """When the cloud worker last called the Platform: the one row `cloud`. A local runner has its
    own `last_seen_at`; the cloud worker holds no row of its own, so this is how a queued job of a
    stored file can say that nobody is online to run it."""

    __tablename__ = "cloud_worker_seen"

    name: Mapped[str] = mapped_column(String(16), primary_key=True)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
