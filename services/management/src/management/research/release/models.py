"""What leaves a project: release manifests and the shares given out of them.

A manifest names the members of one research package (by path and sha256) that may leave, bound
to that package's hash, and the members left out with the reason. It is never changed: a change
is a new manifest (a database trigger refuses an update on Postgres). It may be shared only once
its `data_release` approval is approved. A share grant gives one signed-in person the manifest's
members until it expires or is revoked; every download checks it again.
"""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, event
from sqlalchemy import Uuid as SAUuid
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


def _now() -> datetime:
    return datetime.now(UTC)


class ReleaseManifest(Base):
    __tablename__ = "release_manifests"

    id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), nullable=False, index=True)
    run_id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), nullable=False)
    package_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    #: [{"path", "sha256"}] that may leave.
    assets: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    #: [{"path", "reason"}] of the package's members left out.
    excluded: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    purpose: Mapped[str] = mapped_column(Text, nullable=False)
    digest: Mapped[str] = mapped_column(String(64), nullable=False)
    created_by_user_id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), nullable=False)
    approval_request_id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ShareGrant(Base):
    __tablename__ = "share_grants"

    id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), primary_key=True, default=uuid4)
    manifest_id: Mapped[UUID] = mapped_column(
        SAUuid(as_uuid=True),
        ForeignKey("release_manifests.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    project_id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), nullable=False, index=True)
    recipient_user_id: Mapped[UUID] = mapped_column(
        SAUuid(as_uuid=True), nullable=False, index=True
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_by_user_id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_by_user_id: Mapped[UUID | None] = mapped_column(SAUuid(as_uuid=True))
    downloads: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_download_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


FROZEN = (
    "CREATE TRIGGER release_manifests_frozen BEFORE UPDATE ON release_manifests "
    "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()"
)


@event.listens_for(Base.metadata, "after_create")
def _frozen(target, connection, tables=(), **_kw) -> None:
    """Install the guard where tables are created without migrations (Postgres tests)."""
    if connection.dialect.name == "postgresql" and "release_manifests" in {
        table.name for table in tables
    }:
        connection.exec_driver_sql(FROZEN)
