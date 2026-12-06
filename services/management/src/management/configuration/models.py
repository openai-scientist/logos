"""Published configuration versions and the snapshot a run is admitted with.

A version is never changed: saving settings publishes the next version of its scope, and the
newest is in force. A snapshot is the effective configuration a run was admitted with, with its
digest, and is never changed either (a database trigger refuses an update on Postgres). A
project's versions and snapshots go when the project is removed.
"""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import JSON, CheckConstraint, DateTime, Integer, String, UniqueConstraint, event
from sqlalchemy import Uuid as SAUuid
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base

SCOPES = ("platform", "project", "engine")


def _now() -> datetime:
    return datetime.now(UTC)


class ConfigVersion(Base):
    __tablename__ = "config_versions"
    __table_args__ = (
        CheckConstraint(
            "scope_type IN ('platform', 'project', 'engine')", name="ck_config_versions_scope"
        ),
        UniqueConstraint("scope_type", "scope_id", "version", name="uq_config_versions_version"),
    )

    id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), primary_key=True, default=uuid4)
    scope_type: Mapped[str] = mapped_column(String(20), nullable=False)
    #: "platform", a project id or an engine key.
    scope_id: Mapped[str] = mapped_column(String(100), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    values: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    digest: Mapped[str] = mapped_column(String(64), nullable=False)
    published_by_user_id: Mapped[UUID | None] = mapped_column(SAUuid(as_uuid=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ConfigSnapshot(Base):
    __tablename__ = "config_snapshots"

    id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), nullable=False, unique=True)
    project_id: Mapped[UUID] = mapped_column(SAUuid(as_uuid=True), nullable=False, index=True)
    #: The version of each scope in force at admission ("platform", "project"); 0 is defaults.
    versions: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False)
    values: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    #: Fields the Platform ceiling lowered: {"<section>.<field>": {"set": v, "ceiling": c}}.
    capped: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    digest: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


FROZEN_TRIGGERS = (
    "CREATE TRIGGER config_versions_frozen BEFORE UPDATE ON config_versions "
    "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()",
    "CREATE TRIGGER config_snapshots_frozen BEFORE UPDATE ON config_snapshots "
    "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()",
)


@event.listens_for(Base.metadata, "after_create")
def _frozen(target, connection, tables=(), **_kw) -> None:
    """Install the guard where tables are created without migrations (Postgres tests)."""
    names = {table.name for table in tables}
    if (
        connection.dialect.name != "postgresql"
        or not {
            "config_versions",
            "config_snapshots",
        }
        <= names
    ):
        return
    for statement in FROZEN_TRIGGERS:
        connection.exec_driver_sql(statement)
