"""Persistent project exploration threads and their answers."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


def _now() -> datetime:
    return datetime.now(UTC)


class ProjectExploreSession(Base):
    """An analysis session: the dataset versions loaded and the threads asked over them."""

    __tablename__ = "project_explore_sessions"
    __table_args__ = (Index("ix_project_explore_sessions_project", "project_id", "created_at"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    dataset_version_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    created_by: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ProjectExploreThread(Base):
    __tablename__ = "project_explore_threads"
    __table_args__ = (
        Index("ix_project_explore_threads_project", "project_id", "created_at"),
        Index("ix_project_explore_threads_session", "session_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("project_explore_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    #: a copy of the session's data when the thread was made (the session's is the one read)
    dataset_version_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    created_by: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ProjectExploreStep(Base):
    __tablename__ = "project_explore_steps"
    __table_args__ = (
        CheckConstraint("status IN ('ok', 'error')", name="ck_project_explore_steps_status"),
        Index("ix_project_explore_steps_thread", "thread_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    thread_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("project_explore_threads.id", ondelete="CASCADE"),
        nullable=False,
    )
    parent_step_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("project_explore_steps.id", ondelete="CASCADE")
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(8), nullable=False)
    message: Mapped[str | None] = mapped_column(String(300))
    code: Mapped[str | None] = mapped_column(Text)
    rows: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    row_count: Mapped[int | None] = mapped_column(Integer)
    columns: Mapped[list[str] | None] = mapped_column(JSON)
    chart: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    refined_goal: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    part: Mapped[str] = mapped_column(String(20), nullable=False)
    rows_read: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    with_outcome: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    tables: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    df_version: Mapped[str | None] = mapped_column(String(40))
    explanation: Mapped[str | None] = mapped_column(String(600))
    dialog: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    created_by: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
