"""Workspaces, their pinned inputs, agent sessions, and the Study Record.

A Study is a project. A Workspace is one stage of it (``kind``), usable on its own. The Study
Record is one append-only table for the whole Study: the agent's events and the objects of every
stage, each record numbered by ``seq`` within its Workspace and chained into the audit log. The
other three tables are indexes the routes keep beside it.
"""

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    TIMESTAMP,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    event,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.core.clock import utcnow
from management.db.base import Base


class Workspace(Base):
    __tablename__ = "workspaces"
    __table_args__ = (Index("ix_workspaces_project", "project_id", "created_at"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    # The seq of the Workspace's last Study Record; locked while a record is appended.
    last_seq: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    created_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WorkspaceInput(Base):
    """An input a Workspace pinned: one version of an object of another Workspace, or an
    external source (an object of its own, labelled unverified)."""

    __tablename__ = "workspace_inputs"
    __table_args__ = (Index("ix_workspace_inputs_object", "object_id"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    object_id: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    source_workspace_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    external: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    pinned_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    pinned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    unpinned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AgentSession(Base):
    """One conversation in a Workspace. ``run_state`` holds the waiting turn, kept here and
    never sent to a client."""

    __tablename__ = "agent_sessions"
    __table_args__ = (
        Index("ix_agent_sessions_design_owner", "workspace_id", "created_by", "design_id"),
        Index("ix_agent_sessions_workspace_run", "workspace_id", "run_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    run_id: Mapped[str | None] = mapped_column(String(64))
    # idle, running or waiting_approval
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="idle")
    turn_id: Mapped[str | None] = mapped_column(String(64))
    run_state: Mapped[str | None] = mapped_column(Text)
    # Design conversations keep their design and the turn's saved plan revision across approvals.
    design_id: Mapped[str | None] = mapped_column(String(64))
    design_step: Mapped[str | None] = mapped_column(String(10))
    design_base_seq: Mapped[int | None] = mapped_column(BigInteger)
    created_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AgentMemorySession(Base):
    """The conversation the agent remembers, one per ``AgentSession`` (its id): the table of the
    SDK's ``SQLAlchemySession``, which reads and writes it. What it holds is what the model saw:
    every tool result in it passed ``Disclosure``."""

    __tablename__ = "agent_memory_sessions"

    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=False), server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=False), server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )


class AgentMemoryItem(Base):
    """One item of a remembered conversation (the SDK's message table)."""

    __tablename__ = "agent_memory_items"
    __table_args__ = (Index("idx_agent_memory_items_session_id", "session_id", "id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("agent_memory_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    message_data: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=False), server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )


class StudyRecord(Base):
    """One record of the Study Record, written once.

    ``kind`` is an agent event type (``tool.started``), a step of an object's life
    (``object.proposed``, ``object.superseded``, ``object.stale``) or a Workspace event
    (``input.pinned``). An object is ``object_id`` at ``version``; the record that creates it
    holds its ``object_kind``, ``based_on``, ``labels`` and data, later records only its new
    ``status``. ``record_sha256`` covers the record and goes into the audit chain.
    """

    __tablename__ = "study_records"
    __table_args__ = (
        Index("uq_study_records_workspace_seq", "workspace_id", "seq", unique=True),
        Index("ix_study_records_object", "study_id", "object_id", "version"),
        # the chain of one request or turn, read as one (migration 20261210_0133)
        Index("ix_study_records_correlation", "correlation_id"),
        Index("ix_study_records_workspace_run", "workspace_id", "run_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    study_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    workspace_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    seq: Mapped[int] = mapped_column(BigInteger, nullable=False)
    run_id: Mapped[str | None] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(60), nullable=False)
    object_id: Mapped[str | None] = mapped_column(String(64))
    object_kind: Mapped[str | None] = mapped_column(String(60))
    version: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str | None] = mapped_column(String(20))
    refs: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    based_on: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    labels: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    # user or agent; the agent's record names the user it acts for and its role and model
    actor_kind: Mapped[str] = mapped_column(String(10), nullable=False)
    actor_user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    actor_label: Mapped[str | None] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    record_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    # event sourcing of the research record: the version of the event's schema, the request or
    # agent turn the chain of events came from, and the record that caused this one
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    correlation_id: Mapped[str | None] = mapped_column(String(64))
    causation_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))


class WorkspaceExplorationThread(Base):
    """One line of exploration of a data Workspace's table with Data Formulator, a side branch
    outside the phases: its steps never enter the study's findings."""

    __tablename__ = "workspace_exploration_threads"
    __table_args__ = (
        Index("ix_workspace_exploration_threads_ws", "workspace_id", "created_at"),
        Index("ix_exploration_threads_workspace_run", "workspace_id", "run_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    run_id: Mapped[str | None] = mapped_column(String(64))
    created_by: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WorkspaceExplorationStep(Base):
    """One question of a thread and its answer (``status`` "ok" or "error" with a short
    ``message``). A step with a ``parent_step_id`` was asked as a follow-up on the parent's answer;
    several steps may share a parent. ``dialog`` is Data Formulator's conversation, kept to ask
    follow-ups and never returned by a route. ``rows`` are at most 200; ``row_count`` is the
    size of the whole result."""

    __tablename__ = "workspace_exploration_steps"
    __table_args__ = (
        CheckConstraint("status IN ('ok', 'error')", name="ck_workspace_exploration_steps_status"),
        Index("ix_workspace_exploration_steps_thread", "thread_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    thread_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("workspace_exploration_threads.id", ondelete="CASCADE"),
        nullable=False,
    )
    parent_step_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("workspace_exploration_steps.id", ondelete="CASCADE")
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(8), nullable=False)
    message: Mapped[str | None] = mapped_column(String(300))
    code: Mapped[str | None] = mapped_column(Text)
    rows: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    row_count: Mapped[int | None] = mapped_column(Integer)
    columns: Mapped[list[str] | None] = mapped_column(JSON)
    #: The columns of the table it was asked over; None on a step kept before they were recorded.
    table_columns: Mapped[list[str] | None] = mapped_column(JSON)
    chart: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    refined_goal: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    part: Mapped[str] = mapped_column(String(20), nullable=False)
    rows_read: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    with_outcome: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    df_version: Mapped[str | None] = mapped_column(String(40))
    #: A plain-language reading of the result (1-2 sentences), never of rows that are held back.
    explanation: Mapped[str | None] = mapped_column(String(600))
    dialog: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    created_by: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# The Study Record is only added to: a kept record of a Workspace (``data.store.Projections``)
# rests on it. On Postgres a trigger refuses any UPDATE, and any DELETE except inside the removal
# of a project (``SET LOCAL logos.study_removal = 'on'``, ``projects.removal``).
REFUSE_CHANGE_SQL = """
CREATE OR REPLACE FUNCTION study_records_refuse_change() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'DELETE' AND current_setting('logos.study_removal', true) = 'on' THEN
        RETURN OLD;
    END IF;
    RAISE EXCEPTION 'the Study Record is only added to' USING ERRCODE = 'insufficient_privilege';
END;
$$ LANGUAGE plpgsql
"""
APPEND_ONLY_TRIGGER = (
    "CREATE TRIGGER study_records_append_only BEFORE UPDATE OR DELETE ON study_records "
    "FOR EACH ROW EXECUTE FUNCTION study_records_refuse_change()"
)


@event.listens_for(Base.metadata, "after_create")
def _append_only(target, connection, tables=(), **_kw) -> None:
    """Install the guard where tables are created without migrations (Postgres tests)."""
    if connection.dialect.name != "postgresql" or "study_records" not in {t.name for t in tables}:
        return
    connection.exec_driver_sql(REFUSE_CHANGE_SQL)
    connection.exec_driver_sql(APPEND_ONLY_TRIGGER)
