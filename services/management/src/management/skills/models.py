"""Skills and their versions, and the version of each Skill a Workspace pinned.

A Skill belongs to the platform (its maintainers write it) or to one project (its members write
it); its name is unique within that scope (``scope_key``: ``platform`` or the project's id). A
version is a draft until it is published; a published version never changes (a change is a new
version) and may later be deprecated. A Workspace pins the version it first read.
"""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base

SCOPES = ("platform", "project")
STATUSES = ("draft", "published", "deprecated")


def _now() -> datetime:
    return datetime.now(UTC)


class Skill(Base):
    __tablename__ = "skills"
    __table_args__ = (
        UniqueConstraint("scope_key", "name", name="uq_skills_scope_name"),
        CheckConstraint("scope IN ('platform','project')", name="ck_skills_scope"),
        CheckConstraint(
            "(scope = 'platform' AND project_id IS NULL) OR "
            "(scope = 'project' AND project_id IS NOT NULL)",
            name="ck_skills_project",
        ),
        Index("ix_skills_project", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    scope: Mapped[str] = mapped_column(String(16), nullable=False)
    project_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE")
    )
    # 'platform', or the project's id: the scope a name is unique in
    scope_key: Mapped[str] = mapped_column(String(64), nullable=False)
    created_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class SkillVersion(Base):
    __tablename__ = "skill_versions"
    __table_args__ = (
        UniqueConstraint("skill_id", "number", name="uq_skill_versions_number"),
        CheckConstraint(
            "status IN ('draft','published','deprecated')", name="ck_skill_versions_status"
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    skill_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("skills.id", ondelete="CASCADE"), nullable=False
    )
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    stages: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="draft")
    created_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    # None with a publication time: published by the seed of the repository's Skills
    published_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deprecated_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    deprecated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # why it was deprecated, and the result of an ablation when there was one
    deprecation: Mapped[dict[str, Any] | None] = mapped_column(JSON)


class WorkspaceSkillPin(Base):
    __tablename__ = "workspace_skill_pins"
    __table_args__ = (UniqueConstraint("workspace_id", "skill_id", name="uq_workspace_skill_pins"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    skill_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("skills.id", ondelete="CASCADE"), nullable=False
    )
    version_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("skill_versions.id", ondelete="RESTRICT"), nullable=False
    )
    pinned_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    pinned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class SkillVersionPhases(Base):
    """The phases of the method a version serves (``phases`` of its frontmatter); a version
    without a row serves any phase."""

    __tablename__ = "skill_version_phases"

    version_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("skill_versions.id", ondelete="CASCADE"), primary_key=True
    )
    phases: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
