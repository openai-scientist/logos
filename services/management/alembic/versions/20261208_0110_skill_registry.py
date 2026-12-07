"""The Skill Registry: Skills, their immutable versions, and the version each Workspace pinned.

Revision ID: 20261208_0110
Revises: 20261208_0109
Create Date: 2026-12-08
"""

import sqlalchemy as sa

from alembic import op

revision = "20261208_0110"
down_revision = "20261208_0109"
branch_labels = None
depends_on = None


def _user(name: str) -> sa.Column:
    return sa.Column(name, sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL"))


def upgrade() -> None:
    op.create_table(
        "skills",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("scope", sa.String(16), nullable=False),
        sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id", ondelete="CASCADE")),
        sa.Column("scope_key", sa.String(64), nullable=False),
        _user("created_by"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("scope_key", "name", name="uq_skills_scope_name"),
        sa.CheckConstraint("scope IN ('platform','project')", name="ck_skills_scope"),
        sa.CheckConstraint(
            "(scope = 'platform' AND project_id IS NULL) OR "
            "(scope = 'project' AND project_id IS NOT NULL)",
            name="ck_skills_project",
        ),
    )
    op.create_index("ix_skills_project", "skills", ["project_id"])
    op.create_table(
        "skill_versions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "skill_id",
            sa.Uuid(),
            sa.ForeignKey("skills.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("stages", sa.JSON(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        _user("created_by"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        _user("published_by"),
        sa.Column("published_at", sa.DateTime(timezone=True)),
        _user("deprecated_by"),
        sa.Column("deprecated_at", sa.DateTime(timezone=True)),
        sa.Column("deprecation", sa.JSON()),
        sa.UniqueConstraint("skill_id", "number", name="uq_skill_versions_number"),
        sa.CheckConstraint(
            "status IN ('draft','published','deprecated')", name="ck_skill_versions_status"
        ),
    )
    op.create_table(
        "workspace_skill_pins",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Uuid(),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "skill_id", sa.Uuid(), sa.ForeignKey("skills.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column(
            "version_id",
            sa.Uuid(),
            sa.ForeignKey("skill_versions.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        _user("pinned_by"),
        sa.Column("pinned_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("workspace_id", "skill_id", name="uq_workspace_skill_pins"),
    )


def downgrade() -> None:
    op.drop_table("workspace_skill_pins")
    op.drop_table("skill_versions")
    op.drop_index("ix_skills_project", table_name="skills")
    op.drop_table("skills")
