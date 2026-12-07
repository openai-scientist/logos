"""Workspaces, their pinned inputs, agent sessions, and the Study Record.

Revision ID: 20261208_0107
Revises: 20261201_0106
Create Date: 2026-12-08
"""

import sqlalchemy as sa

from alembic import op

revision = "20261208_0107"
down_revision = "20261201_0106"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "workspaces",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("last_seq", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("created_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("created_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_workspaces_project", "workspaces", ["project_id", "created_at"])
    op.create_table(
        "workspace_inputs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Uuid(),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("object_id", sa.String(64), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("source_workspace_id", sa.Uuid()),
        sa.Column("external", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("pinned_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("pinned_at", sa.DateTime(timezone=True)),
        sa.Column("unpinned_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_workspace_inputs_object", "workspace_inputs", ["object_id"])
    op.create_table(
        "agent_sessions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Uuid(),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("mode", sa.String(20), nullable=False),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("status", sa.String(30), nullable=False, server_default="idle"),
        sa.Column("turn_id", sa.String(64)),
        sa.Column("run_state", sa.Text()),
        sa.Column("created_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("created_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "study_records",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "study_id", sa.Uuid(), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column(
            "workspace_id",
            sa.Uuid(),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("seq", sa.BigInteger(), nullable=False),
        sa.Column("kind", sa.String(60), nullable=False),
        sa.Column("object_id", sa.String(64)),
        sa.Column("object_kind", sa.String(60)),
        sa.Column("version", sa.Integer()),
        sa.Column("status", sa.String(20)),
        sa.Column("refs", sa.JSON(), nullable=False),
        sa.Column("based_on", sa.JSON(), nullable=False),
        sa.Column("labels", sa.JSON(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("actor_kind", sa.String(10), nullable=False),
        sa.Column("actor_user_id", sa.Uuid()),
        sa.Column("actor_label", sa.String(120)),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.Column("record_sha256", sa.String(64), nullable=False),
    )
    op.create_index(
        "uq_study_records_workspace_seq", "study_records", ["workspace_id", "seq"], unique=True
    )
    op.create_index(
        "ix_study_records_object", "study_records", ["study_id", "object_id", "version"]
    )


def downgrade() -> None:
    op.drop_index("ix_study_records_object", table_name="study_records")
    op.drop_index("uq_study_records_workspace_seq", table_name="study_records")
    op.drop_table("study_records")
    op.drop_table("agent_sessions")
    op.drop_index("ix_workspace_inputs_object", table_name="workspace_inputs")
    op.drop_table("workspace_inputs")
    op.drop_index("ix_workspaces_project", table_name="workspaces")
    op.drop_table("workspaces")
