"""Add paper_index table for project papers.

Revision ID: 20261210_0129
Revises: 20261210_0128
"""

import sqlalchemy as sa

from alembic import op

revision = "20261210_0129"
down_revision = "20261210_0128"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "paper_index",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "project_file_id",
            sa.Uuid(),
            sa.ForeignKey("project_files.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("pipeline_version", sa.String(128)),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("next_run_at", sa.DateTime(timezone=True)),
        sa.Column("lease_id", sa.Uuid()),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("progress", sa.Float(), nullable=False, server_default="0"),
        sa.Column("error", sa.Text()),
        sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("title", sa.String(500)),
        sa.Column("doi", sa.String(255)),
        sa.Column("indexed_at", sa.DateTime(timezone=True)),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('queued', 'parsing', 'embedding', 'searchable', "
            "'profiling', 'ready', 'failed', 'deleting')",
            name="ck_paper_index_status",
        ),
        sa.UniqueConstraint("project_file_id", name="uq_paper_index_project_file"),
    )
    op.create_index("ix_paper_index_project", "paper_index", ["project_id", "created_at"])
    op.create_index("ix_paper_index_status", "paper_index", ["status", "updated_at"])


def downgrade() -> None:
    op.drop_index("ix_paper_index_status", table_name="paper_index")
    op.drop_index("ix_paper_index_project", table_name="paper_index")
    op.drop_table("paper_index")
