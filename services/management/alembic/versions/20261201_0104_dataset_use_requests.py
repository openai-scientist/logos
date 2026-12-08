"""Requests to use a dataset, answered by its steward.

Revision ID: 20261201_0104
Revises: 20261201_0103
Create Date: 2026-12-01
"""

import sqlalchemy as sa

from alembic import op

revision = "20261201_0104"
down_revision = "20261201_0103"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_use_requests",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "dataset_id",
            sa.Uuid(),
            sa.ForeignKey("datasets.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "requester_user_id",
            sa.Uuid(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("steward_user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="requested"),
        sa.Column("decided_by_user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("decision_note", sa.Text()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "status IN ('requested', 'approved', 'rejected', 'cancelled')",
            name="ck_dataset_use_requests_status",
        ),
    )
    op.create_index(
        "uq_dataset_use_requests_open",
        "dataset_use_requests",
        ["dataset_id", "requester_user_id"],
        unique=True,
        postgresql_where=sa.text("status = 'requested'"),
        sqlite_where=sa.text("status = 'requested'"),
    )
    op.create_index(
        "ix_dataset_use_requests_project_status", "dataset_use_requests", ["project_id", "status"]
    )


def downgrade() -> None:
    op.drop_index("ix_dataset_use_requests_project_status", table_name="dataset_use_requests")
    op.drop_index("uq_dataset_use_requests_open", table_name="dataset_use_requests")
    op.drop_table("dataset_use_requests")
