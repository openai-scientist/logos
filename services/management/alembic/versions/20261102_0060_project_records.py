"""The project record: the append-only facts of a project's research.

Revision ID: 20261102_0060
Revises: 20261101_0059
Create Date: 2026-11-02
"""

import sqlalchemy as sa

from alembic import op

revision = "20261102_0060"
down_revision = "20261101_0059"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "project_records",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("stage_run_id", sa.Uuid(), nullable=True),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("claim_key", sa.String(length=400), nullable=True),
        sa.Column("claim_scope", sa.String(length=64), nullable=True),
        sa.Column("hypothesis_ids", sa.JSON(), server_default="[]", nullable=False),
        sa.Column("snapshot_sha256", sa.String(length=64), nullable=True),
        sa.Column("rows", sa.String(length=64), nullable=True),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("supersedes", sa.Uuid(), nullable=True),
        sa.Column("source", sa.String(length=10), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("dedupe_key", sa.String(length=200), nullable=True),
        sa.CheckConstraint(
            "kind IN ('stage_outcome', 'test', 'decision', 'answer', 'assumption', 'finding', "
            "'note')",
            name="ck_project_records_kind",
        ),
        sa.CheckConstraint(
            "source IN ('code', 'researcher', 'model')", name="ck_project_records_source"
        ),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["stage_run_id"], ["stage_runs.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("dedupe_key"),
    )
    op.create_index(
        "ix_project_records_project_recorded", "project_records", ["project_id", "recorded_at"]
    )
    op.create_index("ix_project_records_claim", "project_records", ["project_id", "claim_key"])


def downgrade() -> None:
    op.drop_index("ix_project_records_claim", table_name="project_records")
    op.drop_index("ix_project_records_project_recorded", table_name="project_records")
    op.drop_table("project_records")
