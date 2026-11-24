"""The paper of a writing run as the researcher edits it: one row per save.

Version 0 is the paper the engine delivered and stays an artifact; each save stores the paper as
saved, what changed, the version it was made from and who saved it.

Revision ID: 20261104_0049
Revises: 20261022_0048
Create Date: 2026-11-04
"""

import sqlalchemy as sa

from alembic import op

revision = "20261104_0049"
down_revision = "20261022_0048"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "writing_document_versions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("research_runs.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("n", sa.Integer(), nullable=False),
        sa.Column("base_n", sa.Integer(), nullable=False),
        sa.Column("paper", sa.JSON(), nullable=False),
        sa.Column("changes", sa.JSON(), nullable=False),
        sa.Column("restored_from", sa.Integer()),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("run_id", "n", name="uq_writing_document_versions_run_n"),
    )


def downgrade() -> None:
    op.drop_table("writing_document_versions")
