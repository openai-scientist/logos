"""Keep confirmed citations independently of the search index.

Revision ID: 20261211_0132
Revises: 20261211_0131
"""

import sqlalchemy as sa

from alembic import op

revision = "20261211_0132"
down_revision = "20261211_0131"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "paper_evidence",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "step_id", sa.Uuid(), sa.ForeignKey("project_explore_steps.id", ondelete="SET NULL")
        ),
        sa.Column(
            "project_file_id",
            sa.Uuid(),
            sa.ForeignKey("project_files.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("citation", sa.JSON(), nullable=False),
        sa.Column("confirmed_by", sa.Uuid(), nullable=False),
        sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("step_id", "number", name="uq_paper_evidence_step_number"),
    )


def downgrade() -> None:
    op.drop_table("paper_evidence")
