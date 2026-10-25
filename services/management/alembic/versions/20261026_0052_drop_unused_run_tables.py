"""Drop the `frame_reviews` table and the never-read `stage_runs.input_refs` and
`research_contexts.front_matter` columns.

Revision ID: 20261026_0052
Revises: 20261026_0051
Create Date: 2026-10-26
"""

import sqlalchemy as sa

from alembic import op

revision = "20261026_0052"
down_revision = "20261026_0051"
branch_labels = None
depends_on = None

PENDING_REVIEW = sa.text("submitted_at IS NULL")


def upgrade() -> None:
    op.drop_index("uq_frame_reviews_pending_run", table_name="frame_reviews")
    op.drop_table("frame_reviews")
    with op.batch_alter_table("stage_runs") as batch:
        batch.drop_column("input_refs")
    with op.batch_alter_table("research_contexts") as batch:
        batch.drop_column("front_matter")


def downgrade() -> None:
    with op.batch_alter_table("research_contexts") as batch:
        batch.add_column(sa.Column("front_matter", sa.JSON(), nullable=True))
    with op.batch_alter_table("stage_runs") as batch:
        batch.add_column(sa.Column("input_refs", sa.JSON(), nullable=False, server_default="[]"))
    op.create_table(
        "frame_reviews",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(),
            sa.ForeignKey("research_runs.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("request_storage_key", sa.String(400), nullable=False),
        sa.Column(
            "requested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("decision_storage_key", sa.String(400)),
        sa.Column(
            "submitted_by_user_id",
            sa.Uuid(),
            sa.ForeignKey("users.id", ondelete="RESTRICT"),
        ),
        sa.Column("submitted_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("run_id", "sequence", name="uq_frame_reviews_sequence"),
    )
    op.create_index(
        "uq_frame_reviews_pending_run",
        "frame_reviews",
        ["run_id"],
        unique=True,
        postgresql_where=PENDING_REVIEW,
        sqlite_where=PENDING_REVIEW,
    )
