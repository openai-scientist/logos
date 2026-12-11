"""Store unconfirmed document suggestions separately from existing paper indexes.

Revision ID: 20261211_0135
Revises: 20261211_0134
"""

import sqlalchemy as sa

from alembic import op

revision = "20261211_0135"
down_revision = "20261211_0134"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "document_classifications",
        sa.Column(
            "project_file_id",
            sa.Uuid(),
            sa.ForeignKey("project_files.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("suggestion", sa.String(16)),
        sa.Column("rationale", sa.Text()),
        sa.Column("model", sa.String(200)),
        sa.Column("prompt_version", sa.String(32)),
        sa.Column("error", sa.Text()),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("next_run_at", sa.DateTime(timezone=True)),
        sa.Column("lease_id", sa.Uuid()),
        sa.Column("confirmed_type", sa.String(16)),
        sa.Column("confirmed_by", sa.Uuid()),
        sa.Column("confirmed_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    if op.get_bind().dialect.name == "postgresql":
        # Fence in-flight legacy work without deleting its chunks, profiles or history.
        op.execute(
            "UPDATE papers.jobs SET status='paused', generation=gen_random_uuid() "
            "WHERE status IN ('queued', 'parsing', 'embedding')"
        )


def downgrade() -> None:
    op.drop_table("document_classifications")
