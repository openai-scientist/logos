"""Keep each check of a table once, by the table's hash, for the upload's profile and the Survey.

Revision ID: 20261220_0144
Revises: 20261217_0143
"""

import sqlalchemy as sa

from alembic import op

revision = "20261220_0144"
down_revision = "20261217_0143"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "table_checks",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("table_sha256", sa.String(64), nullable=False),
        sa.Column("check", sa.String(64), nullable=False),
        sa.Column("checker_version", sa.String(32), nullable=False),
        sa.Column("params_hash", sa.String(64), nullable=False, server_default="-"),
        sa.Column("row_scope", sa.String(16), nullable=False, server_default="all"),
        sa.Column("role_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("status", sa.String(16), nullable=False, server_default="queued"),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("error_kind", sa.String(120), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint(
            "table_sha256",
            "check",
            "checker_version",
            "params_hash",
            "row_scope",
            "role_hash",
            name="uq_table_checks_key",
        ),
    )
    op.create_index("ix_table_checks_table_sha256", "table_checks", ["table_sha256"])
    op.create_index("ix_table_checks_status", "table_checks", ["status"])


def downgrade() -> None:
    op.drop_index("ix_table_checks_status", table_name="table_checks")
    op.drop_index("ix_table_checks_table_sha256", table_name="table_checks")
    op.drop_table("table_checks")
