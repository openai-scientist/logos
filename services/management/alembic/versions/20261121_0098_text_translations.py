"""Paragraphs a stage wrote in English, kept in the language the project is read in.

A run's translations are its own: they go with the run and their tokens count in its budget and
in the cost ledger (source 'translation').

Revision ID: 20261121_0098
Revises: 20261121_0097
Create Date: 2026-11-21
"""

import sqlalchemy as sa

from alembic import op

revision = "20261121_0098"
down_revision = "20261121_0097"
branch_labels = None
depends_on = None

SOURCES = "source IN ('stage','consultation'{})"


def upgrade() -> None:
    op.create_table(
        "text_translations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(),
            sa.ForeignKey("research_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("language", sa.String(8), nullable=False),
        sa.Column("source_sha256", sa.String(64), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("translated", sa.Boolean(), nullable=False),
        sa.Column("tokens_used", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "run_id", "language", "source_sha256", name="uq_text_translations_source"
        ),
    )
    with op.batch_alter_table("cost_entries") as batch:
        batch.drop_constraint("ck_cost_entries_source", type_="check")
        batch.create_check_constraint("ck_cost_entries_source", SOURCES.format(",'translation'"))


def downgrade() -> None:
    op.execute("DELETE FROM cost_entries WHERE source = 'translation'")
    with op.batch_alter_table("cost_entries") as batch:
        batch.drop_constraint("ck_cost_entries_source", type_="check")
        batch.create_check_constraint("ck_cost_entries_source", SOURCES.format(""))
    op.drop_table("text_translations")
