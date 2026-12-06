"""The domain outbox and its readers' places.

Revision ID: 20261119_0079
Revises: 20261119_0078
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0079"
down_revision = "20261119_0078"
branch_labels = None
depends_on = None

# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
REFUSE_CHANGE_SQL = """
CREATE OR REPLACE FUNCTION domain_events_refuse_change() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'domain events are only added' USING ERRCODE = 'insufficient_privilege';
END;
$$ LANGUAGE plpgsql
"""
APPEND_ONLY_TRIGGER = (
    "CREATE TRIGGER domain_events_append_only BEFORE UPDATE OR DELETE ON domain_events "
    "FOR EACH ROW EXECUTE FUNCTION domain_events_refuse_change()"
)


def upgrade() -> None:
    op.create_table(
        "domain_events",
        sa.Column(
            "seq",
            sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
            primary_key=True,
            autoincrement=True,
        ),
        sa.Column("event_id", sa.Uuid(), nullable=False, unique=True),
        sa.Column("type", sa.String(80), nullable=False, index=True),
        sa.Column("aggregate_type", sa.String(60), nullable=False),
        sa.Column("aggregate_id", sa.String(64), nullable=False),
        sa.Column("project_id", sa.Uuid(), index=True),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "domain_event_cursors",
        sa.Column("consumer", sa.String(60), primary_key=True),
        sa.Column("last_seq", sa.BigInteger(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    if op.get_bind().dialect.name == "postgresql":
        # Events are only added.
        op.execute(REFUSE_CHANGE_SQL)
        op.execute(APPEND_ONLY_TRIGGER)


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP TRIGGER IF EXISTS domain_events_append_only ON domain_events")
        op.execute("DROP FUNCTION IF EXISTS domain_events_refuse_change()")
    op.drop_table("domain_event_cursors")
    op.drop_table("domain_events")
