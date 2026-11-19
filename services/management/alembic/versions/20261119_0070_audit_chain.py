"""Audit becomes append-only and tamper-evident: a hash chain, checkpoints and incidents.

Rows written before this revision stay unchained; the integrity report says they cannot be
proven. The database refuses to update or delete audit evidence, except redacting details to
`{}` and the actor link set to NULL, which leave the chained hash intact.

Revision ID: 20261119_0070
Revises: 20261119_0069
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0070"
down_revision = "20261119_0069"
branch_labels = None
depends_on = None

APPEND_ONLY_SQL = """
CREATE OR REPLACE FUNCTION audit_refuse_change() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'audit evidence is never deleted' USING ERRCODE = 'insufficient_privilege';
    END IF;
    IF TG_TABLE_NAME <> 'audit_events' THEN
        RAISE EXCEPTION 'audit evidence is never changed' USING ERRCODE = 'insufficient_privilege';
    END IF;
    IF (to_jsonb(NEW) - 'details' - 'actor_user_id')
           = (to_jsonb(OLD) - 'details' - 'actor_user_id')
       AND (NEW.details::jsonb = OLD.details::jsonb OR NEW.details::jsonb = '{}'::jsonb)
       AND (NEW.actor_user_id IS NOT DISTINCT FROM OLD.actor_user_id OR NEW.actor_user_id IS NULL)
    THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION 'audit evidence is never changed' USING ERRCODE = 'insufficient_privilege';
END;
$$ LANGUAGE plpgsql;
"""


def upgrade() -> None:
    columns = (
        sa.Column("actor_kind", sa.String(20), nullable=False, server_default="user"),
        sa.Column("on_behalf_of_user_id", sa.Uuid()),
        sa.Column("outcome", sa.String(20), nullable=False, server_default="allowed"),
        sa.Column("error_code", sa.String(64)),
        sa.Column("command_id", sa.String(64)),
        sa.Column("source_event_id", sa.String(120)),
        sa.Column("policy_version", sa.String(64)),
        sa.Column("chain", sa.String(64)),
        sa.Column("seq", sa.BigInteger()),
        sa.Column("prev_hash", sa.String(64)),
        sa.Column("row_hash", sa.String(64)),
        sa.Column("details_sha256", sa.String(64)),
    )
    for column in columns:
        op.add_column("audit_events", column)
    op.create_index("uq_audit_chain_seq", "audit_events", ["chain", "seq"], unique=True)
    op.create_index("uq_audit_source_event", "audit_events", ["source_event_id"], unique=True)

    op.create_table(
        "audit_chain_heads",
        sa.Column("chain", sa.String(64), primary_key=True),
        sa.Column("seq", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("row_hash", sa.String(64)),
    )
    op.execute("INSERT INTO audit_chain_heads (chain, seq) VALUES ('platform', 0)")

    op.create_table(
        "audit_checkpoints",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("chain", sa.String(64), nullable=False),
        sa.Column("seq_from", sa.BigInteger(), nullable=False),
        sa.Column("seq_to", sa.BigInteger(), nullable=False),
        sa.Column("block_hash", sa.String(64), nullable=False),
        sa.Column("prev_checkpoint_hash", sa.String(64)),
        sa.Column("checkpoint_hash", sa.String(64), nullable=False),
        sa.Column("signature", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "uq_audit_checkpoint_end", "audit_checkpoints", ["chain", "seq_to"], unique=True
    )

    op.create_table(
        "incidents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("kind", sa.String(60), nullable=False),
        sa.Column("subject", sa.String(120), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("opened_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True)),
    )
    op.create_index(
        "uq_incidents_open",
        "incidents",
        ["kind", "subject"],
        unique=True,
        postgresql_where=sa.text("status = 'open'"),
    )

    op.execute(APPEND_ONLY_SQL)
    op.execute(
        "CREATE TRIGGER audit_events_append_only BEFORE UPDATE OR DELETE ON audit_events "
        "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()"
    )
    op.execute(
        "CREATE TRIGGER audit_checkpoints_append_only BEFORE UPDATE OR DELETE ON audit_checkpoints "
        "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS audit_checkpoints_append_only ON audit_checkpoints")
    op.execute("DROP TRIGGER IF EXISTS audit_events_append_only ON audit_events")
    op.execute("DROP FUNCTION IF EXISTS audit_refuse_change()")
    op.drop_table("incidents")
    op.drop_table("audit_checkpoints")
    op.drop_table("audit_chain_heads")
    op.drop_index("uq_audit_source_event", table_name="audit_events")
    op.drop_index("uq_audit_chain_seq", table_name="audit_events")
    for name in (
        "details_sha256",
        "row_hash",
        "prev_hash",
        "seq",
        "chain",
        "policy_version",
        "source_event_id",
        "command_id",
        "error_code",
        "outcome",
        "on_behalf_of_user_id",
        "actor_kind",
    ):
        op.drop_column("audit_events", name)
