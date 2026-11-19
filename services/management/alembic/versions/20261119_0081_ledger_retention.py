"""The cost ledger is a financial record: only added to, kept after its project, purged by age.

Its rows lose their foreign keys to projects and runs, so deleting a project no longer deletes
what it spent. On Postgres a trigger refuses any UPDATE, and any DELETE except inside a purge
transaction (`SET LOCAL logos.ledger_purge = 'on'`), which removes only rows past retention.

Revision ID: 20261119_0081
Revises: 20261119_0080
Create Date: 2026-11-19
"""

from alembic import op

revision = "20261119_0081"
down_revision = "20261119_0080"
branch_labels = None
depends_on = None

# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
REFUSE_CHANGE_SQL = """
CREATE OR REPLACE FUNCTION cost_entries_refuse_change() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'DELETE' AND current_setting('logos.ledger_purge', true) = 'on' THEN
        RETURN OLD;
    END IF;
    RAISE EXCEPTION 'the cost ledger is only added to' USING ERRCODE = 'insufficient_privilege';
END;
$$ LANGUAGE plpgsql
"""
APPEND_ONLY_TRIGGER = (
    "CREATE TRIGGER cost_entries_append_only BEFORE UPDATE OR DELETE ON cost_entries "
    "FOR EACH ROW EXECUTE FUNCTION cost_entries_refuse_change()"
)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.drop_constraint("cost_entries_project_id_fkey", "cost_entries", type_="foreignkey")
    op.drop_constraint("cost_entries_run_id_fkey", "cost_entries", type_="foreignkey")
    op.execute(REFUSE_CHANGE_SQL)
    op.execute(APPEND_ONLY_TRIGGER)


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute("DROP TRIGGER IF EXISTS cost_entries_append_only ON cost_entries")
    op.execute("DROP FUNCTION IF EXISTS cost_entries_refuse_change()")
    # Rows of deleted projects cannot point at them again; they go before the keys return.
    op.execute("DELETE FROM cost_entries WHERE project_id NOT IN (SELECT id FROM projects)")
    op.execute("DELETE FROM cost_entries WHERE run_id NOT IN (SELECT id FROM research_runs)")
    op.create_foreign_key(
        "cost_entries_project_id_fkey",
        "cost_entries",
        "projects",
        ["project_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_foreign_key(
        "cost_entries_run_id_fkey",
        "cost_entries",
        "research_runs",
        ["run_id"],
        ["id"],
        ondelete="RESTRICT",
    )
