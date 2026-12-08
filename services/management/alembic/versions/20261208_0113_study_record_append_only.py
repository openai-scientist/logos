"""The Study Record is only added to.

On Postgres a trigger refuses any UPDATE of ``study_records`` and any DELETE except inside the
removal of a project (``SET LOCAL logos.study_removal = 'on'``): a Workspace's kept record is the
record up to its last ``seq``, which holds only if no record changes after it is written.

Revision ID: 20261208_0113
Revises: 20261208_0112
Create Date: 2026-12-08
"""

from alembic import op

revision = "20261208_0113"
down_revision = "20261208_0112"
branch_labels = None
depends_on = None

# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
REFUSE_CHANGE_SQL = """
CREATE OR REPLACE FUNCTION study_records_refuse_change() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'DELETE' AND current_setting('logos.study_removal', true) = 'on' THEN
        RETURN OLD;
    END IF;
    RAISE EXCEPTION 'the Study Record is only added to' USING ERRCODE = 'insufficient_privilege';
END;
$$ LANGUAGE plpgsql
"""
APPEND_ONLY_TRIGGER = (
    "CREATE TRIGGER study_records_append_only BEFORE UPDATE OR DELETE ON study_records "
    "FOR EACH ROW EXECUTE FUNCTION study_records_refuse_change()"
)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute(REFUSE_CHANGE_SQL)
    op.execute(APPEND_ONLY_TRIGGER)


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute("DROP TRIGGER IF EXISTS study_records_append_only ON study_records")
    op.execute("DROP FUNCTION IF EXISTS study_records_refuse_change()")
