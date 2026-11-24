"""Share notices: the recipient of a shared release is told, member of the project or not.

Revision ID: 20261120_0092
Revises: 20261120_0091
Create Date: 2026-11-20
"""

from alembic import op

revision = "20261120_0092"
down_revision = "20261120_0091"
branch_labels = None
depends_on = None

KINDS = (
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded', 'approval_requested'"
)
TABLES = (
    ("notifications", "ck_notifications_kind"),
    ("notification_emails", "ck_notification_emails_kind"),
)


def _kinds(extra: str) -> None:
    for table, name in TABLES:
        op.drop_constraint(name, table, type_="check")
        op.create_check_constraint(name, table, f"kind IN ({KINDS}{extra})")


def upgrade() -> None:
    _kinds(", 'release_shared'")


def downgrade() -> None:
    for table, _ in TABLES:
        op.execute(f"DELETE FROM {table} WHERE kind = 'release_shared'")
    _kinds("")
