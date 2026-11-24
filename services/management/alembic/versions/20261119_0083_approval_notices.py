"""Approval notices: a request for authority tells the members who may vote on it.

Revision ID: 20261119_0083
Revises: 20261119_0082
Create Date: 2026-11-19
"""

from alembic import op

revision = "20261119_0083"
down_revision = "20261119_0082"
branch_labels = None
depends_on = None

KINDS = (
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded'"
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
    _kinds(", 'approval_requested'")


def downgrade() -> None:
    for table, _ in TABLES:
        op.execute(f"DELETE FROM {table} WHERE kind = 'approval_requested'")
    _kinds("")
