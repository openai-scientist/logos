"""Notices of a link between Workspaces: one asked of the Project Managers, one telling its
requester the decision, one telling the managers the requester's answer.

Revision ID: 20261209_0115
Revises: 20261208_0114
Create Date: 2026-12-09
"""

from alembic import op

revision = "20261209_0115"
down_revision = "20261208_0114"
branch_labels = None
depends_on = None

# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
OLD_KINDS = (
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded', 'approval_requested', 'release_shared', "
    "'dataset_pending_approval', 'dataset_approved', 'dataset_rejected'"
)
NEW_KINDS = OLD_KINDS + ", 'link_requested', 'link_decided', 'link_answered'"
KIND_CHECKS = (
    ("notifications", "ck_notifications_kind"),
    ("notification_emails", "ck_notification_emails_kind"),
)


def _check(kinds: str) -> None:
    for table, name in KIND_CHECKS:
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(name, type_="check")
            batch.create_check_constraint(name, f"kind IN ({kinds})")


def upgrade() -> None:
    _check(NEW_KINDS)


def downgrade() -> None:
    op.execute(
        "DELETE FROM notification_emails WHERE kind IN "
        "('link_requested', 'link_decided', 'link_answered')"
    )
    op.execute(
        "DELETE FROM notifications WHERE kind IN "
        "('link_requested', 'link_decided', 'link_answered')"
    )
    _check(OLD_KINDS)
