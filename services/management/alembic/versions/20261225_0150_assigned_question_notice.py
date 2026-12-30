"""Notice of a question given to a member to design.

Revision ID: 20261225_0150
Revises: 20261225_0149
Create Date: 2026-12-25
"""

from alembic import op

revision = "20261225_0150"
down_revision = "20261225_0149"
branch_labels = None
depends_on = None

# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
OLD_KINDS = (
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded', 'approval_requested', 'release_shared', "
    "'dataset_pending_approval', 'dataset_approved', 'dataset_rejected', "
    "'link_requested', 'link_decided', 'link_answered', "
    "'design_submitted', 'design_decided', "
    "'study_finished', 'tokens_requested'"
)
ADDED = "'design_assigned'"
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
    _check(f"{OLD_KINDS}, {ADDED}")


def downgrade() -> None:
    op.execute(f"DELETE FROM notification_emails WHERE kind IN ({ADDED})")
    op.execute(f"DELETE FROM notifications WHERE kind IN ({ADDED})")
    _check(OLD_KINDS)
