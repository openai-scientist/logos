"""The notice that tells a member a Workspace was given to them to run.

Revision ID: 20261231_0145
Revises: 20261226_0144
"""

from alembic import op

revision = "20261231_0145"
down_revision = "20261226_0144"
branch_labels = None
depends_on = None

# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
OLD_KINDS = (
    # the kinds of the other line of migrations too: it may have run before this one
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded', 'approval_requested', 'release_shared', "
    "'dataset_pending_approval', 'dataset_approved', 'dataset_rejected', "
    "'link_requested', 'link_decided', 'link_answered', "
    "'design_submitted', 'design_decided', "
    "'study_finished', 'tokens_requested', 'design_assigned', 'tokens_decided', "
    "'documents_read'"
)
NEW_KINDS = OLD_KINDS + ", 'workspace_assigned'"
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
    op.execute("DELETE FROM notification_emails WHERE kind = 'workspace_assigned'")
    op.execute("DELETE FROM notifications WHERE kind = 'workspace_assigned'")
    _check(OLD_KINDS)
