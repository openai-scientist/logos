"""Join the two lines of migrations: the notice of an assigned Workspace, and the Runs' own. The
kinds of both are said once more, as each line set them without the other's.

Revision ID: 20261231_0158
Revises: 20261230_0157, 20261231_0145
"""

from alembic import op

revision = "20261231_0158"
down_revision = ("20261230_0157", "20261231_0145")
branch_labels = None
depends_on = None

# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
KINDS = (
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded', 'approval_requested', 'release_shared', "
    "'dataset_pending_approval', 'dataset_approved', 'dataset_rejected', "
    "'link_requested', 'link_decided', 'link_answered', "
    "'design_submitted', 'design_decided', "
    "'study_finished', 'tokens_requested', 'design_assigned', 'tokens_decided', "
    "'documents_read', 'workspace_assigned'"
)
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
    _check(KINDS)


def downgrade() -> None:
    pass  # the kinds stay: each line takes back its own
