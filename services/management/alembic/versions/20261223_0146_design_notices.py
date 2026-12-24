"""Notices of a design (submitted, decided), and the status of projects with an open stage Run.

Revision ID: 20261223_0146
Revises: 20261220_0145
Create Date: 2026-12-23
"""

from alembic import op

revision = "20261223_0146"
down_revision = "20261220_0145"
branch_labels = None
depends_on = None

# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
OLD_KINDS = (
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded', 'approval_requested', 'release_shared', "
    "'dataset_pending_approval', 'dataset_approved', 'dataset_rejected', "
    "'link_requested', 'link_decided', 'link_answered'"
)
ADDED = "'design_submitted', 'design_decided'"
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
    # From now on an open Run of a stage makes a project `researching`; those already open too.
    op.execute(
        """
        UPDATE projects SET status = 'researching'
        WHERE status IN ('draft', 'data_ready') AND EXISTS (
            SELECT 1 FROM study_records s JOIN workspaces w ON w.id = s.workspace_id
            WHERE s.study_id = projects.id AND s.kind = 'run.started'
              AND w.kind IN ('data', 'question', 'design', 'execution')
              AND NOT EXISTS (
                SELECT 1 FROM study_records f
                WHERE f.workspace_id = s.workspace_id AND f.object_id = s.object_id
                  AND f.kind = 'run.finished'
              )
        )
        """
    )


def downgrade() -> None:
    # The older code derives a project's status again at its next dataset or run change.
    op.execute(f"DELETE FROM notification_emails WHERE kind IN ({ADDED})")
    op.execute(f"DELETE FROM notifications WHERE kind IN ({ADDED})")
    _check(OLD_KINDS)
