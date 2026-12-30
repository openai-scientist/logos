"""Requests for a higher monthly token limit, and the notice of their answer.

Revision ID: 20261228_0153
Revises: 20261227_0152
Create Date: 2026-12-28
"""

import sqlalchemy as sa

from alembic import op

revision = "20261228_0153"
down_revision = "20261227_0152"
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
    "'study_finished', 'tokens_requested', 'design_assigned'"
)
ADDED = "'tokens_decided'"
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
    op.create_table(
        "token_requests",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("requested_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("message", sa.Text()),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("asked_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("decided_by_user_id", sa.Uuid()),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.Column("reason", sa.Text()),
        sa.Column("token_limit", sa.BigInteger()),
        sa.CheckConstraint(
            "status IN ('open', 'approved', 'rejected')", name="ck_token_requests_status"
        ),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["requested_by_user_id"], ["users.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["decided_by_user_id"], ["users.id"], ondelete="RESTRICT"),
    )
    op.create_index("ix_token_requests_project", "token_requests", ["project_id", "created_at"])
    op.create_index(
        "uq_token_requests_open",
        "token_requests",
        ["project_id", "requested_by_user_id"],
        unique=True,
        postgresql_where=sa.text("status = 'open'"),
        sqlite_where=sa.text("status = 'open'"),
    )
    _check(f"{OLD_KINDS}, {ADDED}")


def downgrade() -> None:
    op.execute(f"DELETE FROM notification_emails WHERE kind IN ({ADDED})")
    op.execute(f"DELETE FROM notifications WHERE kind IN ({ADDED})")
    _check(OLD_KINDS)
    op.drop_table("token_requests")
