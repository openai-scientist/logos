"""A request to move from the data stage to the question stage, decided by a Project Manager.

Revision ID: 20261209_0140
Revises: 20261209_0130
Create Date: 2026-12-09
"""

import sqlalchemy as sa

from alembic import op

revision = "20261209_0140"
down_revision = "20261209_0130"
branch_labels = None
depends_on = None

OLD_KINDS = (
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded', 'approval_requested', 'release_shared', "
    "'dataset_pending_approval', 'dataset_approved', 'dataset_rejected', "
    "'link_requested', 'link_decided', 'link_answered'"
)
HANDOFF_KINDS = (
    "handoff_pending_approval",
    "handoff_approved",
    "handoff_changes_requested",
    "handoff_rejected",
)
NEW_KINDS = OLD_KINDS + ", " + ", ".join(f"'{kind}'" for kind in HANDOFF_KINDS)
KIND_CHECKS = (
    ("notifications", "ck_notifications_kind"),
    ("notification_emails", "ck_notification_emails_kind"),
)


def upgrade() -> None:
    op.create_table(
        "stage_handoffs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "data_workspace_id",
            sa.Uuid(),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("data_seq", sa.BigInteger(), nullable=False),
        sa.Column(
            "question_workspace_id", sa.Uuid(), sa.ForeignKey("workspaces.id", ondelete="SET NULL")
        ),
        sa.Column("requested_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("state", sa.String(20), nullable=False, server_default="submitted"),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("digest", sa.String(64), nullable=False),
        sa.Column("decided_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("reason", sa.Text()),
        sa.Column("conditions", sa.Text()),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.Column("answered_at", sa.DateTime(timezone=True)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "state IN ('submitted', 'changes_requested', 'approved', 'rejected', "
            "'accepted', 'declined')",
            name="ck_stage_handoffs_state",
        ),
    )
    op.create_index("ix_stage_handoffs_project", "stage_handoffs", ["project_id", "created_at"])
    for table, name in KIND_CHECKS:
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(name, type_="check")
            batch.create_check_constraint(name, f"kind IN ({NEW_KINDS})")


def downgrade() -> None:
    kinds = ", ".join(f"'{kind}'" for kind in HANDOFF_KINDS)
    for table, name in KIND_CHECKS:
        op.execute(f"DELETE FROM {table} WHERE kind IN ({kinds})")
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(name, type_="check")
            batch.create_check_constraint(name, f"kind IN ({OLD_KINDS})")
    op.drop_index("ix_stage_handoffs_project", table_name="stage_handoffs")
    op.drop_table("stage_handoffs")
