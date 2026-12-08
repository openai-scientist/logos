"""A dataset a Researcher adds waits for a Project Manager's approval.

Replaces the per-person requests to use a dataset (dataset_use_requests).

Revision ID: 20261201_0105
Revises: 20261201_0104
Create Date: 2026-12-01
"""

import sqlalchemy as sa

from alembic import op

revision = "20261201_0105"
down_revision = "20261201_0104"
branch_labels = None
depends_on = None

OLD_KINDS = (
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded', 'approval_requested', 'release_shared'"
)
DATASET_KINDS = ("dataset_pending_approval", "dataset_approved", "dataset_rejected")
NEW_KINDS = OLD_KINDS + ", " + ", ".join(f"'{kind}'" for kind in DATASET_KINDS)
KIND_CHECKS = (
    ("notifications", "ck_notifications_kind"),
    ("notification_emails", "ck_notification_emails_kind"),
)


def upgrade() -> None:
    with op.batch_alter_table("datasets") as batch:
        batch.add_column(
            sa.Column("approval_status", sa.String(16), nullable=False, server_default="approved")
        )
        batch.add_column(
            sa.Column(
                "approval_decided_by_user_id",
                sa.Uuid(),
                sa.ForeignKey("users.id", ondelete="SET NULL"),
            )
        )
        batch.add_column(sa.Column("approval_decided_at", sa.DateTime(timezone=True)))
        batch.add_column(sa.Column("approval_note", sa.Text()))
        batch.create_check_constraint(
            "ck_datasets_approval_status",
            "approval_status IN ('pending', 'approved', 'rejected')",
        )
    with op.batch_alter_table("notifications") as batch:
        batch.add_column(
            sa.Column("dataset_id", sa.Uuid(), sa.ForeignKey("datasets.id", ondelete="CASCADE"))
        )
        batch.add_column(sa.Column("note", sa.Text()))
    for table, name in KIND_CHECKS:
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(name, type_="check")
            batch.create_check_constraint(name, f"kind IN ({NEW_KINDS})")
    op.drop_index("ix_dataset_use_requests_project_status", table_name="dataset_use_requests")
    op.drop_index("uq_dataset_use_requests_open", table_name="dataset_use_requests")
    op.drop_table("dataset_use_requests")


def downgrade() -> None:
    op.create_table(
        "dataset_use_requests",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "dataset_id",
            sa.Uuid(),
            sa.ForeignKey("datasets.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "requester_user_id",
            sa.Uuid(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("steward_user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="requested"),
        sa.Column("decided_by_user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("decision_note", sa.Text()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "status IN ('requested', 'approved', 'rejected', 'cancelled')",
            name="ck_dataset_use_requests_status",
        ),
    )
    op.create_index(
        "uq_dataset_use_requests_open",
        "dataset_use_requests",
        ["dataset_id", "requester_user_id"],
        unique=True,
        postgresql_where=sa.text("status = 'requested'"),
        sqlite_where=sa.text("status = 'requested'"),
    )
    op.create_index(
        "ix_dataset_use_requests_project_status", "dataset_use_requests", ["project_id", "status"]
    )
    kinds = ", ".join(f"'{kind}'" for kind in DATASET_KINDS)
    for table, name in KIND_CHECKS:
        op.execute(f"DELETE FROM {table} WHERE kind IN ({kinds})")
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(name, type_="check")
            batch.create_check_constraint(name, f"kind IN ({OLD_KINDS})")
    with op.batch_alter_table("notifications") as batch:
        batch.drop_column("note")
        batch.drop_column("dataset_id")
    with op.batch_alter_table("datasets") as batch:
        batch.drop_constraint("ck_datasets_approval_status", type_="check")
        batch.drop_column("approval_note")
        batch.drop_column("approval_decided_at")
        batch.drop_column("approval_decided_by_user_id")
        batch.drop_column("approval_status")
