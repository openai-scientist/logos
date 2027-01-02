"""Project credits, the studies they paid for, the receiving account, payment orders and the
transfers SePay reports; and the notices about them.

The first project of each owner gets the Free credit, as a new one does.

Revision ID: 20270102_0159
Revises: 20261231_0158
Create Date: 2027-01-02
"""

from datetime import UTC, datetime
from uuid import uuid4

import sqlalchemy as sa

from alembic import op

revision = "20270102_0159"
down_revision = "20261231_0158"
branch_labels = None
depends_on = None

FREE_CREDITS = 1
# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
OLD_KINDS = (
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
ADDED = "'studies_added', 'studies_low', 'plan_ending'"
KIND_CHECKS = (
    ("notifications", "ck_notifications_kind"),
    ("notification_emails", "ck_notification_emails_kind"),
)


def _check(kinds: str) -> None:
    for table, name in KIND_CHECKS:
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(name, type_="check")
            batch.create_check_constraint(name, f"kind IN ({kinds})")


def _moment(name: str, nullable: bool = False) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=nullable)


def upgrade() -> None:
    _check(f"{OLD_KINDS}, {ADDED}")
    grants = op.create_table(
        "credit_grants",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("amount", sa.BigInteger(), nullable=False),
        sa.Column("used", sa.BigInteger(), nullable=False),
        _moment("expires_at", nullable=True),
        _moment("reminded_at", nullable=True),
        sa.Column("user_id", sa.Uuid()),
        sa.Column("order_id", sa.Uuid()),
        sa.Column("reason", sa.Text()),
        _moment("created_at"),
        sa.CheckConstraint(
            "kind IN ('plus', 'pro', 'free', 'topup')", name="ck_credit_grants_kind"
        ),
        sa.CheckConstraint("used >= 0 AND used <= amount", name="ck_credit_grants_used"),
        sa.UniqueConstraint("order_id", name="uq_credit_grants_order"),
    )
    op.create_index("ix_credit_grants_project", "credit_grants", ["project_id"])
    op.create_index(
        "uq_credit_grants_free",
        "credit_grants",
        ["user_id"],
        unique=True,
        postgresql_where=sa.text("kind = 'free'"),
        sqlite_where=sa.text("kind = 'free'"),
    )
    op.create_table(
        "study_credits",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("grant_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.Uuid()),
        _moment("created_at"),
        sa.UniqueConstraint("run_id", name="uq_study_credits_run"),
    )
    op.create_index("ix_study_credits_project", "study_credits", ["project_id"])
    op.create_table(
        "payment_account",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("test_mode", sa.Boolean(), nullable=False),
        sa.Column("bank", sa.String(50), nullable=False),
        sa.Column("number", sa.String(50), nullable=False),
        sa.Column("holder", sa.String(200)),
        sa.Column("secret_encrypted", sa.Text()),
        sa.Column("updated_by_user_id", sa.Uuid()),
        _moment("updated_at"),
        sa.CheckConstraint("id = 1", name="ck_payment_account_one"),
    )
    op.create_table(
        "payment_orders",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("code", sa.String(32), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("product", sa.String(16), nullable=False),
        sa.Column("credits", sa.BigInteger(), nullable=False),
        sa.Column("vnd", sa.BigInteger(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        _moment("created_at"),
        _moment("expires_at"),
        _moment("paid_at", nullable=True),
        sa.CheckConstraint("product IN ('plus', 'pro', 'topup')", name="ck_payment_orders_product"),
        sa.CheckConstraint("status IN ('pending', 'paid')", name="ck_payment_orders_status"),
        sa.UniqueConstraint("code", name="uq_payment_orders_code"),
    )
    op.create_index("ix_payment_orders_project", "payment_orders", ["project_id"])
    op.create_table(
        "payment_transactions",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=False),
        sa.Column("amount", sa.BigInteger(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("reference", sa.String(200)),
        sa.Column("order_id", sa.Uuid()),
        sa.Column("outcome", sa.String(16), nullable=False),
        _moment("received_at"),
        sa.CheckConstraint(
            "outcome IN ('credited', 'no_order', 'wrong_amount', 'paid_before', 'settled')",
            name="ck_payment_transactions_outcome",
        ),
    )

    projects = sa.table(
        "projects",
        sa.column("id", sa.Uuid()),
        sa.column("owner_user_id", sa.Uuid()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    first: dict = {}
    for project_id, owner in op.get_bind().execute(
        sa.select(projects.c.id, projects.c.owner_user_id).order_by(
            projects.c.created_at, projects.c.id
        )
    ):
        if owner is not None:
            first.setdefault(owner, project_id)
    now = datetime.now(UTC)
    if first:
        op.bulk_insert(
            grants,
            [
                {"id": uuid4(), "project_id": project_id, "kind": "free", "amount": FREE_CREDITS,
                 "used": 0, "user_id": owner, "created_at": now}
                for owner, project_id in first.items()
            ],
        )  # fmt: skip


def downgrade() -> None:
    op.drop_table("payment_transactions")
    op.drop_table("payment_orders")
    op.drop_table("payment_account")
    op.drop_table("study_credits")
    op.drop_table("credit_grants")
    op.execute(f"DELETE FROM notification_emails WHERE kind IN ({ADDED})")
    op.execute(f"DELETE FROM notifications WHERE kind IN ({ADDED})")
    _check(OLD_KINDS)
