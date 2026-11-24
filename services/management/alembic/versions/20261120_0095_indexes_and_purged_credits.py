"""Indexes the sweeps and lists filter by, and the credits a ledger purge removed.

`budget_accounts.purged_credits` keeps the credits of cost rows deleted past retention, so a
purge never gives credits back under the cap; `purged_before` is the newest cutoff it used.

Revision ID: 20261120_0095
Revises: 20261120_0094
Create Date: 2026-11-20
"""

import sqlalchemy as sa

from alembic import op

revision = "20261120_0095"
down_revision = "20261120_0094"
branch_labels = None
depends_on = None

OPEN_STAGES = "status IN ('PENDING', 'RUNNING')"
UNSETTLED = "settled_at IS NULL"
ASSIGNED = "state = 'assigned'"

INDEXES = [
    ("ix_run_events_stage_created", "run_events", ["stage_run_id", "created_at"]),
    ("ix_cost_entries_occurred", "cost_entries", ["occurred_at"]),
    ("ix_monitoring_events_created", "monitoring_events", ["created_at"]),
    ("ix_model_leases_consultation", "model_leases", ["consultation_id"]),
    ("ix_run_gates_run", "run_gates", ["run_id"]),
    ("ix_run_gates_stage_run", "run_gates", ["stage_run_id"]),
    ("ix_run_artifacts_run", "run_artifacts", ["run_id"]),
    ("ix_notifications_project", "notifications", ["project_id"]),
    ("ix_notifications_run", "notifications", ["run_id"]),
    ("ix_review_assignments_run", "review_assignments", ["run_id"]),
]


def upgrade() -> None:
    op.add_column(
        "budget_accounts",
        sa.Column("purged_credits", sa.BigInteger(), nullable=False, server_default="0"),
    )
    op.add_column(
        "budget_accounts", sa.Column("purged_before", sa.DateTime(timezone=True), nullable=True)
    )
    for name, table, columns in INDEXES:
        op.create_index(name, table, columns)
    # The primary key (run_id, seq) already serves it.
    op.drop_index("ix_run_events_run_id_seq", table_name="run_events")
    op.create_index(
        "ix_stage_runs_open",
        "stage_runs",
        ["status"],
        postgresql_where=sa.text(OPEN_STAGES),
        sqlite_where=sa.text(OPEN_STAGES),
    )
    op.create_index(
        "ix_engine_commands_unsettled",
        "engine_commands",
        ["first_sent_at"],
        postgresql_where=sa.text(UNSETTLED),
        sqlite_where=sa.text(UNSETTLED),
    )
    op.create_index(
        "uq_review_assignments_assigned",
        "review_assignments",
        ["run_id", "reviewer_user_id"],
        unique=True,
        postgresql_where=sa.text(ASSIGNED),
        sqlite_where=sa.text(ASSIGNED),
    )
    op.create_index(
        "uq_approval_policies_project_version",
        "approval_policies",
        ["project_id", "version"],
        unique=True,
    )


def downgrade() -> None:
    for name in (
        "uq_approval_policies_project_version",
        "uq_review_assignments_assigned",
        "ix_engine_commands_unsettled",
        "ix_stage_runs_open",
    ):
        op.drop_index(name)
    op.create_index("ix_run_events_run_id_seq", "run_events", ["run_id", "seq"])
    for name, table, _ in reversed(INDEXES):
        op.drop_index(name, table_name=table)
    op.drop_column("budget_accounts", "purged_before")
    op.drop_column("budget_accounts", "purged_credits")
