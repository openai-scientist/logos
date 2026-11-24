"""Approval requests, votes and authority receipts; votes and receipts are append-only.

Revision ID: 20261119_0073
Revises: 20261119_0072
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0073"
down_revision = "20261119_0072"
branch_labels = None
depends_on = None

KINDS = (
    "kind IN ('scientific_commitment', 'independent_review', 'resource', 'data_use', "
    "'data_release', 'governance_change')"
)


def upgrade() -> None:
    op.create_table(
        "approval_requests",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("subject_type", sa.String(40), nullable=False),
        sa.Column("subject_id", sa.String(64), nullable=False),
        sa.Column("subject_version", sa.Integer()),
        sa.Column("subject_digest", sa.String(64), nullable=False),
        sa.Column("summary", sa.JSON(), nullable=False),
        sa.Column("requested_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("idempotency_key", sa.String(200), nullable=False, unique=True),
        sa.Column("approver_roles", sa.JSON(), nullable=False),
        sa.Column("required_votes", sa.Integer(), nullable=False),
        sa.Column("policy_version", sa.String(40), nullable=False),
        sa.Column("state", sa.String(20), nullable=False),
        sa.Column("close_reason", sa.Text()),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("due_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.Column("closed_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(KINDS, name="ck_approval_requests_kind"),
        sa.CheckConstraint(
            "state IN ('requested', 'in_review', 'changes_requested', 'approved', 'rejected', "
            "'superseded', 'withdrawn')",
            name="ck_approval_requests_state",
        ),
        sa.CheckConstraint("required_votes >= 1", name="ck_approval_requests_votes"),
    )
    op.create_index(
        "ix_approval_requests_project_state", "approval_requests", ["project_id", "state"]
    )
    op.create_index(
        "ix_approval_requests_subject", "approval_requests", ["subject_type", "subject_id"]
    )
    op.create_table(
        "approval_votes",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "request_id",
            sa.Uuid(),
            sa.ForeignKey("approval_requests.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("voter_user_id", sa.Uuid(), nullable=False),
        sa.Column("subject_digest", sa.String(64), nullable=False),
        sa.Column("outcome", sa.String(20), nullable=False),
        sa.Column("reason", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "outcome IN ('approve', 'reject', 'request_changes')",
            name="ck_approval_votes_outcome",
        ),
        sa.UniqueConstraint("request_id", "voter_user_id", name="uq_approval_votes_voter"),
    )
    op.create_table(
        "authority_receipts",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("subject_type", sa.String(40), nullable=False),
        sa.Column("subject_id", sa.String(64), nullable=False),
        sa.Column("subject_version", sa.Integer()),
        sa.Column("subject_digest", sa.String(64), nullable=False),
        sa.Column("outcome", sa.String(20), nullable=False),
        sa.Column("decided_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("on_behalf_of_user_id", sa.Uuid()),
        sa.Column("approval_request_id", sa.Uuid()),
        sa.Column("decision_ref", sa.String(200)),
        sa.Column("vote_ids", sa.JSON(), nullable=False),
        sa.Column("policy_version", sa.String(40), nullable=False),
        sa.Column("previous_receipt_id", sa.Uuid()),
        sa.Column("receipt_sha256", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(KINDS, name="ck_authority_receipts_kind"),
        sa.CheckConstraint(
            "outcome IN ('approved', 'answered', 'unknown')", name="ck_authority_receipts_outcome"
        ),
        sa.UniqueConstraint("approval_request_id", name="uq_authority_receipts_request"),
        sa.UniqueConstraint("decision_ref", name="uq_authority_receipts_decision"),
    )
    op.create_index(
        "ix_authority_receipts_subject", "authority_receipts", ["subject_type", "subject_id"]
    )
    if op.get_bind().dialect.name == "postgresql":
        # audit_refuse_change() comes from the audit chain migration.
        op.execute(
            "CREATE TRIGGER authority_receipts_append_only BEFORE UPDATE OR DELETE ON "
            "authority_receipts FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()"
        )
        op.execute(
            "CREATE TRIGGER approval_votes_append_only BEFORE UPDATE OR DELETE ON "
            "approval_votes FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()"
        )


def downgrade() -> None:
    op.drop_table("authority_receipts")
    op.drop_table("approval_votes")
    op.drop_table("approval_requests")
