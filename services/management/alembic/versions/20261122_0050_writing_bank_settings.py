"""Which writing-bank journals and research contexts the admin offers, and the default one.

The journals and contexts themselves live in the writing bank; these tables hold only the
admin's choices. A journal without a row is not offered; a context without a choice is.

Revision ID: 20261122_0050
Revises: 20261104_0049
Create Date: 2026-11-22
"""

import sqlalchemy as sa

from alembic import op

revision = "20261122_0050"
down_revision = "20261104_0049"
branch_labels = None
depends_on = None


def _who_and_when() -> list[sa.Column]:
    return [
        sa.Column(
            "updated_by_user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    ]


def upgrade() -> None:
    op.create_table(
        "writing_bank_journals",
        sa.Column("journal_id", sa.String(64), primary_key=True),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        *_who_and_when(),
    )
    op.create_table(
        "writing_bank_contexts",
        sa.Column("journal_id", sa.String(64), primary_key=True),
        sa.Column("context_id", sa.String(64), primary_key=True),
        sa.Column("enabled", sa.Boolean()),
        sa.Column("is_default", sa.Boolean(), nullable=False, server_default=sa.false()),
        *_who_and_when(),
    )
    op.create_index(
        "uq_writing_bank_contexts_default",
        "writing_bank_contexts",
        ["is_default"],
        unique=True,
        postgresql_where=sa.text("is_default"),
        sqlite_where=sa.text("is_default"),
    )


def downgrade() -> None:
    op.drop_index("uq_writing_bank_contexts_default", table_name="writing_bank_contexts")
    op.drop_table("writing_bank_contexts")
    op.drop_table("writing_bank_journals")
