"""Seal receipts: a seal names the authority receipt of the accept that wrote it.

A seal written before this has no receipt and is no longer handed to later stages.

Revision ID: 20261119_0085
Revises: 20261119_0084
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0085"
down_revision = "20261119_0084"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("research_seals", sa.Column("receipt_id", sa.Uuid()))


def downgrade() -> None:
    op.drop_column("research_seals", "receipt_id")
