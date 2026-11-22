"""Drop the chat integrations: their tables go with the feature.

Revision ID: 20261122_0100
Revises: 20261122_0099
Create Date: 2026-11-22
"""

from alembic import op

revision = "20261122_0100"
down_revision = "20261122_0099"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_table("integration_deliveries")
    op.drop_table("project_integrations")


def downgrade() -> None:
    raise RuntimeError("The dropped integration tables are not restored.")
