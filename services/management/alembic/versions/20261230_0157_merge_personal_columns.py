"""Join the two lines of migrations: the reading of personal columns, and the Runs' own.

Revision ID: 20261230_0157
Revises: 20261230_0156, 20261226_0144
Create Date: 2026-12-30
"""

revision = "20261230_0157"
down_revision = ("20261230_0156", "20261226_0144")
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Both lines are applied before it; it changes nothing itself."""


def downgrade() -> None:
    """The lines part again."""
