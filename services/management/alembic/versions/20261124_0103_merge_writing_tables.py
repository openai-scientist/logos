"""Join the two lines of migrations: the writing document versions and the writing-bank settings,
added on the writing branch after 20261022_0048, and the integration line that ends at
20261124_0102. It changes no table; a database at either head upgrades to this one.

Revision ID: 20261124_0103
Revises: 20261122_0050, 20261124_0102
Create Date: 2026-11-24
"""

revision = "20261124_0103"
down_revision = ("20261122_0050", "20261124_0102")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
