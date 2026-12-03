"""Join the dataset line (column classifications, use requests, dataset approval) and the line that
widens the run gate key. It changes no table; a database at either head upgrades to this one.

Revision ID: 20261203_0107
Revises: 20261201_0105, 20261201_0106
Create Date: 2026-12-03
"""

revision = "20261203_0107"
down_revision = ("20261201_0105", "20261201_0106")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
