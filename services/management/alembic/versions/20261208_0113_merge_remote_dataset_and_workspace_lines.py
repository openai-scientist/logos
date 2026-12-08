"""Join the remote dataset line (classifications, use requests, approval, run gate key) and the
Workspace line (Study Record, lifecycle, costs, skills, agent memory, skill phases). It changes no
table; a database at either head upgrades to this one.

Revision ID: 20261208_0113
Revises: 20261203_0107, 20261208_0112
Create Date: 2026-12-08
"""

revision = "20261208_0113"
down_revision = ("20261203_0107", "20261208_0112")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
