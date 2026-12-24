"""Join the two lines of migrations that left 20261215_0141: the stage Workspaces up to the project
slugs, and the drop of the old research run tables. Nothing changes here.

A database already on the first line runs the drop with this upgrade. The drop is not reversible:
back the database up first (see ``20261220_0142_drop_research_runs``).

Revision ID: 20261225_0148
Revises: 20261224_0147, 20261220_0142
"""

revision = "20261225_0148"
down_revision = ("20261224_0147", "20261220_0142")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
