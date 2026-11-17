"""A disclosure level above standard belongs to a locally held version only.

Only a local runner applies a disclosure level; nothing limits a file the Platform holds. A
Platform-held version marked 'strict' therefore claims a protection that is never in force. Such
rows are rewritten to 'standard' before the constraint is added: the engine passes no disclosure
on the platform path, so the value was never read and nothing is lost by making the row truthful.

Revision ID: 20261111_0068
Revises: 20261109_0067
Create Date: 2026-11-11
"""

from alembic import op

revision = "20261111_0068"
down_revision = "20261109_0067"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_dataset_versions_disclosure_storage"


def upgrade() -> None:
    op.execute(
        "UPDATE dataset_versions SET disclosure = 'standard' "
        "WHERE storage = 'platform' AND disclosure = 'strict'"
    )
    op.create_check_constraint(
        CONSTRAINT, "dataset_versions", "disclosure = 'standard' OR storage = 'local'"
    )


def downgrade() -> None:
    op.drop_constraint(CONSTRAINT, "dataset_versions", type_="check")
