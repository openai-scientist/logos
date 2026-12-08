"""The phases of the method a Skill version serves (``phases`` of its frontmatter), one row per
version that names some.

Revision ID: 20261208_0112
Revises: 20261208_0111
Create Date: 2026-12-08
"""

import sqlalchemy as sa

from alembic import op

revision = "20261208_0112"
down_revision = "20261208_0111"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "skill_version_phases",
        sa.Column(
            "version_id",
            sa.Uuid(),
            sa.ForeignKey("skill_versions.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("phases", sa.JSON(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("skill_version_phases")
