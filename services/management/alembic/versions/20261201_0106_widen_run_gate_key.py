"""Match stored review gate keys to the width of decisions and consultations.

Revision ID: 20261201_0106
Revises: 20261127_0105
Create Date: 2026-12-01
"""

import sqlalchemy as sa

from alembic import op

revision = "20261201_0106"
down_revision = "20261127_0105"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column(
        "run_gates",
        "gate_key",
        existing_type=sa.String(32),
        type_=sa.String(200),
        existing_nullable=False,
    )


def downgrade() -> None:
    op.alter_column(
        "run_gates",
        "gate_key",
        existing_type=sa.String(200),
        type_=sa.String(32),
        existing_nullable=False,
    )
