"""The "explore" model role: Data Formulator's own connection, apart from the research stages.

Revision ID: 20261209_0121
Revises: 20261209_0120
"""

from alembic import op

revision = "20261209_0121"
down_revision = "20261209_0120"
branch_labels = None
depends_on = None

NAME = "ck_model_profiles_role"


def _swap(roles: str) -> None:
    with op.batch_alter_table("model_profiles") as batch:
        batch.drop_constraint(NAME, type_="check")
        batch.create_check_constraint(NAME, f"role IN ({roles})")


def upgrade() -> None:
    _swap("'stage','review','explore'")


def downgrade() -> None:
    op.execute("DELETE FROM model_profiles WHERE role = 'explore'")
    _swap("'stage','review'")
