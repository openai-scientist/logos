"""Re-authentication: a session keeps when its person last entered a re-authentication code.

Revision ID: 20261120_0088
Revises: 20261120_0087
Create Date: 2026-11-20
"""

import sqlalchemy as sa

from alembic import op

revision = "20261120_0088"
down_revision = "20261120_0087"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "auth_sessions", sa.Column("reauthenticated_at", sa.DateTime(timezone=True))
    )
    op.drop_constraint("ck_email_otps_purpose", "email_otps", type_="check")
    op.create_check_constraint(
        "ck_email_otps_purpose", "email_otps", "purpose IN ('sign_in', 'reauth')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM email_otps WHERE purpose = 'reauth'")
    op.drop_constraint("ck_email_otps_purpose", "email_otps", type_="check")
    op.create_check_constraint("ck_email_otps_purpose", "email_otps", "purpose IN ('sign_in')")
    op.drop_column("auth_sessions", "reauthenticated_at")
