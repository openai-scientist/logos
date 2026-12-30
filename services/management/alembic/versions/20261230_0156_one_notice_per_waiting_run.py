"""One notice per Run that waits: the older ones of the same Run go.

They were kept beside the newer one once read, so one Run filled the list of its starter.

Revision ID: 20261230_0156
Revises: 20261230_0155
Create Date: 2026-12-30
"""

from alembic import op

revision = "20261230_0156"
down_revision = "20261230_0155"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "DELETE FROM notifications WHERE kind = 'run_awaiting_review' AND EXISTS ("
        "SELECT 1 FROM notifications AS later WHERE later.kind = 'run_awaiting_review' "
        "AND later.recipient_user_id = notifications.recipient_user_id "
        "AND later.subject_id = notifications.subject_id "
        "AND later.created_at > notifications.created_at)"
    )


def downgrade() -> None:
    """The notices are gone; the rest of the table is as it was."""
