"""A model role's API key becomes versions: rotate supersedes, revoke wipes the sealed value.

Each saved key moves from `model_profiles.api_key_encrypted` into `credential_versions` as
version 1, active; the column is dropped.

Revision ID: 20261119_0076
Revises: 20261119_0075
Create Date: 2026-11-19
"""

from datetime import UTC, datetime
from uuid import uuid4

import sqlalchemy as sa

from alembic import op

revision = "20261119_0076"
down_revision = "20261119_0075"
branch_labels = None
depends_on = None


def upgrade() -> None:
    versions = op.create_table(
        "credential_versions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("ciphertext", sa.Text()),
        sa.Column("state", sa.String(20), nullable=False),
        sa.Column("created_by_user_id", sa.Uuid()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("superseded_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_by_user_id", sa.Uuid()),
        sa.CheckConstraint(
            "state IN ('active', 'superseded', 'revoked')", name="ck_credential_versions_state"
        ),
        sa.UniqueConstraint("role", "version", name="uq_credential_versions_version"),
    )
    rows = op.get_bind().execute(
        sa.text(
            "SELECT role, api_key_encrypted FROM model_profiles WHERE api_key_encrypted IS NOT NULL"
        )
    )
    moved = [
        {
            "id": uuid4(),
            "role": role,
            "version": 1,
            "ciphertext": sealed,
            "state": "active",
            "created_at": datetime.now(UTC),
        }
        for role, sealed in rows
    ]
    if moved:
        op.bulk_insert(versions, moved)
    with op.batch_alter_table("model_profiles") as batch:
        batch.drop_column("api_key_encrypted")


def downgrade() -> None:
    with op.batch_alter_table("model_profiles") as batch:
        batch.add_column(sa.Column("api_key_encrypted", sa.Text()))
    bind = op.get_bind()
    # The active version of each role goes back on its profile; history is dropped.
    for role, sealed in bind.execute(
        sa.text("SELECT role, ciphertext FROM credential_versions WHERE state = 'active'")
    ):
        bind.execute(
            sa.text("UPDATE model_profiles SET api_key_encrypted = :k WHERE role = :r"),
            {"k": sealed, "r": role},
        )
    op.drop_table("credential_versions")
