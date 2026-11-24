"""Release manifests bound to a package hash, and share grants out of them.

Revision ID: 20261119_0075
Revises: 20261119_0074
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0075"
down_revision = "20261119_0074"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "release_manifests",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("package_hash", sa.String(64), nullable=False),
        sa.Column("assets", sa.JSON(), nullable=False),
        sa.Column("excluded", sa.JSON(), nullable=False),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("digest", sa.String(64), nullable=False),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("approval_request_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "share_grants",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "manifest_id",
            sa.Uuid(),
            sa.ForeignKey("release_manifests.id", ondelete="RESTRICT"),
            nullable=False,
            index=True,
        ),
        sa.Column("project_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("recipient_user_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_by_user_id", sa.Uuid()),
        sa.Column("downloads", sa.Integer(), nullable=False),
        sa.Column("last_download_at", sa.DateTime(timezone=True)),
    )
    if op.get_bind().dialect.name == "postgresql":
        # audit_refuse_change() comes from the audit chain migration.
        op.execute(
            "CREATE TRIGGER release_manifests_frozen BEFORE UPDATE ON release_manifests "
            "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()"
        )


def downgrade() -> None:
    op.drop_table("share_grants")
    op.drop_table("release_manifests")
