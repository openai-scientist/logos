"""Local Node sign-in: devices, PKCE codes, rotating tokens, project approval, chain gaps.

Revision ID: 20261117_0071
Revises: 20261117_0070
Create Date: 2026-11-11
"""

import sqlalchemy as sa

from alembic import op

revision = "20261117_0071"
down_revision = "20261117_0070"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "node_devices",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("node_id", sa.String(length=64), nullable=False),
        sa.Column("public_key", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("node_version", sa.String(length=64), nullable=False),
        sa.Column("ledger_base_hash", sa.String(length=64), nullable=False),
        sa.Column("ledger_base_sequence", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "uq_node_devices_user_node", "node_devices", ["user_id", "node_id"], unique=True
    )
    op.create_table(
        "node_auth_codes",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("code_digest", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("code_challenge", sa.String(length=64), nullable=False),
        sa.Column("redirect_uri", sa.String(length=64), nullable=False),
        sa.Column("device_name", sa.String(length=160), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("code_digest"),
    )
    op.create_table(
        "node_tokens",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("device_id", sa.Uuid(), nullable=False),
        sa.Column("family_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("token_digest", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["device_id"], ["node_devices.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("token_digest"),
    )
    op.create_index("ix_node_tokens_device", "node_tokens", ["device_id"])
    with op.batch_alter_table("runners") as batch:
        batch.add_column(sa.Column("device_id", sa.Uuid(), nullable=True))
        batch.add_column(
            sa.Column("approval", sa.String(length=16), nullable=False, server_default="approved")
        )
        batch.create_foreign_key(
            "fk_runners_device", "node_devices", ["device_id"], ["id"], ondelete="RESTRICT"
        )
        batch.create_check_constraint("ck_runners_approval", "approval IN ('approved', 'pending')")
    with op.batch_alter_table("runner_releases") as batch:
        batch.add_column(
            sa.Column("chain_gap", sa.Boolean(), nullable=False, server_default=sa.false())
        )


def downgrade() -> None:
    with op.batch_alter_table("runner_releases") as batch:
        batch.drop_column("chain_gap")
    with op.batch_alter_table("runners") as batch:
        batch.drop_constraint("ck_runners_approval", type_="check")
        batch.drop_constraint("fk_runners_device", type_="foreignkey")
        batch.drop_column("approval")
        batch.drop_column("device_id")
    op.drop_index("ix_node_tokens_device", table_name="node_tokens")
    op.drop_table("node_tokens")
    op.drop_table("node_auth_codes")
    op.drop_index("uq_node_devices_user_node", table_name="node_devices")
    op.drop_table("node_devices")
