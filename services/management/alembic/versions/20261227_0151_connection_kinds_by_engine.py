"""Saved database connections named by their engine, as the application writes them.

A database that once ran the unmerged connector branch only accepts the kind `database`, with the
engine inside the config, so saving a PostgreSQL or MySQL connection failed there. Everywhere else
this changes nothing.

Revision ID: 20261227_0151
Revises: 20261225_0150
Create Date: 2026-12-27
"""

import sqlalchemy as sa

from alembic import op

revision = "20261227_0151"
down_revision = "20261225_0150"
branch_labels = None
depends_on = None

KIND_CHECK = "ck_data_connections_kind"
KINDS = (
    "'postgres', 'mysql', 'bigquery', 'google', 'google_sheets', "
    "'google_drive', 'prometheus', 'influxdb'"
)
CONNECTIONS = sa.table(
    "data_connections",
    sa.column("id", sa.Uuid),
    sa.column("kind", sa.String),
    sa.column("config", sa.JSON),
)


def upgrade() -> None:
    with op.batch_alter_table("data_connections") as batch:
        batch.drop_constraint(KIND_CHECK, type_="check")
    bind = op.get_bind()
    merged = sa.select(CONNECTIONS.c.id, CONNECTIONS.c.config).where(
        CONNECTIONS.c.kind == "database"
    )
    for row in bind.execute(merged).all():
        config = dict(row.config or {})
        engine = config.pop("engine", "postgres")
        bind.execute(
            sa.update(CONNECTIONS)
            .where(CONNECTIONS.c.id == row.id)
            .values(kind="mysql" if engine == "mysql" else "postgres", config=config)
        )
    with op.batch_alter_table("data_connections") as batch:
        batch.create_check_constraint(KIND_CHECK, f"kind IN ({KINDS})")


def downgrade() -> None:
    """Nothing to undo: the check is the one the earlier revisions already describe."""
