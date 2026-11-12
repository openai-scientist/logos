"""PostgreSQL and MySQL connections become one kind, which names its engine in its config.

The two were reached the same way and differed only in the driver, so the researcher was asked to
pick a kind before being asked anything that depends on the choice. They become the kind
'database', and the engine that was the kind moves into the config, where the rest of the server's
settings already live. Every such row already carries a port, so no row is left without one.

Revision ID: 20261111_0069
Revises: 20261111_0068
Create Date: 2026-11-11
"""

from alembic import op

revision = "20261111_0069"
down_revision = "20261111_0068"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_data_connections_kind"
BEFORE = (
    "kind IN ('postgres', 'mysql', 'bigquery', 'google', 'google_sheets', "
    "'google_drive', 'prometheus', 'influxdb')"
)
AFTER = (
    "kind IN ('database', 'bigquery', 'google', 'google_sheets', "
    "'google_drive', 'prometheus', 'influxdb')"
)


def upgrade() -> None:
    op.drop_constraint(CONSTRAINT, "data_connections", type_="check")
    op.execute(
        "UPDATE data_connections "
        "SET config = jsonb_set(config::jsonb, '{engine}', to_jsonb(kind))::json, "
        "kind = 'database' "
        "WHERE kind IN ('postgres', 'mysql')"
    )
    op.create_check_constraint(CONSTRAINT, "data_connections", AFTER)


def downgrade() -> None:
    op.drop_constraint(CONSTRAINT, "data_connections", type_="check")
    op.execute(
        "UPDATE data_connections "
        "SET kind = config->>'engine', config = (config::jsonb - 'engine')::json "
        "WHERE kind = 'database'"
    )
    op.create_check_constraint(CONSTRAINT, "data_connections", BEFORE)
