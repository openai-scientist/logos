"""Keep content name suggestions separate from source identities and human labels."""

import json
from uuid import UUID

import sqlalchemy as sa

from alembic import op

revision = "20261212_0138"
down_revision = "20261212_0137"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "datasets",
        sa.Column("name_edited", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column("dataset_versions", sa.Column("name_suggestion", sa.JSON(), nullable=True))
    op.add_column("paper_index", sa.Column("name_suggestion", sa.JSON(), nullable=True))
    # Preserve labels people already changed, including edits before this feature existed.
    bind = op.get_bind()
    datasets = sa.table(
        "datasets", sa.column("id", sa.Uuid()), sa.column("name_edited", sa.Boolean())
    )
    rows = bind.execute(
        sa.text(
            "SELECT resource_id, details FROM audit_events "
            "WHERE action='dataset.updated' AND resource_type='dataset'"
        )
    )
    for ident, details in rows:
        details = json.loads(details) if isinstance(details, str) else details
        if "name" in (details or {}).get("fields", []):
            bind.execute(
                datasets.update().where(datasets.c.id == UUID(ident)).values(name_edited=True)
            )


def downgrade() -> None:
    op.drop_column("paper_index", "name_suggestion")
    op.drop_column("dataset_versions", "name_suggestion")
    op.drop_column("datasets", "name_edited")
