"""Provision missing project stages without changing existing workspaces.

Revision ID: 20261217_0142
Revises: 20261215_0141
"""

from datetime import UTC, datetime
from uuid import uuid4

import sqlalchemy as sa

from alembic import op

revision = "20261217_0142"
down_revision = "20261215_0141"
branch_labels = None
depends_on = None


def upgrade() -> None:
    connection = op.get_bind()
    metadata = sa.MetaData()
    projects = sa.Table("projects", metadata, autoload_with=connection)
    workspaces = sa.Table("workspaces", metadata, autoload_with=connection)
    for project in connection.execute(sa.select(projects.c.id, projects.c.owner_user_id)):
        existing = set(
            connection.execute(
                sa.select(workspaces.c.kind).where(workspaces.c.project_id == project.id)
            ).scalars()
        )
        for kind, name in (
            ("data", "Dataset"),
            ("question", "Hypothesis"),
            ("design", "Experimental Design"),
            ("execution", "Execution"),
        ):
            if kind not in existing:
                connection.execute(
                    workspaces.insert().values(
                        id=uuid4(),
                        project_id=project.id,
                        kind=kind,
                        name=name,
                        last_seq=0,
                        created_by=project.owner_user_id,
                        created_at=datetime.now(UTC),
                    )
                )


def downgrade() -> None:
    # Provisioned workspaces may already contain research; never delete them on downgrade.
    pass
