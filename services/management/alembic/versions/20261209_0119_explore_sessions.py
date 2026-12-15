"""Project exploration sessions: the container of the loaded data and many threads.

Each existing thread is moved into a session of its own, carrying the thread's data.

Revision ID: 20261209_0119
Revises: 20261209_0118
"""

from uuid import uuid4

import sqlalchemy as sa

from alembic import op

revision = "20261209_0119"
down_revision = "20261209_0118"
branch_labels = None
depends_on = None

FK = "fk_project_explore_threads_session"


def upgrade() -> None:
    op.create_table(
        "project_explore_sessions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("dataset_version_ids", sa.JSON(), nullable=False),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_project_explore_sessions_project",
        "project_explore_sessions",
        ["project_id", "created_at"],
    )
    with op.batch_alter_table("project_explore_threads") as batch:
        batch.add_column(sa.Column("session_id", sa.Uuid(), nullable=True))
        batch.create_foreign_key(
            FK, "project_explore_sessions", ["session_id"], ["id"], ondelete="CASCADE"
        )
    connection = op.get_bind()
    sessions = sa.table(
        "project_explore_sessions",
        sa.column("id", sa.Uuid()),
        sa.column("project_id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("dataset_version_ids", sa.JSON()),
        sa.column("created_by", sa.Uuid()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    threads = sa.table(
        "project_explore_threads",
        sa.column("id", sa.Uuid()),
        sa.column("project_id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("dataset_version_ids", sa.JSON()),
        sa.column("created_by", sa.Uuid()),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("session_id", sa.Uuid()),
    )
    for row in connection.execute(sa.select(threads)).mappings().all():
        session_id = uuid4()
        connection.execute(
            sa.insert(sessions).values(
                id=session_id,
                project_id=row["project_id"],
                title=row["title"],
                dataset_version_ids=row["dataset_version_ids"],
                created_by=row["created_by"],
                created_at=row["created_at"],
            )
        )
        connection.execute(
            sa.update(threads).where(threads.c.id == row["id"]).values(session_id=session_id)
        )
    with op.batch_alter_table("project_explore_threads") as batch:
        batch.alter_column("session_id", existing_type=sa.Uuid(), nullable=False)
        batch.create_index("ix_project_explore_threads_session", ["session_id", "created_at"])


def downgrade() -> None:
    with op.batch_alter_table("project_explore_threads") as batch:
        batch.drop_index("ix_project_explore_threads_session")
        batch.drop_constraint(FK, type_="foreignkey")
        batch.drop_column("session_id")
    op.drop_index("ix_project_explore_sessions_project", table_name="project_explore_sessions")
    op.drop_table("project_explore_sessions")
