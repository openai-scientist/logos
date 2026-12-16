"""Project exploration without threads: a session holds its steps directly.

Each step takes the session of its thread; then the thread column and the threads table go.
The downgrade makes one thread per session that has steps.

Revision ID: 20261209_0120
Revises: 20261209_0119
"""

from uuid import uuid4

import sqlalchemy as sa

from alembic import op

revision = "20261209_0120"
down_revision = "20261209_0119"
branch_labels = None
depends_on = None

STEPS = "project_explore_steps"
THREADS = "project_explore_threads"
FK_SESSION = "fk_project_explore_steps_session"
FK_THREAD = "fk_project_explore_steps_thread"


def _steps() -> sa.TableClause:
    return sa.table(
        STEPS,
        sa.column("id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("session_id", sa.Uuid()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )


def _threads() -> sa.TableClause:
    return sa.table(
        THREADS,
        sa.column("id", sa.Uuid()),
        sa.column("project_id", sa.Uuid()),
        sa.column("session_id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("dataset_version_ids", sa.JSON()),
        sa.column("created_by", sa.Uuid()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )


def upgrade() -> None:
    with op.batch_alter_table(STEPS) as batch:
        batch.add_column(sa.Column("session_id", sa.Uuid(), nullable=True))
        batch.create_foreign_key(
            FK_SESSION, "project_explore_sessions", ["session_id"], ["id"], ondelete="CASCADE"
        )
    steps, threads = _steps(), _threads()
    op.get_bind().execute(
        sa.update(steps).values(
            session_id=sa.select(threads.c.session_id)
            .where(threads.c.id == steps.c.thread_id)
            .scalar_subquery()
        )
    )
    with op.batch_alter_table(STEPS) as batch:
        batch.drop_index("ix_project_explore_steps_thread")
        batch.drop_column("thread_id")
        batch.alter_column("session_id", existing_type=sa.Uuid(), nullable=False)
        batch.create_index("ix_project_explore_steps_session", ["session_id", "created_at"])
    op.drop_index("ix_project_explore_threads_session", table_name=THREADS)
    op.drop_index("ix_project_explore_threads_project", table_name=THREADS)
    op.drop_table(THREADS)


def downgrade() -> None:
    op.create_table(
        THREADS,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("dataset_version_ids", sa.JSON(), nullable=False),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        # named, as 0117 made it, so that 0117's downgrade can drop it
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["project_explore_sessions.id"],
            name="fk_project_explore_threads_session",
            ondelete="CASCADE",
        ),
    )
    op.create_index("ix_project_explore_threads_project", THREADS, ["project_id", "created_at"])
    op.create_index("ix_project_explore_threads_session", THREADS, ["session_id", "created_at"])
    with op.batch_alter_table(STEPS) as batch:
        batch.add_column(sa.Column("thread_id", sa.Uuid(), nullable=True))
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
    steps, threads = _steps(), _threads()
    used = sa.select(steps.c.session_id).distinct()
    for row in connection.execute(sa.select(sessions).where(sessions.c.id.in_(used))).mappings():
        thread_id = uuid4()
        connection.execute(
            sa.insert(threads).values(
                id=thread_id,
                project_id=row["project_id"],
                session_id=row["id"],
                title=row["title"],
                dataset_version_ids=row["dataset_version_ids"],
                created_by=row["created_by"],
                created_at=row["created_at"],
            )
        )
        connection.execute(
            sa.update(steps).where(steps.c.session_id == row["id"]).values(thread_id=thread_id)
        )
    with op.batch_alter_table(STEPS) as batch:
        batch.drop_index("ix_project_explore_steps_session")
        batch.drop_constraint(FK_SESSION, type_="foreignkey")
        batch.drop_column("session_id")
        batch.alter_column("thread_id", existing_type=sa.Uuid(), nullable=False)
        batch.create_foreign_key(FK_THREAD, THREADS, ["thread_id"], ["id"], ondelete="CASCADE")
        batch.create_index("ix_project_explore_steps_thread", ["thread_id", "created_at"])
