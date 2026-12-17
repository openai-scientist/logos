"""Record the owner of legacy run work without changing audit content.

Revision ID: 20261217_0143
Revises: 20261217_0142
"""

import sqlalchemy as sa

from alembic import op

revision = "20261217_0143"
down_revision = "20261217_0142"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for table, index in (
        ("study_records", "ix_study_records_workspace_run"),
        ("agent_sessions", "ix_agent_sessions_workspace_run"),
        ("workspace_exploration_threads", "ix_exploration_threads_workspace_run"),
    ):
        op.add_column(table, sa.Column("run_id", sa.String(64), nullable=True))
        op.create_index(index, table, ["workspace_id", "run_id"])

    connection = op.get_bind()
    metadata = sa.MetaData()
    records = sa.Table("study_records", metadata, autoload_with=connection)
    sessions = sa.Table("agent_sessions", metadata, autoload_with=connection)
    threads = sa.Table("workspace_exploration_threads", metadata, autoload_with=connection)
    if connection.dialect.name == "postgresql":
        connection.execute(
            sa.text("ALTER TABLE study_records DISABLE TRIGGER study_records_append_only")
        )
    rows = connection.execute(
        sa.select(
            records.c.id,
            records.c.workspace_id,
            records.c.seq,
            records.c.kind,
            records.c.object_kind,
            records.c.object_id,
            records.c.created_at,
        ).order_by(records.c.workspace_id, records.c.seq)
    ).all()
    active = {}
    intervals = {}
    for row in rows:
        workspace = row.workspace_id
        open_runs = active.setdefault(workspace, {})
        lifecycle = row.object_kind == "workspace.run"
        if lifecycle and row.kind == "run.started":
            open_runs[row.object_id] = row.created_at
        owner = (
            row.object_id
            if lifecycle and row.kind in ("run.started", "run.finished")
            else (next(iter(open_runs)) if len(open_runs) == 1 else None)
        )
        if owner:
            connection.execute(records.update().where(records.c.id == row.id).values(run_id=owner))
        if lifecycle and row.kind == "run.finished" and row.object_id in open_runs:
            started = open_runs.pop(row.object_id)
            intervals.setdefault(workspace, []).append((row.object_id, started, row.created_at))
    for workspace, open_runs in active.items():
        for run_id, started in open_runs.items():
            intervals.setdefault(workspace, []).append((run_id, started, None))
    for table in (sessions, threads):
        for row in connection.execute(
            sa.select(table.c.id, table.c.workspace_id, table.c.created_at)
        ):
            matches = [
                run_id
                for run_id, start, end in intervals.get(row.workspace_id, [])
                if row.created_at >= start and (end is None or row.created_at <= end)
            ]
            if len(matches) == 1:
                connection.execute(
                    table.update().where(table.c.id == row.id).values(run_id=matches[0])
                )
    if connection.dialect.name == "postgresql":
        connection.execute(
            sa.text("ALTER TABLE study_records ENABLE TRIGGER study_records_append_only")
        )


def downgrade() -> None:
    for table, index in (
        ("workspace_exploration_threads", "ix_exploration_threads_workspace_run"),
        ("agent_sessions", "ix_agent_sessions_workspace_run"),
        ("study_records", "ix_study_records_workspace_run"),
    ):
        op.drop_index(index, table_name=table)
        op.drop_column(table, "run_id")
