"""The project exploration migrations match their models, are reversible, and move each existing
thread into a session of its own."""

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from management.explore.models import (
    ProjectExploreSession,
    ProjectExploreStep,
    ProjectExploreThread,
)

VERSIONS = Path(__file__).parents[3] / "alembic/versions"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, VERSIONS / f"{name}.py")
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _compare(conn, tables):
    inspected = sa.inspect(conn)
    for table in tables:
        columns = {column["name"]: column for column in inspected.get_columns(table.name)}
        assert set(columns) == {column.name for column in table.columns}, table.name
        for column in table.columns:
            assert columns[column.name]["nullable"] == column.nullable, (table.name, column.name)
        assert {index["name"] for index in inspected.get_indexes(table.name)} == {
            index.name for index in table.indexes
        }, table.name


def test_project_explore_migrations_match_the_models_and_backfill():
    first = _load("20261209_0116_project_explore")
    second = _load("20261209_0117_explore_sessions")
    assert first.down_revision == "20261209_0115" and second.down_revision == first.revision
    tables = (
        ProjectExploreSession.__table__,
        ProjectExploreThread.__table__,
        ProjectExploreStep.__table__,
    )
    engine = sa.create_engine("sqlite://")
    project, user = uuid4(), uuid4()
    versions = [str(uuid4()), str(uuid4())]
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE projects (id CHAR(32) PRIMARY KEY)"))
        with Operations.context(MigrationContext.configure(conn)):
            first.upgrade()
        old = sa.table(
            "project_explore_threads",
            sa.column("id", sa.Uuid()),
            sa.column("project_id", sa.Uuid()),
            sa.column("title", sa.String()),
            sa.column("dataset_version_ids", sa.JSON()),
            sa.column("created_by", sa.Uuid()),
            sa.column("created_at", sa.DateTime(timezone=True)),
        )
        ids = [uuid4(), uuid4()]
        for thread_id, title, held in zip(
            ids, ("One", "Two"), (versions, versions[:1]), strict=True
        ):
            conn.execute(
                sa.insert(old).values(
                    id=thread_id,
                    project_id=project,
                    title=title,
                    dataset_version_ids=held,
                    created_by=user,
                    created_at=datetime.now(UTC),
                )
            )
        with Operations.context(MigrationContext.configure(conn)):
            second.upgrade()
        _compare(conn, tables)
        rows = conn.execute(
            sa.text(
                "SELECT t.title, s.title, s.dataset_version_ids, t.session_id, s.id "
                "FROM project_explore_threads t JOIN project_explore_sessions s "
                "ON s.id = t.session_id ORDER BY t.title"
            )
        ).all()
        assert [(r[0], r[1]) for r in rows] == [("One", "One"), ("Two", "Two")]
        assert [json.loads(r[2]) for r in rows] == [versions, versions[:1]]
        assert len({r[3] for r in rows}) == 2
        with Operations.context(MigrationContext.configure(conn)):
            second.downgrade()
        names = set(sa.inspect(conn).get_table_names())
        assert "project_explore_sessions" not in names
        assert "session_id" not in {c["name"] for c in sa.inspect(conn).get_columns(old.name)}
        with Operations.context(MigrationContext.configure(conn)):
            first.downgrade()
        assert not {t.name for t in tables} & set(sa.inspect(conn).get_table_names())
