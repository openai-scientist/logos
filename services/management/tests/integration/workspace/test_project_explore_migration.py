"""The project exploration migration matches its models and is reversible."""

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from management.explore.models import ProjectExploreStep, ProjectExploreThread


def test_project_explore_migration():
    path = Path(__file__).parents[3] / "alembic/versions/20261209_0116_project_explore.py"
    spec = importlib.util.spec_from_file_location("project_explore_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    assert migration.down_revision == "20261209_0115"
    tables = (ProjectExploreThread.__table__, ProjectExploreStep.__table__)
    engine = sa.create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE projects (id CHAR(32) PRIMARY KEY)"))
        with Operations.context(MigrationContext.configure(conn)):
            migration.upgrade()
        inspected = sa.inspect(conn)
        for table in tables:
            columns = {column["name"]: column for column in inspected.get_columns(table.name)}
            assert set(columns) == {column.name for column in table.columns}
            for column in table.columns:
                assert columns[column.name]["nullable"] == column.nullable
            assert {index["name"] for index in inspected.get_indexes(table.name)} == {
                index.name for index in table.indexes
            }
        with Operations.context(MigrationContext.configure(conn)):
            migration.downgrade()
        assert not {table.name for table in tables} & set(sa.inspect(conn).get_table_names())
