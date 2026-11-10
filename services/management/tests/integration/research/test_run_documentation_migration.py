import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261109_0067_run_documentation_files.py"
COLUMN = "documentation_file_ids"


def _load():
    spec = importlib.util.spec_from_file_location("run_documentation_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _columns(connection):
    return {c["name"] for c in sa.inspect(connection).get_columns("research_runs")}


def test_the_migration_adds_the_documentation_files_and_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE research_runs (id CHAR(32) PRIMARY KEY)"))
        connection.execute(sa.text("INSERT INTO research_runs (id) VALUES ('old')"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        assert COLUMN in _columns(connection)
        # A run made before the column names no documentation.
        assert connection.execute(sa.text(f"SELECT {COLUMN} FROM research_runs")).scalar() == "[]"
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert COLUMN not in _columns(connection)
    engine.dispose()
