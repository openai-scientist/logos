import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261102_0061_validation_dataset.py"
COLUMN = "validation_dataset_version_id"


def _load():
    spec = importlib.util.spec_from_file_location("validation_dataset_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _columns(connection):
    return {c["name"] for c in sa.inspect(connection).get_columns("research_runs")}


def test_the_migration_adds_the_validation_version_and_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE dataset_versions (id CHAR(32) PRIMARY KEY)"))
        connection.execute(sa.text("CREATE TABLE research_runs (id CHAR(32) PRIMARY KEY)"))
        connection.execute(sa.text("INSERT INTO research_runs (id) VALUES ('old')"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        assert COLUMN in _columns(connection)
        # A run made before the column has no validation version.
        assert connection.execute(sa.text(f"SELECT {COLUMN} FROM research_runs")).scalar() is None
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert COLUMN not in _columns(connection)
    engine.dispose()
