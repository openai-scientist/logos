import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261026_0057_local_runners.py"


def _load():
    spec = importlib.util.spec_from_file_location("local_runners_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _old_schema(connection):
    for table in ("projects", "users"):
        connection.execute(sa.text(f"CREATE TABLE {table} (id CHAR(32) PRIMARY KEY)"))
    connection.execute(
        sa.text(
            "CREATE TABLE dataset_versions (id CHAR(32) PRIMARY KEY, "
            "storage_key VARCHAR(400) NOT NULL UNIQUE)"
        )
    )
    connection.execute(sa.text("INSERT INTO dataset_versions VALUES ('v1', 'a/original.csv')"))


def _insert(connection, id_, **more):
    values = {"id": id_, "storage_key": None} | more
    connection.execute(
        sa.text(
            "INSERT INTO dataset_versions (id, storage_key"
            + "".join(f", {key}" for key in more)
            + ") VALUES (:id, :storage_key"
            + "".join(f", :{key}" for key in more)
            + ")"
        ),
        values,
    )


def test_the_migration_adds_runners_and_the_storage_rules_and_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("PRAGMA foreign_keys=OFF"))
        _old_schema(connection)
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        row = connection.execute(sa.text("SELECT storage, disclosure FROM dataset_versions")).one()
        assert tuple(row) == ("platform", "standard")
        assert "runners" in sa.inspect(connection).get_table_names()
        _insert(connection, "v2", storage="local", runner_id="r1")
        with pytest.raises(sa.exc.IntegrityError):
            _insert(connection, "v3", storage="local")  # a local version names its runner
        with pytest.raises(sa.exc.IntegrityError):
            _insert(connection, "v4", storage="platform")  # a stored version has its file
        with pytest.raises(sa.exc.IntegrityError):
            _insert(connection, "v5", storage="cloud", runner_id="r1")
        with pytest.raises(sa.exc.IntegrityError):
            _insert(connection, "v6", storage="local", runner_id="r1", disclosure="loose")
    with engine.begin() as connection:
        connection.execute(sa.text("DELETE FROM dataset_versions WHERE id = 'v2'"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert "runners" not in sa.inspect(connection).get_table_names()
        columns = {
            column["name"] for column in sa.inspect(connection).get_columns("dataset_versions")
        }
        assert columns == {"id", "storage_key"}
    engine.dispose()
