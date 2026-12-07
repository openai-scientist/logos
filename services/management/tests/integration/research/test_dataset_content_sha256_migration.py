import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261105_0065_dataset_content_sha256.py"


def _load():
    spec = importlib.util.spec_from_file_location("dataset_content_sha256_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_the_migration_adds_a_nullable_content_hash_and_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE dataset_versions (id CHAR(32) PRIMARY KEY)"))
        connection.execute(sa.text("INSERT INTO dataset_versions (id) VALUES ('old')"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        assert "content_sha256" in {
            c["name"] for c in sa.inspect(connection).get_columns("dataset_versions")
        }
        assert (
            connection.execute(sa.text("SELECT content_sha256 FROM dataset_versions")).scalar()
            is None
        )
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert "content_sha256" not in {
            c["name"] for c in sa.inspect(connection).get_columns("dataset_versions")
        }
    engine.dispose()
