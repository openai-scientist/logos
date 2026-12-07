import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261208_0108_dataset_lifecycle.py"


def _load():
    spec = importlib.util.spec_from_file_location("dataset_lifecycle_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _columns(connection, table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(connection).get_columns(table)}


def test_every_recorded_version_becomes_a_raw_active_version_and_the_migration_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "CREATE TABLE dataset_versions (id CHAR(32) PRIMARY KEY, dataset_id CHAR(32), "
                "version_number INTEGER, storage VARCHAR(16) DEFAULT 'platform', "
                "storage_key VARCHAR(400), runner_id CHAR(32), "
                "CONSTRAINT uq_dataset_versions_number UNIQUE (dataset_id, version_number), "
                "CONSTRAINT ck_dataset_versions_location CHECK ("
                "(storage = 'platform' AND storage_key IS NOT NULL) "
                "OR (storage = 'local' AND runner_id IS NOT NULL)))"
            )
        )
        connection.execute(
            sa.text(
                "INSERT INTO dataset_versions (id, dataset_id, version_number, storage_key) "
                "VALUES ('old1', 'd', 1, 'k1'), ('old2', 'd', 2, 'k2')"
            )
        )
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        rows = connection.execute(
            sa.text(
                "SELECT id, kind, status, parent_version_id, output_sha256 FROM dataset_versions "
                "ORDER BY id"
            )
        ).all()
        assert rows == [
            ("old1", "raw", "active", None, None),
            ("old2", "raw", "active", None, None),
        ]
        # each kind is numbered on its own: an intake may share its raw file's number, and it
        # keeps no file
        connection.execute(
            sa.text(
                "INSERT INTO dataset_versions (id, dataset_id, version_number, kind, "
                "parent_version_id) VALUES ('in1', 'd', 1, 'intake', 'old1')"
            )
        )
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert "kind" not in _columns(connection, "dataset_versions")
        assert connection.execute(sa.text("SELECT id FROM dataset_versions ORDER BY id")).all() == [
            ("old1",),
            ("old2",),
        ]
    engine.dispose()
