import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path("alembic/versions/20261026_0058_bundle_seals.py")


def _load():
    spec = importlib.util.spec_from_file_location("bundle_seals_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _insert(connection, id_, seal_id, experiment_id):
    connection.execute(
        sa.text(
            "INSERT INTO research_bundle_seals "
            "(id, seal_id, stage_run_id, experiment_id, sha256, calibration, created_at) "
            "VALUES (:id, :seal, 's1', :experiment, :sha, '{}', '2026-10-26')"
        ),
        {"id": id_, "seal": seal_id, "experiment": experiment_id, "sha": "a" * 64},
    )


def test_the_migration_adds_bundle_seals_one_per_experiment_and_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("PRAGMA foreign_keys=OFF"))
        for table in ("research_seals", "stage_runs"):
            connection.execute(sa.text(f"CREATE TABLE {table} (id CHAR(32) PRIMARY KEY)"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        assert "research_bundle_seals" in sa.inspect(connection).get_table_names()
        _insert(connection, "b1", "r1", "E1")
        _insert(connection, "b2", "r1", "E2")
        _insert(connection, "b3", "r2", "E1")
        with pytest.raises(sa.exc.IntegrityError):
            _insert(connection, "b4", "r1", "E1")  # one sealed bundle per seal and experiment
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert "research_bundle_seals" not in sa.inspect(connection).get_table_names()
    engine.dispose()
