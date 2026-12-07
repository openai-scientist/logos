import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261102_0060_project_records.py"


def _load():
    spec = importlib.util.spec_from_file_location("project_records_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _insert(connection, id_, kind="test", dedupe=None):
    connection.execute(
        sa.text(
            "INSERT INTO project_records (id, project_id, run_id, kind, observed_at, recorded_at, "
            "source, payload, dedupe_key) VALUES (:id, 'p', 'r', :kind, '2026-11-02', "
            "'2026-11-02', 'code', '{}', :dedupe)"
        ),
        {"id": id_, "kind": kind, "dedupe": dedupe},
    )


def test_the_migration_adds_the_project_record_one_fact_once_and_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("PRAGMA foreign_keys=OFF"))
        for parent in ("projects", "research_runs", "stage_runs"):
            connection.execute(sa.text(f"CREATE TABLE {parent} (id CHAR(32) PRIMARY KEY)"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        inspector = sa.inspect(connection)
        assert "project_records" in inspector.get_table_names()
        assert {"ix_project_records_project_recorded", "ix_project_records_claim"} <= {
            i["name"] for i in inspector.get_indexes("project_records")
        }
        _insert(connection, "a", dedupe="stage:1:FAILED")
        _insert(connection, "b")
        _insert(connection, "c")  # a record with no dedupe key is never a duplicate
        with pytest.raises(sa.exc.IntegrityError):
            _insert(connection, "d", dedupe="stage:1:FAILED")  # the same fact twice
    with engine.begin() as connection:
        with pytest.raises(sa.exc.IntegrityError):
            _insert(connection, "e", kind="opinion")  # a kind outside the list
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert "project_records" not in sa.inspect(connection).get_table_names()
    engine.dispose()
