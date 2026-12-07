import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261101_0059_envelope.py"


def _load():
    spec = importlib.util.spec_from_file_location("envelope_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _entry(connection, id_, entry_id):
    connection.execute(
        sa.text(
            "INSERT INTO research_envelope_entries (id, research_run_id, lock_id, entry_id, "
            "spec_hash, kind, job_id, finished_at, result, result_sha256, received_at) "
            "VALUES (:id, 'r1', 'l1', :entry, 's', 'confirmatory', 'j', 't', '{}', 'x', "
            "'2026-11-01')"
        ),
        {"id": id_, "entry": entry_id},
    )


def test_the_migration_adds_the_envelope_tables_one_entry_per_lock_and_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("PRAGMA foreign_keys=OFF"))
        connection.execute(sa.text("CREATE TABLE research_runs (id CHAR(32) PRIMARY KEY)"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        tables = sa.inspect(connection).get_table_names()
        assert {"research_envelope_entries", "research_envelope_unseals"} <= set(tables)
        _entry(connection, "e1", "H1")
        _entry(connection, "e2", "H2")
        with pytest.raises(sa.exc.IntegrityError):
            _entry(connection, "e3", "H1")  # one entry per run, lock and entry id
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        tables = sa.inspect(connection).get_table_names()
        assert not {"research_envelope_entries", "research_envelope_unseals"} & set(tables)
    engine.dispose()
