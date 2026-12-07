import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261104_0063_pending_purges.py"


def _load():
    spec = importlib.util.spec_from_file_location("pending_purges_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_the_migration_adds_the_purge_table_and_the_purged_mark_and_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE stage_runs (id CHAR(32) PRIMARY KEY)"))
        connection.execute(sa.text("INSERT INTO stage_runs (id) VALUES ('old')"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        inspector = sa.inspect(connection)
        assert {"engine_key", "engine_run_id"} <= {
            c["name"] for c in inspector.get_columns("pending_purges")
        }
        assert "engine_purged_at" in {c["name"] for c in inspector.get_columns("stage_runs")}
        # A stage run made before the column was never purged.
        mark = connection.execute(sa.text("SELECT engine_purged_at FROM stage_runs")).scalar()
        assert mark is None
        insert = sa.text(
            "INSERT INTO pending_purges (id, engine_key, engine_run_id, created_at) "
            "VALUES (:id, 'hypothesis', 'run-1', '2026-11-04')"
        )
        connection.execute(insert, {"id": "a"})
        try:
            connection.execute(insert, {"id": "b"})
        except sa.exc.IntegrityError:
            pass
        else:
            raise AssertionError("the same engine run was queued twice")
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        inspector = sa.inspect(connection)
        assert "pending_purges" not in inspector.get_table_names()
        assert "engine_purged_at" not in {c["name"] for c in inspector.get_columns("stage_runs")}
    engine.dispose()
