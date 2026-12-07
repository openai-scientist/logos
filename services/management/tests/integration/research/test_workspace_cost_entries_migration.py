import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261208_0109_workspace_cost_entries.py"
INSERT = (
    "INSERT INTO cost_entries (id, project_id, run_id, source, source_id, source_key) "
    "VALUES (:id, 'p', :run, :source, 's', :id)"
)


def _load():
    spec = importlib.util.spec_from_file_location("workspace_cost_entries_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_a_workspace_turn_row_has_no_run_and_the_migration_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "CREATE TABLE cost_entries (id VARCHAR(32) PRIMARY KEY, project_id CHAR(32) "
                "NOT NULL, run_id CHAR(32) NOT NULL, source VARCHAR(16) NOT NULL, "
                "source_id CHAR(32) NOT NULL, source_key VARCHAR(200) NOT NULL, "
                "CONSTRAINT ck_cost_entries_source CHECK "
                "(source IN ('stage','consultation','translation')))"
            )
        )
        connection.execute(sa.text(INSERT), {"id": "old", "run": "r", "source": "stage"})
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        connection.execute(sa.text(INSERT), {"id": "turn", "run": None, "source": "workspace"})
        with pytest.raises(sa.exc.IntegrityError):
            with connection.begin_nested():
                connection.execute(sa.text(INSERT), {"id": "x", "run": None, "source": "other"})

        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        rows = connection.execute(sa.text("SELECT id, source FROM cost_entries")).all()
        assert rows == [("old", "stage")]
        with pytest.raises(sa.exc.IntegrityError):
            with connection.begin_nested():
                connection.execute(sa.text(INSERT), {"id": "y", "run": None, "source": "stage"})
