"""The migration of the exploration threads makes the tables the models declare, and drops them."""

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from management.workspace.models import (
    WorkspaceExplorationStep,
    WorkspaceExplorationThread,
)

PATH = Path(__file__).parents[3] / "alembic/versions/20261209_0114_workspace_exploration_threads.py"
TABLES = (WorkspaceExplorationThread.__table__, WorkspaceExplorationStep.__table__)


def _load():
    spec = importlib.util.spec_from_file_location("threads_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_upgrade_matches_the_models_and_downgrade_drops_them():
    migration = _load()
    assert migration.down_revision == "20261208_0113"
    engine = sa.create_engine("sqlite://")
    with engine.begin() as c:
        c.execute(sa.text("CREATE TABLE workspaces (id CHAR(32) PRIMARY KEY)"))
        with Operations.context(MigrationContext.configure(c)):
            migration.upgrade()
        inspected = sa.inspect(c)
        for table in TABLES:
            made = {col["name"]: col for col in inspected.get_columns(table.name)}
            assert set(made) == {col.name for col in table.columns}, table.name
            for col in table.columns:
                assert made[col.name]["nullable"] == col.nullable, (table.name, col.name)
            assert {i["name"] for i in inspected.get_indexes(table.name)} == {
                i.name for i in table.indexes
            }
        with Operations.context(MigrationContext.configure(c)):
            migration.downgrade()
        assert not set(t.name for t in TABLES) & set(sa.inspect(c).get_table_names())
