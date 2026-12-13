import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = (
    Path(__file__).parents[3] / "alembic/versions/20261213_0135_retire_pipeline_after_hypothesis.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("retire_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_runs_left_at_a_retired_stage_stop_and_the_rest_stay():
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        for statement in (
            "CREATE TABLE research_runs (id TEXT PRIMARY KEY, status TEXT, "
            "current_stage_key TEXT, finished_at TIMESTAMP)",
            "CREATE TABLE stage_runs (id TEXT PRIMARY KEY, status TEXT, stage_key TEXT, "
            "finished_at TIMESTAMP)",
            "CREATE TABLE engine_commands (id TEXT PRIMARY KEY, engine_key TEXT)",
            "CREATE TABLE pending_purges (id TEXT PRIMARY KEY, engine_key TEXT)",
            "INSERT INTO research_runs VALUES ('at-design', 'awaiting_review', "
            "'experiment_design', NULL), ('at-execution', 'running', 'execution', NULL), "
            "('at-hypothesis', 'running', 'hypothesis', NULL), "
            "('done', 'completed', 'experiment_design', NULL)",
            "INSERT INTO stage_runs VALUES ('s1', 'RUNNING', 'experiment_design', NULL), "
            "('s2', 'ACCEPTED', 'experiment_design', NULL), ('s3', 'RUNNING', 'hypothesis', NULL)",
            "INSERT INTO engine_commands VALUES ('c1', 'experiment_design'), ('c2', 'writing')",
            "INSERT INTO pending_purges VALUES ('p1', 'experiment_design'), ('p2', 'hypothesis')",
        ):
            connection.execute(sa.text(statement))
        with Operations.context(MigrationContext.configure(connection)):
            _load().upgrade()

        def rows(sql):
            return connection.execute(sa.text(sql)).all()

        assert rows("SELECT id, status FROM research_runs ORDER BY id") == [
            ("at-design", "stopped"),
            ("at-execution", "stopped"),
            ("at-hypothesis", "running"),
            ("done", "completed"),
        ]
        assert rows("SELECT id, status FROM stage_runs ORDER BY id") == [
            ("s1", "STOPPED"),
            ("s2", "ACCEPTED"),
            ("s3", "RUNNING"),
        ]
        assert rows("SELECT id FROM engine_commands") == [("c2",)]
        assert rows("SELECT id FROM pending_purges") == [("p2",)]
