import importlib.util
import json
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261022_0040_one_name_per_engine.py"


def _load():
    spec = importlib.util.spec_from_file_location("rename_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _create(connection):
    for statement in (
        "CREATE TABLE stage_runs (id TEXT PRIMARY KEY, engine_key TEXT, stage_key TEXT, "
        "input_refs JSON, config_snapshot JSON)",
        "CREATE TABLE research_runs (id TEXT PRIMARY KEY, current_stage_key TEXT, "
        "obligations JSON, popper_run_id TEXT)",
        "CREATE TABLE run_events (seq INTEGER PRIMARY KEY, stage_key TEXT, type TEXT)",
        "CREATE TABLE pi_notes (id TEXT PRIMARY KEY, stage_key TEXT)",
        'CREATE TABLE run_artifacts (id TEXT PRIMARY KEY, "schema" TEXT)',
        "CREATE TABLE pi_consultations (id TEXT PRIMARY KEY, request JSON, result JSON)",
        "CREATE TABLE model_profiles (id TEXT PRIMARY KEY, role TEXT, CONSTRAINT "
        "ck_model_profiles_role CHECK (role IN ('stage','review','critic')))",
    ):
        connection.execute(sa.text(statement))


def _seed(connection):
    refs = json.dumps([{"schema": "i2h.hypotheses/v1", "stage_key": "hypothesis", "note": "exd"}])
    snapshot = json.dumps({"engine": "exd", "stage_key": "experiment_plan"})
    obligations = json.dumps(
        [{"source_stage_key": "hypothesis", "target_stage_key": "experiment_plan"}]
    )
    for statement, params in (
        (
            "INSERT INTO stage_runs VALUES ('a', 'i2h', 'hypothesis', :r, :s)",
            {"r": refs, "s": "{}"},
        ),
        (
            "INSERT INTO stage_runs VALUES ('b', 'exd', 'experiment_plan', '[]', :s)",
            {"s": snapshot},
        ),
        (
            "INSERT INTO research_runs VALUES ('r', 'experiment_plan', :o, 'p-1')",
            {"o": obligations},
        ),
        ("INSERT INTO run_events VALUES (1, 'experiment_plan', 'exd.note')", {}),
        ("INSERT INTO pi_notes VALUES ('n', 'experiment_plan')", {}),
        ("INSERT INTO run_artifacts VALUES ('x', 'exd.exp_plan/v1')", {}),
        ("INSERT INTO run_artifacts VALUES ('y', 'review.findings/v1')", {}),
        ("INSERT INTO pi_consultations VALUES ('c', :q, NULL)", {"q": refs}),
        ("INSERT INTO model_profiles VALUES ('m1', 'stage')", {}),
        ("INSERT INTO model_profiles VALUES ('m2', 'critic')", {}),
    ):
        connection.execute(sa.text(statement), params)


def _all(connection, sql):
    return connection.execute(sa.text(sql)).all()


def test_names_are_renamed_up_and_back_and_critic_and_popper_are_dropped():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        _create(connection)
        _seed(connection)
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        assert _all(connection, "SELECT engine_key, stage_key FROM stage_runs ORDER BY id") == [
            ("hypothesis", "hypothesis"),
            ("experiment_design", "experiment_design"),
        ]
        (refs,) = connection.execute(
            sa.text("SELECT input_refs FROM stage_runs WHERE id='a'")
        ).one()
        assert json.loads(refs) == [
            {"schema": "hypothesis.hypotheses/v1", "stage_key": "hypothesis", "note": "exd"}
        ]
        (snap,) = connection.execute(
            sa.text("SELECT config_snapshot FROM stage_runs WHERE id='b'")
        ).one()
        assert json.loads(snap) == {"engine": "experiment_design", "stage_key": "experiment_design"}
        (obl,) = connection.execute(sa.text("SELECT obligations FROM research_runs")).one()
        assert json.loads(obl)[0]["target_stage_key"] == "experiment_design"
        assert _all(connection, "SELECT current_stage_key FROM research_runs") == [
            ("experiment_design",)
        ]
        # Event history keeps its written type; the stage key column follows.
        assert _all(connection, "SELECT stage_key, type FROM run_events") == [
            ("experiment_design", "exd.note")
        ]
        assert _all(connection, "SELECT stage_key FROM pi_notes") == [("experiment_design",)]
        assert _all(connection, 'SELECT "schema" FROM run_artifacts ORDER BY id') == [
            ("experiment_design.exp_plan/v1",),
            ("review.findings/v1",),
        ]
        (request,) = connection.execute(sa.text("SELECT request FROM pi_consultations")).one()
        assert json.loads(request)[0]["schema"] == "hypothesis.hypotheses/v1"
        assert _all(connection, "SELECT role FROM model_profiles") == [("stage",)]
        columns = {c["name"] for c in sa.inspect(connection).get_columns("research_runs")}
        assert "popper_run_id" not in columns
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert _all(connection, "SELECT engine_key, stage_key FROM stage_runs ORDER BY id") == [
            ("i2h", "hypothesis"),
            ("exd", "experiment_plan"),
        ]
        assert _all(connection, "SELECT current_stage_key FROM research_runs") == [
            ("experiment_plan",)
        ]
        assert _all(connection, 'SELECT "schema" FROM run_artifacts ORDER BY id') == [
            ("exd.exp_plan/v1",),
            ("review.findings/v1",),
        ]
        (refs,) = connection.execute(
            sa.text("SELECT input_refs FROM stage_runs WHERE id='a'")
        ).one()
        assert json.loads(refs)[0]["schema"] == "i2h.hypotheses/v1"
        columns = {c["name"] for c in sa.inspect(connection).get_columns("research_runs")}
        assert "popper_run_id" in columns
    engine.dispose()
