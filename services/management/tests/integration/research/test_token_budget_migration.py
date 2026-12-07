import importlib.util
import json
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261022_0045_token_budget.py"


def _load():
    spec = importlib.util.spec_from_file_location("token_budget_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _create(connection):
    for statement in (
        "CREATE TABLE research_runs (id TEXT PRIMARY KEY, status TEXT, "
        "budget_usd NUMERIC(10, 2) NOT NULL, cost_usd NUMERIC(10, 4) NOT NULL, "
        "cost_unknown BOOLEAN NOT NULL DEFAULT 0)",
        "CREATE TABLE stage_runs (id TEXT PRIMARY KEY, cost_usd NUMERIC(12, 4) DEFAULT 0)",
        "CREATE TABLE pi_consultations (id TEXT PRIMARY KEY, "
        "cost_usd NUMERIC(12, 4) NOT NULL DEFAULT 0)",
        "CREATE TABLE model_profiles (id TEXT PRIMARY KEY, role TEXT, "
        "input_usd_per_mtok NUMERIC(12, 6), output_usd_per_mtok NUMERIC(12, 6))",
        "CREATE TABLE project_settings (project_id TEXT PRIMARY KEY, sections JSON)",
        "INSERT INTO research_runs VALUES ('r1', 'completed', 5, 1.25, 1), "
        "('r2', 'running', 20, 0, 0)",
        "INSERT INTO stage_runs VALUES ('s1', 0.5), ('s2', NULL)",
        "INSERT INTO pi_consultations VALUES ('c1', 0.1)",
        "INSERT INTO model_profiles VALUES ('m1', 'stage', 1, 2)",
    ):
        connection.execute(sa.text(statement))
    sections = json.dumps({"runs": {"mode": "light", "budget": "7"}, "general": {}})
    connection.execute(
        sa.text("INSERT INTO project_settings VALUES ('p1', :s), ('p2', '{}')"), {"s": sections}
    )


def _columns(connection, table):
    return {column["name"] for column in sa.inspect(connection).get_columns(table)}


def test_upgrade_converts_columns_and_drops_the_old_usd_values():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        _create(connection)
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        assert _columns(connection, "research_runs") >= {"token_budget", "tokens_used"}
        assert not _columns(connection, "research_runs") & {
            "budget_usd",
            "cost_usd",
            "cost_unknown",
        }
        assert "cost_usd" not in _columns(connection, "stage_runs")
        assert "tokens_used" in _columns(connection, "stage_runs")
        assert "cost_usd" not in _columns(connection, "pi_consultations")
        assert "tokens_used" in _columns(connection, "pi_consultations")
        assert not _columns(connection, "model_profiles") & {
            "input_usd_per_mtok",
            "output_usd_per_mtok",
        }
        # Old runs get the default budget and no usage: nothing is null, nothing converted.
        assert connection.execute(
            sa.text("SELECT id, token_budget, tokens_used FROM research_runs ORDER BY id")
        ).all() == [("r1", 4_000_000, 0), ("r2", 4_000_000, 0)]
        assert connection.execute(
            sa.text("SELECT tokens_used FROM stage_runs")
        ).scalars().all() == [
            0,
            0,
        ]
        stored = dict(
            connection.execute(sa.text("SELECT project_id, sections FROM project_settings")).all()
        )
        assert json.loads(stored["p1"])["runs"] == {"mode": "light"}  # the USD amount is dropped
        assert json.loads(stored["p2"]) == {}


def test_downgrade_restores_the_columns_empty():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        _create(connection)
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
            migration.downgrade()
        assert _columns(connection, "research_runs") >= {"budget_usd", "cost_usd", "cost_unknown"}
        assert not _columns(connection, "research_runs") & {"token_budget", "tokens_used"}
        assert {"cost_usd"} <= _columns(connection, "stage_runs")
        assert {"cost_usd"} <= _columns(connection, "pi_consultations")
        assert {"input_usd_per_mtok", "output_usd_per_mtok"} <= _columns(
            connection, "model_profiles"
        )
        assert connection.execute(
            sa.text("SELECT budget_usd, cost_usd, cost_unknown FROM research_runs")
        ).all() == [(0, 0, 0), (0, 0, 0)]
        assert (
            connection.execute(sa.text("SELECT input_usd_per_mtok FROM model_profiles")).scalar()
            is None
        )
