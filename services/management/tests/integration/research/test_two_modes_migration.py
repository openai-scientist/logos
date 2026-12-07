import importlib.util
import json
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261022_0042_two_modes.py"


def _load():
    spec = importlib.util.spec_from_file_location("two_modes_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_copilot_full_and_light_become_light_and_auto_stays():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "CREATE TABLE research_runs (id TEXT PRIMARY KEY, interaction_mode TEXT, "
                "review_mode TEXT, CONSTRAINT ck_research_runs_interaction_mode CHECK "
                "(interaction_mode IN ('auto','light','copilot','full')))"
            )
        )
        connection.execute(
            sa.text("CREATE TABLE project_settings (project_id TEXT PRIMARY KEY, sections JSON)")
        )
        for row in (
            ("a", "copilot", "copilot"),
            ("b", "full", "copilot"),
            ("c", "light", "copilot"),
            ("d", "auto", "auto"),
            ("e", None, None),
        ):
            connection.execute(
                sa.text("INSERT INTO research_runs VALUES (:i, :m, :r)"), dict(zip("imr", row))
            )
        for project, mode in (("p1", "full"), ("p2", "auto"), ("p3", "copilot")):
            sections = json.dumps({"runs": {"mode": mode, "budget": "7"}, "general": {}})
            connection.execute(
                sa.text("INSERT INTO project_settings VALUES (:p, :s)"),
                {"p": project, "s": sections},
            )
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        rows = connection.execute(
            sa.text("SELECT id, interaction_mode, review_mode FROM research_runs ORDER BY id")
        ).all()
        assert rows == [
            ("a", "light", "light"),
            ("b", "light", "light"),
            ("c", "light", "light"),
            ("d", "auto", "auto"),
            ("e", None, None),
        ]
        stored = dict(
            connection.execute(sa.text("SELECT project_id, sections FROM project_settings")).all()
        )
        assert [json.loads(stored[p])["runs"] for p in ("p1", "p2", "p3")] == [
            {"mode": "light", "budget": "7"},
            {"mode": "auto", "budget": "7"},
            {"mode": "light", "budget": "7"},
        ]
        with pytest.raises(sa.exc.IntegrityError):
            connection.execute(sa.text("UPDATE research_runs SET interaction_mode = 'copilot'"))
