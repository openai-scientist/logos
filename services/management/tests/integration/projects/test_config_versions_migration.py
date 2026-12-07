import importlib.util
import json
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261119_0074_config_versions.py"
PROJECT = UUID("11111111-2222-3333-4444-555555555555")


def _load():
    spec = importlib.util.spec_from_file_location("config_versions_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_saved_settings_become_versions_keeping_the_project_number_and_come_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as c:
        for ddl in (
            "CREATE TABLE users (id CHAR(32) PRIMARY KEY)",
            "CREATE TABLE projects (id CHAR(32) PRIMARY KEY)",
            'CREATE TABLE platform_settings (id INTEGER PRIMARY KEY, "values" JSON NOT NULL, '
            "updated_by_user_id CHAR(32), updated_at DATETIME NOT NULL)",
            'CREATE TABLE engine_settings (engine_key VARCHAR(100) PRIMARY KEY, "values" JSON NOT '
            "NULL, updated_by_user_id CHAR(32), updated_at DATETIME NOT NULL)",
            "CREATE TABLE project_settings (project_id CHAR(32) PRIMARY KEY, version INTEGER NOT "
            "NULL, sections JSON NOT NULL, updated_by_user_id CHAR(32), created_at DATETIME NOT "
            "NULL, updated_at DATETIME NOT NULL)",
        ):
            c.execute(sa.text(ddl))
        c.execute(sa.text("INSERT INTO projects VALUES (:p)"), {"p": PROJECT.hex})
        c.execute(
            sa.text("INSERT INTO platform_settings VALUES (1, :v, NULL, '2026-11-01')"),
            {"v": json.dumps({"max_rounds": 5})},
        )
        c.execute(
            sa.text("INSERT INTO engine_settings VALUES ('hypothesis', :v, NULL, '2026-11-01')"),
            {"v": json.dumps({"tone": "formal"})},
        )
        c.execute(
            sa.text(
                "INSERT INTO project_settings VALUES (:p, 4, :v, NULL, '2026-11-01', '2026-11-02')"
            ),
            {"p": PROJECT.hex, "v": json.dumps({"runs": {"retry": False}})},
        )
        with Operations.context(MigrationContext.configure(c)):
            migration.upgrade()
        rows = c.execute(
            sa.text('SELECT scope_type, scope_id, version, "values" FROM config_versions')
        ).fetchall()
        assert sorted((r[0], r[1], r[2], json.loads(r[3])) for r in rows) == [
            ("engine", "hypothesis", 1, {"tone": "formal"}),
            ("platform", "platform", 1, {"max_rounds": 5}),
            ("project", str(PROJECT), 4, {"runs": {"retry": False}}),
        ]
        assert "project_settings" not in sa.inspect(c).get_table_names()
    with engine.begin() as c:
        with Operations.context(MigrationContext.configure(c)):
            migration.downgrade()
        assert c.execute(sa.text("SELECT version, sections FROM project_settings")).fetchall() == [
            (4, json.dumps({"runs": {"retry": False}}))
        ]
        assert json.loads(
            c.execute(sa.text('SELECT "values" FROM platform_settings')).scalar()
        ) == {"max_rounds": 5}
        assert "config_versions" not in sa.inspect(c).get_table_names()
    engine.dispose()
