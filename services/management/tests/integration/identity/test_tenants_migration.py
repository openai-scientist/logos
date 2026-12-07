import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261119_0078_tenants.py"


def _load():
    spec = importlib.util.spec_from_file_location("tenants_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_existing_users_and_projects_join_the_default_tenant_and_come_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as c:
        c.execute(sa.text("CREATE TABLE users (id CHAR(32) PRIMARY KEY, email TEXT)"))
        c.execute(sa.text("CREATE TABLE projects (id CHAR(32) PRIMARY KEY, name TEXT)"))
        c.execute(sa.text("INSERT INTO users VALUES ('u', 'a@example.com')"))
        c.execute(sa.text("INSERT INTO projects VALUES ('p', 'study')"))
        with Operations.context(MigrationContext.configure(c)):
            migration.upgrade()
        default = migration.DEFAULT_TENANT_ID.hex
        assert c.execute(sa.text("SELECT id, state FROM tenants")).fetchall() == [
            (default, "active")
        ]
        for table in ("users", "projects"):
            assert c.execute(sa.text(f"SELECT tenant_id FROM {table}")).scalar() == default
    with engine.begin() as c:
        with Operations.context(MigrationContext.configure(c)):
            migration.downgrade()
        assert "tenant_id" not in {col["name"] for col in sa.inspect(c).get_columns("users")}
        assert c.execute(sa.text("SELECT name FROM projects")).scalar() == "study"
    engine.dispose()
