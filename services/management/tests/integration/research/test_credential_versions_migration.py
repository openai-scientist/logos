import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261119_0076_credential_versions.py"


def _load():
    spec = importlib.util.spec_from_file_location("credential_versions_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_a_saved_key_becomes_the_active_first_version_and_comes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as c:
        c.execute(
            sa.text(
                "CREATE TABLE model_profiles (id CHAR(32) PRIMARY KEY, role VARCHAR(20), "
                "api_key_encrypted TEXT)"
            )
        )
        c.execute(sa.text("INSERT INTO model_profiles VALUES ('a', 'stage', 'sealed-a')"))
        c.execute(sa.text("INSERT INTO model_profiles VALUES ('b', 'review', NULL)"))
        with Operations.context(MigrationContext.configure(c)):
            migration.upgrade()
        rows = c.execute(
            sa.text("SELECT role, version, ciphertext, state FROM credential_versions")
        ).fetchall()
        assert rows == [("stage", 1, "sealed-a", "active")]
        assert "api_key_encrypted" not in {
            col["name"] for col in sa.inspect(c).get_columns("model_profiles")
        }
    with engine.begin() as c:
        with Operations.context(MigrationContext.configure(c)):
            migration.downgrade()
        back = c.execute(
            sa.text("SELECT role, api_key_encrypted FROM model_profiles ORDER BY role")
        ).fetchall()
        assert back == [("review", None), ("stage", "sealed-a")]
    engine.dispose()
