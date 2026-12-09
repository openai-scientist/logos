import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261209_0121_explore_model_role.py"


def _load():
    spec = importlib.util.spec_from_file_location("explore_model_role_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _run(engine, step):
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            step()


def _insert(engine, role):
    with engine.begin() as connection:
        connection.execute(sa.text("INSERT INTO model_profiles (role) VALUES (:r)"), {"r": role})


def test_the_explore_role_is_allowed_and_goes_back_without_its_profile():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "CREATE TABLE model_profiles (role VARCHAR(20) NOT NULL, CONSTRAINT "
                "ck_model_profiles_role CHECK (role IN ('stage','review')))"
            )
        )
    with pytest.raises(sa.exc.IntegrityError):
        _insert(engine, "explore")
    _insert(engine, "stage")
    _run(engine, migration.upgrade)
    _insert(engine, "explore")
    with pytest.raises(sa.exc.IntegrityError):
        _insert(engine, "critic")
    _run(engine, migration.downgrade)
    with engine.begin() as connection:
        roles = connection.execute(sa.text("SELECT role FROM model_profiles")).scalars().all()
    assert roles == ["stage"]
    with pytest.raises(sa.exc.IntegrityError):
        _insert(engine, "explore")
