import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path("alembic/versions/20261026_0054_drop_stage_review.py")
OLD_KINDS = (
    "'charter','gate_question','gate_review','stage_outcome','failure','close','stage_review'"
)


def _load():
    spec = importlib.util.spec_from_file_location("drop_stage_review_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _insert(connection, id_, kind):
    connection.execute(sa.text(f"INSERT INTO pi_consultations VALUES ('{id_}', '{kind}')"))


def test_stage_review_rows_are_deleted_and_the_kind_is_no_longer_allowed():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "CREATE TABLE pi_consultations (id TEXT PRIMARY KEY, kind TEXT, CONSTRAINT "
                f"ck_pi_consultations_kind CHECK (kind IN ({OLD_KINDS})))"
            )
        )
        _insert(connection, "a", "stage_review")
        _insert(connection, "b", "stage_outcome")
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        rows = connection.execute(sa.text("SELECT id, kind FROM pi_consultations")).all()
        assert rows == [("b", "stage_outcome")]
        with pytest.raises(sa.exc.IntegrityError):
            _insert(connection, "c", "stage_review")
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        _insert(connection, "d", "stage_review")
    engine.dispose()
