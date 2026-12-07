import importlib.util
import json
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261026_0054_drop_stage_review.py"
OLD_KINDS = (
    "'charter','gate_question','gate_review','stage_outcome','failure','close','stage_review'"
)


def _load():
    spec = importlib.util.spec_from_file_location("drop_stage_review_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _insert(connection, id_, kind, status="decided", stage_run_id=None):
    connection.execute(
        sa.text(
            "INSERT INTO pi_consultations (id, kind, status, stage_run_id) "
            "VALUES (:id, :kind, :status, :stage_run_id)"
        ),
        {"id": id_, "kind": kind, "status": status, "stage_run_id": stage_run_id},
    )


def _create(connection):
    connection.execute(
        sa.text(
            "CREATE TABLE pi_consultations (id TEXT PRIMARY KEY, kind TEXT, status TEXT, "
            "stage_run_id TEXT, resolved_at TIMESTAMP, failure TEXT, CONSTRAINT "
            f"ck_pi_consultations_kind CHECK (kind IN ({OLD_KINDS})))"
        )
    )


def test_stage_review_rows_are_deleted_and_the_kind_is_no_longer_allowed():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        _create(connection)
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


def test_an_open_review_becomes_a_failed_stage_outcome_unless_the_stage_has_one():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        _create(connection)
        _insert(connection, "queued", "stage_review", "queued", "s1")
        _insert(connection, "sent", "stage_review", "sent", "s2")
        _insert(connection, "resolved", "stage_review", "decided", "s3")
        _insert(connection, "covered", "stage_review", "sent", "s4")
        _insert(connection, "outcome", "stage_outcome", "applied", "s4")
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        rows = {
            row.id: row
            for row in connection.execute(sa.text("SELECT * FROM pi_consultations")).all()
        }
        assert set(rows) == {"queued", "sent", "outcome"}
        for id_ in ("queued", "sent"):
            assert (rows[id_].kind, rows[id_].status) == ("stage_outcome", "failed")
            assert rows[id_].resolved_at is not None
            assert json.loads(rows[id_].failure)["code"] == "stage_review_removed"
        assert rows["outcome"].status == "applied" and rows["outcome"].failure is None
    engine.dispose()
