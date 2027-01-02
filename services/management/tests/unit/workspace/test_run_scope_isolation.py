from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from management.core.errors import APIError
from management.projects.models import Project  # noqa: F401 - register the referenced table
from management.workspace.models import StudyRecord
from management.workspace.run_scope import guard_write, requested_run, selected_run_id


class Rows:
    def __init__(self, rows):
        self.rows = rows

    async def scalars(self, _query):
        return self.rows

    async def scalar(self, _query):
        return None


def start(run_id, seq=1):
    return SimpleNamespace(kind="run.started", object_id=run_id, seq=seq, payload={})


@pytest.mark.asyncio
async def test_selection_and_late_unowned_write():
    workspace = uuid4()
    db = Rows([start("a"), start("b", 2)])
    with pytest.raises(APIError, match="Select an active Run") as error:
        await selected_run_id(db, workspace)
    assert error.value.code == "RUN_ID_REQUIRED"
    token = requested_run.set((workspace, "a"))
    try:
        assert await selected_run_id(db, workspace) == "a"
    finally:
        requested_run.reset(token)
    token = requested_run.set((workspace, ""))
    try:
        assert await selected_run_id(Rows([]), workspace) is None
        with pytest.raises(APIError) as error:
            await guard_write(Rows([start("a")]), workspace)
        assert error.value.code == "RUN_MISMATCH"
    finally:
        requested_run.reset(token)


def test_reads_and_new_records_are_isolated_by_run():
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(CreateTable(StudyRecord.__table__, include_foreign_key_constraints=[]))
    workspace, study = uuid4(), uuid4()
    with Session(engine) as db:
        for seq, run_id in enumerate((None, "a", "b"), 1):
            db.add(
                StudyRecord(
                    id=uuid4(),
                    study_id=study,
                    workspace_id=workspace,
                    seq=seq,
                    run_id=run_id,
                    kind="test",
                    actor_kind="user",
                    record_sha256="x",
                )
            )
        db.commit()
        for run_id, expected in (("", None), ("a", "a"), ("b", "b")):
            token = requested_run.set((workspace, run_id))
            try:
                assert [r.run_id for r in db.scalars(select(StudyRecord))] == [expected]
                assert (
                    len(
                        list(
                            db.scalars(select(StudyRecord).execution_options(include_all_runs=True))
                        )
                    )
                    == 3
                )
            finally:
                requested_run.reset(token)
        token = requested_run.set((workspace, "a"))
        try:
            row = StudyRecord(
                id=uuid4(),
                study_id=study,
                workspace_id=workspace,
                seq=4,
                kind="test",
                actor_kind="user",
                record_sha256="x",
            )
            db.add(row)
            db.flush()
            assert row.run_id == "a"
        finally:
            requested_run.reset(token)
    engine.dispose()
