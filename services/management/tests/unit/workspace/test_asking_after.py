"""A question to the tutor about a finished Run is kept under that Run; nothing else writes."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from management.core.errors import APIError
from management.workspace.run_scope import _select_start, asking_after, requested_run, studio_read


class _Db:
    def __init__(self, start):
        self.start = start

    async def scalar(self, _query):
        return self.start

    async def scalars(self, _query):
        return []  # no Run is open any more


@pytest.fixture
def finished():
    workspace_id = uuid4()
    scope = (workspace_id, "run-1")
    tokens = (requested_run.set(scope), studio_read.set(scope))
    yield workspace_id, scope
    studio_read.reset(tokens[1])
    requested_run.reset(tokens[0])


async def test_a_finished_run_is_read_but_not_written(finished):
    workspace_id, _ = finished
    start = SimpleNamespace(object_id="run-1")
    assert await _select_start(_Db(start), workspace_id) is start
    with pytest.raises(APIError) as refused:
        await _select_start(_Db(start), workspace_id, for_write=True)
    assert refused.value.code == "RUN_MISMATCH"


async def test_a_question_about_it_is_kept_under_it(finished):
    workspace_id, scope = finished
    start = SimpleNamespace(object_id="run-1")
    token = asking_after.set(scope)
    try:
        assert await _select_start(_Db(start), workspace_id, for_write=True) is start
    finally:
        asking_after.reset(token)
