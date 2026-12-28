"""What was seen of the sealed rows is counted, whatever became of the code that showed it, and
they are read only once the person opened them, by a design that confirms there."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from management.core.errors import APIError
from management.workspace.execution import service
from management.workspace.execution.analyse import SEALED_LOOKS, analyse, sealed_looks_left


def test_a_sealed_analysis_that_printed_before_it_crashed_is_a_look():
    def look(**kw):
        return {"design": "D", "part": "sealed", **kw}

    state = SimpleNamespace(analyses=[
        look(failure="KeyError", output="estimate 0.3"),
        look(fork="F1", result={"n": 1}),  # the plan's own
        look(fork="F1", result={"n": 2}),  # the same fork looked at again
        look(failure="SyntaxError", output=""),  # showed nothing
        look(part="development", result={"n": 1}),
    ])  # fmt: skip
    assert sealed_looks_left(state, "D") == SEALED_LOOKS - 2


WORKSPACE = SimpleNamespace(id="w", project_id="p")


def _state(**changes):
    """A family of two designs, of which D alone confirms; opened and read unless said."""
    family = SimpleNamespace(protocols={"D": None, "E": None}, confirms=["D"], name=str)
    held = {"family": family, "seal": {"id": "s"}, "reading": {"seq": 1}, "analyses": []}
    return SimpleNamespace(**{**held, **changes})


@pytest.fixture
def held(monkeypatch):
    """The Workspace holds ``state``: neither a record nor a table is behind it."""

    def hold(state):
        async def get(*_args, **_kwargs):
            return WORKSPACE

        @asynccontextmanager
        async def opened(*_args):
            yield SimpleNamespace(get=get)

        async def state_of(*_args):
            return state

        async def limit(*_args):
            return 60

        for name in ("study_reads", "study_writes"):
            monkeypatch.setattr(f"management.workspace.execution.service.{name}", opened)
        monkeypatch.setattr("management.workspace.execution.analyse.study_reads", opened)
        monkeypatch.setattr(service, "state_of", state_of)
        monkeypatch.setattr(service, "run_seconds_limit", limit)

    return hold


LOOKED = [{"design": "D", "part": "sealed", "result": {"n": 1}}] * SEALED_LOOKS


@pytest.mark.parametrize(
    ("design", "changes", "code"),
    [
        ("D", {"seal": None}, "SEAL_CLOSED"),
        ("E", {}, "SEAL_CLOSED"),
        ("D", {"analyses": LOOKED}, "SEALED_LOOKS_SPENT"),
    ],
)
async def test_an_analysis_reads_the_sealed_rows_only_opened_and_only_so_often(
    held, design, changes, code
):
    held(_state(**changes))
    with pytest.raises(APIError) as refused:
        await analyse(
            None, WORKSPACE, design=design, part="sealed", purpose="look", code="", fork=None,
            user_id=None, actor_label="a",
        )  # fmt: skip
    assert refused.value.code == code


@pytest.mark.parametrize(
    ("design", "changes", "code"),
    [("D", {"seal": None}, "SEAL_CLOSED"), ("E", {}, "NOT_A_CONFIRMATION")],
)
async def test_a_run_reads_the_sealed_rows_only_opened_and_only_to_confirm(
    held, design, changes, code
):
    held(_state(**changes))
    with pytest.raises(APIError) as refused:
        await service.start_runs(None, WORKSPACE, "sealed", [design], user_id=None)
    assert refused.value.code == code
