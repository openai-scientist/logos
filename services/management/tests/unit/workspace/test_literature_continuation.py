from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_agent import Mode, Role

from management.workspace import turns


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([{"state": "pending", "needs_decision": False, "tool": "question_screen_round"}], True),
        ([{"state": "pending", "needs_decision": True, "tool": "question_screen_round"}], False),
        ([{"state": "pending", "needs_decision": False, "tool": "question_request_choose"}], False),
        ([{"state": "done", "needs_decision": False, "tool": "question_screen_round"}], False),
        ([{"state": "pending", "tool": "question_screen_round"}], False),
    ],
)
def test_only_explicit_independent_literature_tasks(steps, expected):
    assert turns._independent_literature_work(steps) is expected


@pytest.mark.asyncio
async def test_continuation_requires_current_productive_ungated_turn(monkeypatch):
    workspace_id, session_id = uuid4(), uuid4()
    runtime = SimpleNamespace(
        role=Role.ASSISTANT,
        mode=Mode.TOGETHER,
        model_name="test",
        outcome=SimpleNamespace(status="done", state=None, pending=[]),
    )
    workspace = SimpleNamespace(kind="question")
    session = SimpleNamespace(run_id="run", status="running", turn_id="turn")
    rows = [
        SimpleNamespace(
            seq=3,
            kind="plan.updated",
            payload={
                "turn_id": "turn",
                "steps": [
                    {"state": "pending", "needs_decision": False, "tool": "question_screen_round"}
                ],
            },
        ),
        SimpleNamespace(
            seq=2,
            kind="object.committed",
            object_kind="question.screeningdecision",
            actor_label="assistant:test",
            payload={},
        ),
        SimpleNamespace(seq=1, kind="turn.started", payload={"turn_id": "turn"}),
    ]

    class Result:
        def all(self):
            return rows

    class DB:
        async def get(self, model, _id):
            return workspace if model is turns.Workspace else session

        async def scalars(self, _query):
            return Result()

    @asynccontextmanager
    async def reads(*_args):
        yield DB()

    async def not_finished(*_args):
        return False

    monkeypatch.setattr(turns, "study_reads", reads)
    monkeypatch.setattr(turns, "finished_run", not_finished)
    controller = turns.Turns()
    def check():
        return controller._continue_literature(
            None, session_id, runtime, workspace_id, "run", "turn"
        )
    assert await check()
    rows.pop(1)
    assert not await check()  # no committed progress
    rows.insert(
        1,
        SimpleNamespace(
            seq=2,
            kind="object.committed",
            object_kind="question.screeningdecision",
            actor_label="assistant:test",
            payload={},
        ),
    )
    runtime.outcome.state = "approval"
    assert not await check()
    runtime.outcome.state = None
    runtime.mode = Mode.GUIDED
    assert not await check()
    runtime.mode = Mode.TOGETHER
    session.run_id = "another-run"
    assert not await check()
