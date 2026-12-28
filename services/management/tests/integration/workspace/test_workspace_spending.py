"""A Workspace agent turn spends the project's budget: its usage goes into the cost ledger once,
by the increase, a project past its monthly limit gets no new turn and its managers an alert,
and each turn is a monitoring event."""

from datetime import UTC, datetime
from uuid import UUID

import pytest
from agents.testing import assistant_message, function_call
from agents.usage import Usage
from sqlalchemy import func, select

from management.core import telemetry
from management.core.errors import APIError
from management.projects.models import Notification
from management.projects.settings_service import patch_section
from management.research.models import BudgetAccount, CostEntry, CostLedgerStart
from management.workspace import continuity
from management.workspace.record import study_writes
from management.workspace.turns import WorkspaceContext, book_usage
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
)


def usage(i: int, o: int) -> Usage:
    return Usage(requests=1, input_tokens=i, output_tokens=o, total_tokens=i + o)


async def entries(harness: Harness, project_id) -> list[CostEntry]:
    async with harness.factory() as db:
        return list(
            await db.scalars(
                select(CostEntry)
                .where(CostEntry.project_id == UUID(str(project_id)))
                .order_by(CostEntry.occurred_at, CostEntry.source_key)
            )
        )


@pytest.fixture
def sent(monkeypatch):
    """The monitoring events this process emits."""
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(telemetry, "_sink", lambda kind, **fields: events.append((kind, fields)))
    return events


async def test_a_turn_books_its_increase_once_and_is_a_monitoring_event(harness: Harness, sent):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                {"output": [function_call("drop_rows", {"dataset": "d1", "rule": "x"},
                                          call_id="c1")],
                 "usage": usage(20, 5)},
                {"output": [assistant_message("done")], "usage": usage(30, 4)},
            ],
        )  # fmt: skip
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        turn_id = await turn(harness, client, s, ws["id"], sess["id"])
        response = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals",
            json={"decisions": [{"call_id": "c1", "approve": True}]},
            headers=s.headers,
        )
        assert response.status_code == 202, response.text
        await settle(harness)

    # the turn waited, then went on: each report booked what it added to the turn's totals
    rows = await entries(harness, s.project["id"])
    assert [(r.source, r.source_id, r.run_id, r.role, r.model) for r in rows] == [
        ("workspace", UUID(turn_id), None, "assistant", "ScriptedModel")
    ] * 2
    assert [(r.input_tokens, r.output_tokens) for r in rows] == [(20, 5), (30, 4)]
    reports = [r.payload for r in await records(harness, ws["id"]) if r.kind == "usage"]
    assert [(u["input_tokens"], u["output_tokens"]) for u in reports] == [(20, 5), (50, 9)]

    # the same report again books nothing
    context = WorkspaceContext(
        app_state=harness.app.state,
        workspace_id=UUID(ws["id"]),
        study_id=UUID(s.project["id"]),
        kind="data",
        user_id=UUID(s.session["user"]["id"]),
        role="assistant",
        model="ScriptedModel",
    )
    for report in reports:
        async with study_writes(harness.app.state) as db:
            await book_usage(db, context, report)
    assert len(await entries(harness, s.project["id"])) == 2

    turns = [fields for kind, fields in sent if kind == "agent.turn.completed"]
    assert len(turns) == 4  # two by the turn, two by the replay
    first = turns[0]
    assert first["project_id"] == s.project["id"]
    attributes = first["attributes"]
    assert (attributes["input_tokens"], attributes["output_tokens"]) == (20, 5)
    assert (attributes["cached_tokens"], attributes["reasoning_tokens"]) == (0, 0)
    assert attributes["model"] == "ScriptedModel" and attributes["role"] == "assistant"
    assert first["duration_ms"] == reports[0]["timing"]["total_ms"]


async def limit(harness: Harness, project_id: str, user_id: str, tokens: int) -> None:
    """A monthly limit that stops work, on a ledger that started before this month."""
    async with harness.factory() as db:
        db.add(CostLedgerStart(id=1, started_at=datetime(2026, 1, 1, tzinfo=UTC)))
        await patch_section(
            db,
            project_id=UUID(project_id),
            section="spending",
            version=0,
            values={"capped": True, "token_limit": tokens, "warn_at": "80", "at_limit": "stop"},
            actor_user_id=UUID(user_id),
            request_id=None,
        )
        await db.commit()


async def alerts(harness: Harness, kind: str) -> int:
    async with harness.factory() as db:
        return await db.scalar(select(func.count(Notification.id)).where(Notification.kind == kind))


async def test_a_project_past_its_monthly_limit_gets_no_new_turn_and_an_alert(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[{"output": [assistant_message("hi")], "usage": usage(900, 200)}],
        )
        await limit(harness, s.project["id"], s.session["user"]["id"], 1000)
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        assert await alerts(harness, "budget_exceeded") == 1

        refused = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/turns",
            json={"text": "again"},
            headers=s.headers,
        )

    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "PROJECT_BUDGET_EXCEEDED"
    kinds = [r.kind for r in await records(harness, ws["id"])]
    assert kinds.count("turn.started") == 1  # the refused turn never began


async def test_a_frozen_budget_account_gets_no_new_turn(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("hi")]])
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        async with harness.factory() as db:
            db.add(
                BudgetAccount(
                    project_id=UUID(s.project["id"]),
                    state="frozen",
                    purged_credits=0,
                    kept_credits=0,
                )
            )
            await db.commit()

        refused = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/turns",
            json={"text": "go"},
            headers=s.headers,
        )

    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "ACCOUNT_FROZEN"


async def test_a_card_decided_with_the_budget_spent_is_kept_and_its_turn_goes_on_later(
    harness: Harness, monkeypatch
):
    refuses = [True]

    async def allowed(*_args):
        if refuses[0]:
            raise APIError(409, "PROJECT_BUDGET_EXCEEDED", "The budget is spent")

    async with harness.client() as client:
        s = await study(harness, client, steps=[
            [function_call("drop_rows", {"dataset": "d1", "rule": "x"}, call_id="c1")],
            *[[assistant_message("done")]] * 3,
        ])  # fmt: skip
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        for module in ("router", "turns"):
            monkeypatch.setattr(f"management.workspace.{module}.ensure_turn_allowed", allowed)
        kept = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals", headers=s.headers,
            json={"decisions": [{"call_id": "c1", "approve": True}]},
        )  # fmt: skip
        assert kept.status_code == 202, kept.text
        waiting = (await client.get(f"{s.base}/{ws['id']}/phases")).json()["data"]["waiting"]
        assert "your answer is kept" in waiting["line"]
        refuses[0] = False
        monkeypatch.setattr(continuity, "LIMIT_WAIT", 0.0)
        for task in list(continuity._tasks):  # the server stops, and starts again
            task.cancel()
        await continuity.recover(harness.app.state)
        await settle(harness)
        rows = await records(harness, ws["id"])
    assert [r.payload["decision"] for r in rows if r.kind == "approval.decided"] == ["approved"]
    assert [r.payload["status"] for r in rows if r.kind == "turn.finished"][-1] == "done"
