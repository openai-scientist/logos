from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select

from management.identity.bootstrap_admin import bootstrap_admin
from management.identity.models import User
from management.projects.models import Project
from management.research.models import CostEntry
from management.workspace.models import AgentSession, StudyRecord, Workspace
from tests.helpers.harness import Harness
from tests.helpers.identity import login

OVERVIEW = "/api/v1/admin/overview"
ADMIN_EMAIL = "overview-admin@example.com"


def _runs(project: Project, kind: str, *states: str | None) -> list:
    """A workspace of ``kind`` with one run for each state; None is a run still open."""
    workspace = Workspace(id=uuid4(), project_id=project.id, kind=kind, name=kind)
    rows: list = []
    for number, state in enumerate(states, 1):
        for event, status in (("run.started", None), ("run.finished", state))[
            : 1 if state is None else 2
        ]:
            rows.append(
                StudyRecord(
                    study_id=project.id,
                    workspace_id=workspace.id,
                    seq=len(rows) + 1,
                    kind=event,
                    object_kind="workspace.run",
                    object_id=f"{kind}-{number}",
                    status=status,
                    actor_kind="user",
                    record_sha256="0" * 64,
                )
            )
    return [workspace, *rows]


async def _login_admin(harness: Harness, client) -> None:
    await login(harness, client, uid="overview-admin", email=ADMIN_EMAIL)
    await bootstrap_admin(ADMIN_EMAIL, settings=harness.settings, session_factory=harness.factory)


@pytest.mark.asyncio
async def test_overview_uses_real_sources_and_half_open_windows(harness: Harness) -> None:
    async with harness.client() as admin_client, harness.client() as member_client:
        await _login_admin(harness, admin_client)
        await login(
            harness, member_client, uid="overview-member", email="overview-member@example.com"
        )
        now = datetime.now(UTC)
        start = datetime(2026, 10, 1, tzinfo=UTC)
        end = datetime(2026, 10, 2, tzinfo=UTC)
        previous_start = start - timedelta(days=1)

        async with harness.factory() as db:
            admin = await db.scalar(select(User).where(User.email == ADMIN_EMAIL))
            assert admin is not None
            active_project = Project(
                id=uuid4(),
                name="Active study",
                slug="active-study",
                owner_user_id=admin.id,
                tenant_id=admin.tenant_id,
                status="researching",
                created_at=previous_start,
            )
            completed_project = Project(
                id=uuid4(),
                name="Completed study",
                slug="completed-study",
                owner_user_id=admin.id,
                tenant_id=admin.tenant_id,
                status="completed",
                created_at=previous_start,
            )
            archived_project = Project(
                id=uuid4(),
                name="Archived study",
                slug="archived-study",
                owner_user_id=admin.id,
                tenant_id=admin.tenant_id,
                status="researching",
                archived_at=now,
                created_at=previous_start,
            )
            db.add_all([active_project, completed_project, archived_project])
            await db.flush()
            for rows in (
                _runs(active_project, "data", "completed", "failed", None),
                _runs(active_project, "question", None),
                _runs(archived_project, "data", "completed"),
            ):
                db.add(rows[0])
                await db.flush()
                db.add_all(rows[1:])
                if rows[0].kind == "question":
                    db.add(
                        AgentSession(
                            workspace_id=rows[0].id,
                            role="assistant",
                            run_id="question-1",
                            status="running",
                        )
                    )
            # Two roles in the window, then one outside it.
            db.add_all(
                CostEntry(
                    project_id=active_project.id,
                    source="workspace",
                    source_id=uuid4(),
                    source_key=uuid4().hex,
                    role=role,
                    model=model,
                    input_tokens=i,
                    output_tokens=o,
                    occurred_at=at,
                )
                for role, model, i, o, at in (
                    ("stage", "gpt-x", 1_500, 500, start),
                    ("review", "judge-y", 400, 100, start),
                    ("stage", "gpt-x", 9_000, 9_000, end),
                )
            )
            await db.commit()

        denied = await member_client.get(
            OVERVIEW,
            params={"from": start.isoformat(), "to": end.isoformat()},
        )
        assert denied.status_code == 403

        response = await admin_client.get(
            OVERVIEW,
            params={
                "section": "projects",
                "from": start.isoformat(),
                "to": end.isoformat(),
                "timezone": "Asia/Ho_Chi_Minh",
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        data = body["data"]
        assert body["meta"]["pagination"] is None
        assert data["window"] == {
            "from": start.isoformat().replace("+00:00", "Z"),
            "to": end.isoformat().replace("+00:00", "Z"),
            "timezone": "Asia/Ho_Chi_Minh",
        }
        assert data["metrics"]["active_projects"]["value"] == 1
        assert data["metrics"]["total_projects"]["value"] == 3
        assert data["metrics"]["archived_projects"]["value"] == 1
        assert "money_metrics" not in data
        token_usage = data["metrics"]["token_usage"]
        assert (token_usage["value"], token_usage["unit"], token_usage["available"]) == (
            2_500,
            "tokens",
            True,
        )
        by_model = next(b for b in data["breakdowns"] if b["key"] == "token_usage_by_model")
        assert by_model["unit"] == "tokens" and by_model["available"] is True
        assert by_model["items"] == [
            {"id": "stage:gpt-x", "label": "gpt-x (stage)", "value": 2_000},
            {"id": "review:judge-y", "label": "judge-y (review)", "value": 500},
        ]
        assert by_model["total"] == 2_500
        # The window is 07:00 to 07:00 in Ho Chi Minh City, so it touches two local days.
        (by_day,) = [s for s in data["series"] if s["key"] == "token_usage"]
        assert [(p["timestamp"], p["value"]) for p in by_day["points"]] == [
            ("2026-09-30T17:00:00Z", 2_500),
            ("2026-10-01T17:00:00Z", 0),
        ]
        by_role = {s["key"]: [p["value"] for p in s["points"]] for s in data["series"]}
        assert by_role["token_usage:stage"] == [2_000, 0]
        assert by_role["token_usage:review"] == [500, 0]
        # The runs of an archived project are left out.
        runs = next(b for b in data["breakdowns"] if b["key"] == "runs_by_stage")
        assert {item["id"]: item["value"] for item in runs["items"]} == {
            "data:completed": 1,
            "data:ended": 1,
            "data:open": 1,
            "question:working": 1,
        }
        assert runs["total"] == 4
