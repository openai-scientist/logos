from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select

from management.identity.bootstrap_admin import bootstrap_admin
from management.identity.models import User
from management.projects.models import Project
from management.research.models import CostEntry, ResearchRun, StageRun
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.research import case_dict

OVERVIEW = "/api/v1/admin/overview"
ADMIN_EMAIL = "overview-admin@example.com"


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
            first_run_id = uuid4()
            db.add_all([active_project, completed_project, archived_project])
            db.add_all(
                [
                    ResearchRun(
                        id=first_run_id,
                        project_id=active_project.id,
                        created_by_user_id=admin.id,
                        research_case=case_dict(),
                        token_budget=1_000_000,
                        tokens_used=2_500,
                        status="completed",
                        created_at=start,
                        started_at=start,
                        finished_at=start + timedelta(minutes=5),
                    ),
                    ResearchRun(
                        id=uuid4(),
                        project_id=completed_project.id,
                        created_by_user_id=admin.id,
                        research_case=case_dict(),
                        token_budget=1_000_000,
                        tokens_used=0,
                        status="completed",
                        created_at=previous_start,
                        started_at=start,
                        finished_at=start + timedelta(minutes=8),
                    ),
                    ResearchRun(
                        id=uuid4(),
                        project_id=completed_project.id,
                        created_by_user_id=admin.id,
                        research_case=case_dict(),
                        token_budget=1_000_000,
                        status="failed",
                        created_at=previous_start,
                        finished_at=previous_start + timedelta(hours=1),
                    ),
                    ResearchRun(
                        id=uuid4(),
                        project_id=completed_project.id,
                        created_by_user_id=admin.id,
                        research_case=case_dict(),
                        token_budget=1_000_000,
                        status="failed",
                        created_at=end,
                        finished_at=end,
                    ),
                    ResearchRun(
                        id=uuid4(),
                        project_id=active_project.id,
                        created_by_user_id=admin.id,
                        research_case=case_dict(),
                        token_budget=1_000_000,
                        status="running",
                        created_at=start + timedelta(hours=1),
                    ),
                ]
            )
            pending_run = ResearchRun(
                id=uuid4(),
                project_id=active_project.id,
                created_by_user_id=admin.id,
                research_case=case_dict(),
                token_budget=1_000_000,
                status="failed",
                created_at=previous_start,
            )
            db.add(pending_run)
            await db.flush()
            db.add(
                StageRun(
                    research_run_id=first_run_id,
                    stage_key="hypothesis",
                    engine_key="hypothesis",
                    tokens_used=2_500,
                    created_at=start,
                    config_snapshot={
                        "models": {"stage": {"model": "gpt-x"}, "review": {"model": "judge-y"}},
                        "usage": {
                            "stage": {"input": 1_500, "output": 500},
                            "review": {"input": 400, "output": 100},
                        },
                    },
                )
            )
            # A stage run's two roles, then one outside the window.
            db.add_all(
                CostEntry(
                    project_id=active_project.id,
                    run_id=first_run_id,
                    source="stage",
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
        assert data["metrics"]["experiment_runs"]["value"] == 2
        assert data["metrics"]["successful_runs_rate"]["value"] == 100
        assert data["metrics"]["successful_runs_rate"]["previous_value"] == 0
        assert data["metrics"]["successful_runs_rate"]["change"] == 100
        assert data["metrics"]["active_runs"]["value"] == 1
        assert data["metrics"]["review_queue"]["value"] == 0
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
        assert [run["status"] for run in data["recent_runs"]] == ["running", "completed"]
