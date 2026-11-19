from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import select, update

from management.infra.secret_box import SecretBox
from management.integrations import worker
from management.integrations.models import IntegrationDelivery, ProjectIntegration
from management.integrations.sender import SendResult
from management.projects.models import Notification
from management.research.models import ResearchRun
from tests.helpers.harness import APP_URL, CONNECTION_KEY, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code, create_project
from tests.helpers.research import case_dict

SLACK = "https://hooks.slack.com/services/T000/B000/secretTOKEN9876"
SLACK_2 = "https://hooks.slack.com/services/T000/B111/otherTOKEN5555"


class World:
    def __init__(self, harness: Harness, client, session, project, integration_id: str) -> None:
        self.harness, self.client, self.session = harness, client, session
        self.project, self.integration_id = project, UUID(integration_id)

    async def once(self) -> bool:
        return await worker.run_once(
            self.harness.factory,
            self.harness.webhooks,
            box=SecretBox(CONNECTION_KEY),
            app_url=APP_URL,
            hub=self.harness.app.state.notification_hub,
        )

    async def finish_run(
        self, status: str = "completed", problem: str | None = "Study time and exam scores"
    ) -> UUID:
        async with self.harness.factory() as db:
            started = datetime.now(UTC) - timedelta(minutes=75)
            run = ResearchRun(
                project_id=UUID(self.project["id"]),
                created_by_user_id=UUID(self.session["user"]["id"]),
                research_case=case_dict(problem),
                status="running",
                token_budget=5_000,
                started_at=started,
            )
            db.add(run)
            await db.commit()
            run.status, run.finished_at = status, started + timedelta(minutes=75)
            await db.commit()
            return run.id

    async def delivery(self) -> IntegrationDelivery:
        async with self.harness.factory() as db:
            return await db.scalar(
                select(IntegrationDelivery).order_by(IntegrationDelivery.created_at.desc())
            )

    async def integration(self) -> ProjectIntegration:
        async with self.harness.factory() as db:
            return await db.get(ProjectIntegration, self.integration_id)

    async def make_due(self) -> None:
        async with self.harness.factory() as db:
            await db.execute(
                update(IntegrationDelivery)
                .where(IntegrationDelivery.status == "pending")
                .values(next_attempt_at=datetime.now(UTC) - timedelta(seconds=1))
            )
            await db.commit()

    async def notices(self) -> int:
        async with self.harness.factory() as db:
            rows = await db.scalars(
                select(Notification).where(Notification.kind == "integration_failed")
            )
            return len(list(rows))


@pytest.fixture
async def world(harness: Harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session, name="Lab")
        response = await client.post(
            f"{PROJECTS}/{project['id']}/integrations",
            json={
                "provider": "slack",
                "name": "Team",
                "webhook_url": SLACK,
                "events": ["run.finished", "run.awaiting_review"],
            },
            headers=mutation_headers(session["csrf_token"]),
        )
        yield World(harness, client, session, project, response.json()["data"]["id"])


@pytest.mark.asyncio
async def test_deliveries_history_for_managers(world: World) -> None:
    harness = world.harness
    world.harness.webhooks.result = SendResult("permanent", 404, "WEBHOOK_NOT_FOUND")
    await world.finish_run()
    await world.once()
    url = f"{PROJECTS}/{world.project['id']}/integrations/{world.integration_id}/deliveries"
    listed = await world.client.get(url)
    assert listed.status_code == 200, listed.text
    [item] = listed.json()["data"]
    assert item["event"] == "run.finished"
    assert (item["status"], item["response_code"], item["error_code"]) == (
        "failed",
        404,
        "WEBHOOK_NOT_FOUND",
    )
    assert item["error_message"]
    assert (await world.client.get(url, params={"limit": 51})).status_code == 422

    async with harness.client() as researcher_client:
        await login(harness, researcher_client, uid="res", email="res@example.com")
        await add_member(
            world.client, world.session, world.project["id"], "res@example.com", "researcher"
        )
        assert code(await researcher_client.get(url)) == (403, "ROLE_REQUIRED")
