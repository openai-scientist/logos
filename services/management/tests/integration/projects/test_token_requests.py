"""A request for more tokens waits for a Project Manager, who raises the limit or says no."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import update

from management.projects.models import TokenRequestRecord
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import add_member, create_project

PROJECTS = "/api/v1/projects"


class _Team:
    """A project with its manager and a Researcher, and what each of them does here."""

    def __init__(self, manager_client, manager, researcher_client, researcher, project):
        self.manager, self.researcher = manager_client, researcher_client
        self.manages = mutation_headers(manager["csrf_token"])
        self.asks = mutation_headers(researcher["csrf_token"])
        self.base = f"{PROJECTS}/{project['id']}"
        self.url = f"{self.base}/spending/requests"

    async def ask(self, message=""):
        return await self.researcher.post(self.url, json={"message": message}, headers=self.asks)

    async def requests(self, client=None):
        return (await (client or self.manager).get(self.url)).json()["data"]

    async def decide(self, request, client=None, headers=None, **body):
        return await (client or self.manager).post(
            f"{self.url}/{request['id']}/decision", json=body, headers=headers or self.manages
        )

    async def waiting(self, client=None):
        inbox = (await (client or self.manager).get("/api/v1/inbox/platform")).json()["data"]
        return [item for item in inbox if item["kind"] == "token_request"]

    async def told(self):
        notices = (await self.researcher.get("/api/v1/notifications")).json()["data"]
        return [n["note"] for n in notices if n["kind"] == "tokens_decided"]

    async def settings(self):
        return (await self.manager.get(f"{self.base}/settings")).json()["data"]

    async def save(self, **values):
        version = (await self.settings())["version"]
        saved = await self.manager.patch(
            f"{self.base}/settings/spending", json={"version": version, "values": values},
            headers=self.manages,
        )  # fmt: skip
        assert saved.status_code == 200, saved.text


async def _team(harness, manager_client, researcher_client) -> _Team:
    manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
    researcher = await login(
        harness, researcher_client, uid="researcher", email="researcher@example.com"
    )
    project = await create_project(manager_client, manager)
    await add_member(manager_client, manager, project["id"], "researcher@example.com", "researcher")
    return _Team(manager_client, manager, researcher_client, researcher, project)


def code(response):
    return response.status_code, response.json()["error"]["code"]


async def test_a_manager_raises_the_limit_and_who_asked_is_told(harness: Harness) -> None:
    async with harness.client() as manager, harness.client() as researcher:
        team = await _team(harness, manager, researcher)
        assert (await team.ask("Two designs left")).status_code == 201
        (item,) = await team.waiting()
        assert item["data"]["step"] == "decide"
        assert await team.waiting(researcher) == []
        (request,) = await team.requests()
        assert (request["status"], request["message"]) == ("open", "Two designs left")

        # only a manager answers, and only with a limit that is higher
        refused = await team.decide(
            request, researcher, team.asks, decision="approve", token_limit=900_000_000
        )
        assert refused.status_code == 403, refused.text
        assert code(await team.decide(request, decision="approve", token_limit=120_000_000)) == (
            422, "LIMIT_NOT_RAISED"
        )  # fmt: skip
        raised = await team.decide(request, decision="approve", token_limit=150_000_000)
        assert raised.status_code == 200, raised.text
        assert (await team.settings())["sections"]["spending"]["token_limit"] == 150_000_000
        assert await team.told() == ["approved: the limit is now 150,000,000 tokens a month"]
        assert await team.waiting() == []
        (mine,) = await team.requests(researcher)
        assert (mine["status"], mine["token_limit"]) == ("approved", 150_000_000)
        assert code(await team.decide(request, decision="reject", reason="Late")) == (
            409, "NOT_WAITING"
        )  # fmt: skip
        # what was granted can run out again
        assert (await team.ask()).status_code == 201


async def test_a_manager_turns_a_request_down_with_a_reason(harness: Harness) -> None:
    async with harness.client() as manager, harness.client() as researcher:
        team = await _team(harness, manager, researcher)
        await team.ask()
        (request,) = await team.requests()
        assert code(await team.decide(request, decision="reject")) == (422, "REASON_REQUIRED")
        done = await team.decide(request, decision="reject", reason="Wait for January")
        assert done.status_code == 200, done.text
        assert await team.told() == ["rejected: Wait for January"]
        assert await team.waiting() == []
        assert code(await team.ask()) == (429, "ALREADY_ASKED")


async def test_raising_the_limit_in_the_settings_answers_what_waits(harness: Harness) -> None:
    async with harness.client() as manager, harness.client() as researcher:
        team = await _team(harness, manager, researcher)
        await team.ask()
        await team.save(token_limit=110_000_000, warn_at="75")
        assert len(await team.waiting()) == 1  # lower: nobody got more
        await team.save(token_limit=200_000_000)
        assert await team.told() == ["approved: the limit is now 200,000,000 tokens a month"]
        await team.ask()
        await team.save(capped=False)
        assert (await team.told())[0] == "approved: the project has no monthly limit now"
        assert await team.waiting() == []


async def test_a_request_ends_with_its_month(harness: Harness) -> None:
    async with harness.client() as manager, harness.client() as researcher:
        team = await _team(harness, manager, researcher)
        await team.ask("In December")
        now = datetime.now(UTC)
        async with harness.factory() as db:
            await db.execute(
                update(TokenRequestRecord).values(
                    created_at=now - timedelta(days=9),
                    asked_at=now - timedelta(days=9),
                    expires_at=now - timedelta(days=1),
                )
            )
            await db.commit()
        assert await team.waiting() == [] and await team.requests() == []
        assert (await team.ask("In January")).status_code == 201
        (request,) = await team.requests()
        assert request["message"] == "In January"
        assert datetime.fromisoformat(request["created_at"]) >= now
