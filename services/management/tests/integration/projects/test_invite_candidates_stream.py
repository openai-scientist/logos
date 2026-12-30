import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.notifications import open_stream
from tests.helpers.projects import PROJECTS, add_member, create_project


async def snapshot(stream):
    return await stream.snapshot("invite-candidates")


@pytest.mark.asyncio
async def test_stream_excludes_admins_and_updates_after_platform_role_changes(harness: Harness):
    async with harness.client() as pm, harness.client() as admin, harness.client() as user:
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        administrator = await login(harness, admin, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        candidate = await login(harness, user, uid="candidate", email="candidate@example.com")
        project = await create_project(pm, manager)
        search = "?q=Candidate@example.com"
        url = f"{PROJECTS}/{project['id']}/invite-candidates{search}"
        stream_url = f"{PROJECTS}/{project['id']}/invite-candidates/stream{search}"
        async with open_stream(harness, pm, stream_url) as (_, stream):
            initial = await snapshot(stream)
            assert [item["email"] for item in initial["data"]] == ["candidate@example.com"]
            assert initial["meta"]["pagination"]["total"] == 1
            for role, total in (("platform_admin", 0), ("user", 1)):
                changed = await admin.put(
                    f"/api/v1/users/{candidate['user']['id']}/platform-role",
                    json={"role": role},
                    headers=mutation_headers(administrator["csrf_token"]),
                )
                assert changed.status_code == 200, changed.text
                current = await snapshot(stream)
                assert current["meta"]["pagination"]["total"] == total
                assert current["data"] == (await pm.get(url)).json()["data"]


@pytest.mark.asyncio
async def test_only_people_already_worked_with_are_listed_without_their_email(harness: Harness):
    async with harness.client() as pm, harness.client() as one, harness.client() as two:
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        await login(harness, one, uid="known", email="known@example.com")
        await login(harness, two, uid="stranger", email="stranger@example.com")
        earlier = await create_project(pm, manager)
        await add_member(pm, manager, earlier["id"], "known@example.com", "researcher")
        project = await create_project(pm, manager, name="Study B")
        url = f"{PROJECTS}/{project['id']}/invite-candidates"

        async def found(q: str | None = None) -> list[str]:
            response = await pm.get(url, params={"q": q} if q else {})
            assert response.status_code == 200, response.text
            return [item["email"] for item in response.json()["data"]]

        assert await found() == ["known@example.com"]
        assert await found("know") == ["known@example.com"]
        assert await found("stranger") == []
        assert await found("stranger@example") == []
        assert await found("Stranger@Example.com") == ["stranger@example.com"]
