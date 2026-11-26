
import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.notifications import open_stream
from tests.helpers.projects import PROJECTS, create_project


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
        url = f"{PROJECTS}/{project['id']}/invite-candidates"
        async with open_stream(harness, pm, f"{url}/stream") as (_, stream):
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
