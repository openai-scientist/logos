
import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import (
    MISSING,
    PROJECTS,
    add_member,
    code,
    create_project,
    invite_member,
)


@pytest.mark.asyncio
async def test_only_project_managers_and_platform_admins_can_list_candidates(
    harness: Harness,
) -> None:
    async with (
        harness.client() as pm,
        harness.client() as researcher,
        harness.client() as reviewer,
        harness.client() as outsider,
        harness.client() as admin,
        harness.client() as anonymous,
    ):
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        await login(harness, researcher, uid="researcher", email="researcher@example.com")
        await login(harness, reviewer, uid="reviewer", email="reviewer@example.com")
        await login(harness, outsider, uid="outsider", email="outsider@example.com")
        await login(harness, admin, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        project = await create_project(pm, manager)
        url = f"{PROJECTS}/{project['id']}/invite-candidates"
        await add_member(pm, manager, project["id"], "researcher@example.com", "researcher")
        await add_member(pm, manager, project["id"], "reviewer@example.com", "reviewer")
        assert (await anonymous.get(url)).status_code == 401
        assert code(await researcher.get(url)) == (403, "INVITE_NOT_ALLOWED")
        assert code(await reviewer.get(url)) == (403, "INVITE_NOT_ALLOWED")
        assert code(await outsider.get(url)) == (404, "NOT_FOUND")
        assert (await pm.get(url)).status_code == 200
        assert (await admin.get(url)).status_code == 200
        assert code(await pm.get(f"{PROJECTS}/{MISSING}/invite-candidates")) == (404, "NOT_FOUND")
        await invite_member(pm, manager, project["id"], "outsider@example.com", "project_manager")
        assert code(await outsider.get(url)) == (404, "NOT_FOUND")
        archived = await pm.post(
            f"{PROJECTS}/{project['id']}/archive", headers=mutation_headers(manager["csrf_token"])
        )
        assert archived.status_code == 200
        assert code(await pm.get(url)) == (409, "PROJECT_ARCHIVED")
        assert code(await admin.get(url)) == (409, "PROJECT_ARCHIVED")
