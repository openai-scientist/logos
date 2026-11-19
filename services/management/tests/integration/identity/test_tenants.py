from uuid import UUID

from sqlalchemy import update

from management.identity.models import User
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.monitoring import login_admin
from tests.helpers.projects import PROJECTS, add_member, code, create_project

TENANTS = "/api/v1/admin/tenants"


async def test_nothing_crosses_a_tenant_and_a_suspended_tenant_acts_on_no_project(
    harness: Harness,
) -> None:
    async with (
        harness.client() as admin_client,
        harness.client() as pm_client,
        harness.client() as other_client,
    ):
        admin = await login_admin(harness, admin_client)
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        other = await login(harness, other_client, uid="other", email="other@example.com")
        project = await create_project(pm_client, pm)
        await add_member(pm_client, pm, project["id"], "other@example.com", "researcher")
        url = f"{PROJECTS}/{project['id']}"
        assert (await other_client.get(url)).status_code == 200

        admin_headers = mutation_headers(admin["csrf_token"])
        created = await admin_client.post(TENANTS, json={"name": "Acme"}, headers=admin_headers)
        assert created.status_code == 201, created.text
        acme = created.json()["data"]["id"]
        async with harness.factory() as db:
            moved = update(User).where(User.id == UUID(other["user"]["id"]))
            await db.execute(moved.values(tenant_id=UUID(acme)))
            await db.commit()
        assert code(await other_client.get(url)) == (404, "NOT_FOUND")
        own = await create_project(other_client, other)
        own_url = f"{PROJECTS}/{own['id']}"
        assert (await other_client.get(own_url)).status_code == 200

        suspended = await admin_client.post(f"{TENANTS}/{acme}/suspend", headers=admin_headers)
        assert suspended.json()["data"]["state"] == "suspended"
        refused = await other_client.get(own_url)
        assert code(refused) == (403, "FORBIDDEN")
        assert refused.json()["error"]["reason"] == "M01.TENANT_SUSPENDED"
        await admin_client.post(f"{TENANTS}/{acme}/reactivate", headers=admin_headers)
        assert (await other_client.get(own_url)).status_code == 200

        revoked = await admin_client.post(
            f"{TENANTS}/{acme}/sessions/revoke", headers=admin_headers
        )
        assert revoked.json()["data"]["sessions"] >= 1
        assert (await other_client.get(own_url)).status_code == 401
        assert (await pm_client.get(url)).status_code == 200
