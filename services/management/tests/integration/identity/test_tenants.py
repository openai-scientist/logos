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


async def test_a_tenant_admin_manages_only_their_tenant_and_the_operator_only_names_the_first(
    harness: Harness,
) -> None:
    from sqlalchemy import select

    from management.audit.models import AuditEvent
    from management.db.outbox import DomainEvent
    from management.identity.models import TenantMembership

    async with (
        harness.client() as admin_client,
        harness.client() as carol_client,
        harness.client() as dave_client,
        harness.client() as pm_client,
    ):
        admin = await login_admin(harness, admin_client)
        carol = await login(harness, carol_client, uid="carol", email="carol@example.com")
        await login(harness, dave_client, uid="dave", email="dave@example.com")
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        await create_project(pm_client, pm)
        admin_headers = mutation_headers(admin["csrf_token"])
        carol_headers = mutation_headers(carol["csrf_token"])
        acme = (
            await admin_client.post(TENANTS, json={"name": "Acme"}, headers=admin_headers)
        ).json()["data"]["id"]
        members = f"/api/v1/tenants/{acme}/members"

        named = await admin_client.post(
            members, json={"email": "carol@example.com", "role": "admin"}, headers=admin_headers
        )
        assert named.status_code == 201, named.text
        again = await admin_client.post(
            members, json={"email": "dave@example.com", "role": "admin"}, headers=admin_headers
        )
        assert code(again) == (403, "ROLE_REQUIRED")  # Acme has its Tenant Admin now
        # A Tenant Admin cannot pull an account of another tenant in, and cannot tell it exists.
        pulled = await carol_client.post(
            members, json={"email": "dave@example.com"}, headers=carol_headers
        )
        assert code(pulled) == (404, "NOT_FOUND")
        created = await carol_client.post(
            "/api/v1/users", json={"email": "erin@example.com"}, headers=carol_headers
        )
        assert created.status_code == 201, created.text
        erin_id = created.json()["data"]["id"]

        listed = (await carol_client.get("/api/v1/users")).json()["data"]
        assert sorted(u["email"] for u in listed) == ["carol@example.com", "erin@example.com"]
        roles = (await carol_client.get(members)).json()["data"]
        assert [(m["email"], m["role"]) for m in roles] == [
            ("carol@example.com", "admin"),
            ("erin@example.com", "member"),
        ]
        rename = {"display_name": "Renamed"}
        outside = await carol_client.patch(
            f"/api/v1/users/{pm['user']['id']}", json=rename, headers=carol_headers
        )
        assert code(outside) == (404, "NOT_FOUND")
        inside = await carol_client.patch(
            f"/api/v1/users/{erin_id}", json=rename, headers=carol_headers
        )
        assert inside.status_code == 200, inside.text
        last = await carol_client.put(
            f"{members}/{carol['user']['id']}/role", json={"role": "member"}, headers=carol_headers
        )
        assert code(last) == (409, "CONFLICT")  # the tenant keeps a Tenant Admin
        default_users = (await admin_client.get("/api/v1/users")).json()["data"]
        assert "carol@example.com" not in [u["email"] for u in default_users]

    async with harness.factory() as db:
        row = await db.scalar(
            select(TenantMembership).where(TenantMembership.user_id == UUID(carol["user"]["id"]))
        )
        events = (
            await db.scalars(
                select(DomainEvent.aggregate_id).where(DomainEvent.type == "MembershipChanged")
            )
        ).all()
        audit = await db.scalar(
            select(AuditEvent.actor_user_id).where(
                AuditEvent.action == "tenant_member.added", AuditEvent.resource_id == str(row.id)
            )
        )
    assert (str(row.tenant_id), row.role, str(row.granted_by_user_id)) == (
        acme,
        "admin",
        admin["user"]["id"],
    )
    assert str(row.id) in events
    assert str(audit) == admin["user"]["id"]
