import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from management.identity.models import DEFAULT_TENANT_ID
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers

USERS = "/api/v1/users"
AUTH = "/api/v1/auth"


async def _admin(harness: Harness, client) -> dict[str, str]:
    session = await login(harness, client, uid="pa", email="pa@example.com")
    await bootstrap_admin(
        "pa@example.com", settings=harness.settings, session_factory=harness.factory
    )
    return mutation_headers(session["csrf_token"])


@pytest.mark.asyncio
async def test_platform_role_is_granted_and_removed_by_name(harness: Harness) -> None:
    async with harness.client() as admin, harness.client() as member:
        headers = await _admin(harness, admin)
        session = await login(harness, member, uid="member", email="member@example.com")
        role_url = f"{USERS}/{session['user']['id']}/platform-role"
        own_role_url = f"{USERS}/{(await admin.get(f'{AUTH}/me')).json()['data']['user']['id']}"

        forbidden = await member.get(USERS)
        granted = await admin.put(role_url, json={"role": "platform_admin"}, headers=headers)
        # The operator role manages no users; the tenant's Tenant Admin role does.
        operator_only = await member.get(USERS)
        named = await admin.put(
            f"/api/v1/tenants/{DEFAULT_TENANT_ID}/members/{session['user']['id']}/role",
            json={"role": "admin"},
            headers=headers,
        )
        allowed = await member.get(USERS)
        removed = await admin.put(role_url, json={"role": "user"}, headers=headers)
        null_role = await admin.put(role_url, json={"role": None}, headers=headers)
        last_admin = await admin.put(
            f"{own_role_url}/platform-role", json={"role": "user"}, headers=headers
        )

    assert forbidden.status_code == 403
    assert granted.json()["data"]["platform_role"] == "platform_admin"
    assert operator_only.status_code == 403
    assert named.status_code == 200, named.text
    assert allowed.status_code == 200
    assert removed.json()["data"]["platform_role"] == "user"
    assert null_role.status_code == 422
    assert last_admin.status_code == 409
    assert last_admin.json()["error"]["code"] == "LAST_PLATFORM_ADMIN"
