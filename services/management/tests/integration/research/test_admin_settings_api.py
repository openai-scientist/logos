from management.projects.token_ceiling import default_ceiling
from management.research.platform_settings import PlatformSettings, load_platform_settings
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.monitoring import login_admin

PLATFORM = "/api/v1/admin/settings"


async def test_only_an_admin_reads_and_saves_the_platform_settings(harness: Harness):
    async with harness.client() as client, harness.client() as member:
        admin = await login_admin(harness, client)
        await login(harness, member, uid="member", email="member@example.com")
        assert (await member.get(PLATFORM)).status_code == 403

        headers = mutation_headers(admin["csrf_token"])
        defaults = (await client.get(PLATFORM)).json()["data"]
        assert defaults == PlatformSettings().model_dump(mode="json")
        changed = {
            **defaults,
            "credits_per_million_tokens": 5,
            "project_token_ceiling": 200_000_000,
            "usd_per_million_tokens": 2.5,
        }
        put = await client.put(PLATFORM, json=changed, headers=headers)
        assert put.status_code == 200, put.text
        assert (await client.get(PLATFORM)).json()["data"] == changed
        async with harness.factory() as db:
            assert (await load_platform_settings(db)).credits_per_million_tokens == 5
            assert await default_ceiling(db) == 200_000_000

        # a setting a past release removed is accepted and ignored; any other unknown key is refused
        old = await client.put(PLATFORM, json={**changed, "max_iterations": 5}, headers=headers)
        assert old.status_code == 200 and old.json()["data"] == changed
        unknown = await client.put(PLATFORM, json={**changed, "no_such_key": 1}, headers=headers)
        assert unknown.status_code == 422
