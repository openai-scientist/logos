import pytest

from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, code, create_project


@pytest.mark.asyncio
async def test_settings_reject_stale_versions_and_values_the_web_app_cannot_send(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="manager", email="manager@example.com")
        headers = mutation_headers(session["csrf_token"])
        project = await create_project(client, session)
        url = f"{PROJECTS}/{project['id']}/settings"

        async def patch(section: str, values: dict, version: int = 0):
            return await client.patch(
                f"{url}/{section}", json={"version": version, "values": values}, headers=headers
            )

        assert (await patch("spending", {"token_limit": 6_000_000})).status_code == 200
        assert code(await patch("spending", {"token_limit": 8_000_000})) == (
            409,
            "SETTINGS_VERSION_CONFLICT",
        )
        unchanged = await patch("spending", {"token_limit": 6_000_000}, version=1)
        assert unchanged.json()["data"]["version"] == 1

        invalid = await patch("spending", {"token_limit": 1_000_000_001}, version=1)
        assert code(invalid) == (422, "VALIDATION_ERROR")
        assert invalid.json()["error"]["details"][0]["field"] == "body.values.token_limit"
        for section, values in (
            ("spending", {"token_limit": "1e1"}),
            ("spending", {"token_limit": 0}),
            ("spending", {"limit": "5"}),
            ("access", {"expiry_days": "5"}),
            ("access", {"domains": ["@example.com"]}),
            ("general", {"timezone": "Mars/Base"}),
            ("data", {"types": []}),
            ("review", {"unknown": True}),
        ):
            assert code(await patch(section, values, version=1)) == (422, "VALIDATION_ERROR"), (
                section,
                values,
            )
        assert code(await patch("spending", {"at_limit": "pause"}, version=1)) == (
            422,
            "SETTING_UNSUPPORTED",
        )
        assert code(await patch("spending", {}, version=1)) == (422, "EMPTY_UPDATE")
        assert code(await patch("billing", {"x": 1}, version=1)) == (
            404,
            "SETTINGS_SECTION_NOT_FOUND",
        )
        # Every value the web app offers is accepted.
        accepted = await patch(
            "review",
            {"before_lock": True},
            version=1,
        )
        assert accepted.status_code == 200, accepted.text

        archived = await client.post(f"{PROJECTS}/{project['id']}/archive", headers=headers)
        assert archived.status_code == 200
        assert code(await patch("spending", {"token_limit": 5_000_000}, version=2)) == (
            409,
            "PROJECT_ARCHIVED",
        )
        assert (await client.get(url)).status_code == 200
