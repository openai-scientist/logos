import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import MISSING, PROJECTS, add_member, code, create_project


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

        assert (await patch("runs", {"token_budget": 6_000_000})).status_code == 200
        assert code(await patch("runs", {"token_budget": 8_000_000})) == (
            409,
            "SETTINGS_VERSION_CONFLICT",
        )
        unchanged = await patch("runs", {"token_budget": 6_000_000}, version=1)
        assert unchanged.json()["data"]["version"] == 1

        invalid = await patch("runs", {"token_budget": 60_000_001}, version=1)
        assert code(invalid) == (422, "VALIDATION_ERROR")
        assert invalid.json()["error"]["details"][0]["field"] == "body.values.token_budget"
        for section, values in (
            ("runs", {"token_budget": "1e1"}),
            ("runs", {"token_budget": 0}),
            ("runs", {"token_budget": "5"}),
            ("runs", {"budget": "5"}),
            ("spending", {"token_limit": "5"}),
            ("spending", {"token_limit": 0}),
            ("spending", {"limit": "5"}),
            ("access", {"expiry_days": "5"}),
            ("access", {"domains": ["@example.com"]}),
            ("general", {"timezone": "Mars/Base"}),
            ("models", {"fallback": "default"}),
            ("literature", {"arxiv": False, "semantic": False, "openalex": False}),
            ("literature", {"per_round": "500"}),
            ("data", {"types": []}),
            ("spending", {"billing_email": "not-an-email"}),
            ("review", {"unknown": True}),
        ):
            assert code(await patch(section, values, version=1)) == (422, "VALIDATION_ERROR"), (
                section,
                values,
            )
        assert code(await patch("general", {"visibility": "organization"}, version=1)) == (
            422,
            "SETTING_UNSUPPORTED",
        )
        assert code(await patch("runs", {}, version=1)) == (422, "EMPTY_UPDATE")
        assert code(await patch("billing", {"x": 1}, version=1)) == (
            404,
            "SETTINGS_SECTION_NOT_FOUND",
        )
        # Every value the web app offers is accepted.
        accepted = await patch(
            "models",
            {"stage": "gemini-2-5-pro", "fallback": "claude-haiku-5-5", "style": "exploratory"},
            version=1,
        )
        assert accepted.status_code == 200, accepted.text

        archived = await client.post(f"{PROJECTS}/{project['id']}/archive", headers=headers)
        assert archived.status_code == 200
        assert code(await patch("runs", {"retry": False}, version=2)) == (409, "PROJECT_ARCHIVED")
        assert (await client.get(url)).status_code == 200


@pytest.mark.asyncio
async def test_settings_follow_the_project_manager_permissions(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
        harness.client() as outsider_client,
        harness.client() as admin_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        reviewer = await login(
            harness, reviewer_client, uid="reviewer", email="reviewer@example.com"
        )
        outsider = await login(
            harness, outsider_client, uid="outsider", email="outsider@example.com"
        )
        admin = await login(harness, admin_client, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        project = await create_project(manager_client, manager)
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        await add_member(manager_client, manager, project["id"], "reviewer@example.com", "reviewer")
        url = f"{PROJECTS}/{project['id']}/settings"
        body = {"version": 0, "values": {"retry": False}}

        for client, session in ((researcher_client, researcher), (reviewer_client, reviewer)):
            assert code(await client.get(url)) == (403, "ROLE_REQUIRED")
            denied = await client.patch(
                f"{url}/runs", json=body, headers=mutation_headers(session["csrf_token"])
            )
            assert code(denied) == (403, "ROLE_REQUIRED")
        assert code(await outsider_client.get(url)) == (404, "NOT_FOUND")
        hidden = await outsider_client.patch(
            f"{url}/runs", json=body, headers=mutation_headers(outsider["csrf_token"])
        )
        assert code(hidden) == (404, "NOT_FOUND")

        assert code(await admin_client.get(url)) == (404, "NOT_FOUND")
        by_admin = await admin_client.patch(
            f"{url}/runs", json=body, headers=mutation_headers(admin["csrf_token"])
        )
        assert code(by_admin) == (404, "NOT_FOUND")
        saved = await manager_client.patch(
            f"{url}/runs", json=body, headers=mutation_headers(manager["csrf_token"])
        )
        assert saved.status_code == 200, saved.text

        # The project's audit log names the person who acted.
        audit = await manager_client.get("/api/v1/audit", params={"project_id": project["id"]})
        names = {item["action"]: item["actor_display_name"] for item in audit.json()["data"]}
        assert names["project.settings_updated"] == "Manager"
        assert names["project.created"] == "Manager"


@pytest.mark.asyncio
async def test_a_rollback_publishes_a_new_version_and_every_version_stays_readable(
    harness: Harness,
) -> None:
    from sqlalchemy import select

    from management.authority.models import ApprovalPolicy

    async with harness.client() as client:
        session = await login(harness, client, uid="manager", email="manager@example.com")
        headers = mutation_headers(session["csrf_token"])
        project = await create_project(client, session)
        url = f"{PROJECTS}/{project['id']}/settings"
        budgets = [6_000_000, 7_000_000, 8_000_000, 9_000_000, 10_000_000]
        for version, budget in enumerate(budgets):
            saved = await client.patch(
                f"{url}/runs", json={"version": version, "values": {"token_budget": budget}},
                headers=headers,
            )  # fmt: skip
            assert saved.status_code == 200, saved.text
        on = await client.patch(
            f"{url}/review", json={"version": 5, "values": {"before_lock": True}}, headers=headers
        )
        assert on.json()["data"]["version"] == 6

        stale = await client.post(
            f"{url}/rollback", json={"version": 5, "to_version": 3}, headers=headers
        )
        assert code(stale) == (409, "SETTINGS_VERSION_CONFLICT")
        rolled = await client.post(
            f"{url}/rollback", json={"version": 6, "to_version": 3}, headers=headers
        )
        assert rolled.status_code == 200, rolled.text
        data = rolled.json()["data"]
        assert (data["version"], data["sections"]["runs"]["token_budget"]) == (7, 8_000_000)
        assert data["sections"]["review"]["before_lock"] is False
        listed = (await client.get(f"{url}/versions")).json()["data"]
        assert [v["version"] for v in listed] == [7, 6, 5, 4, 3, 2, 1]
        for version, budget in ((3, 8_000_000), (5, 10_000_000)):
            past = (await client.get(f"{url}/versions/{version}")).json()["data"]
            assert past["sections"]["runs"]["token_budget"] == budget
        changes = (await client.get(f"{url}/compare?from=6&to=7")).json()["data"]
        assert {(c["section"], c["field"], c["from"], c["to"]) for c in changes} == {
            ("runs", "token_budget", 10_000_000, 8_000_000),
            ("review", "before_lock", True, False),
        }

    async with harness.factory() as db:  # the rollback pushed the policy it changed
        policies = (
            await db.scalars(select(ApprovalPolicy.policy_version).order_by(ApprovalPolicy.version))
        ).all()
    assert policies == ["project-v6", "project-v7"]


@pytest.mark.asyncio
async def test_every_member_reads_the_platform_limits_and_nobody_else_does(
    harness: Harness,
) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
        harness.client() as outsider_client,
        harness.client() as admin_client,
        harness.client() as anonymous_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        await login(harness, researcher_client, uid="researcher", email="researcher@example.com")
        await login(harness, reviewer_client, uid="reviewer", email="reviewer@example.com")
        await login(harness, outsider_client, uid="outsider", email="outsider@example.com")
        admin = await login(harness, admin_client, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        project = await create_project(manager_client, manager)
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        await add_member(manager_client, manager, project["id"], "reviewer@example.com", "reviewer")
        url = f"{PROJECTS}/{project['id']}/platform-limits"

        # On the defaults: version 0, and only the four limits a project's people need.
        defaults = {
            "version": 0,
            "run_default_token_budget": 30_000_000,
            "run_max_token_budget": 60_000_000,
            "max_active_runs_per_user": 2,
            "user_monthly_token_limit": 120_000_000,
        }
        for client in (manager_client, researcher_client, reviewer_client):
            seen = await client.get(url)
            assert seen.status_code == 200, seen.text
            assert seen.json()["data"] == defaults

        # Not a member: the project is not there. A Platform Admin who is not a member is outside.
        assert code(await outsider_client.get(url)) == (404, "NOT_FOUND")
        assert code(await admin_client.get(url)) == (404, "NOT_FOUND")
        assert (await anonymous_client.get(url)).status_code == 401
        assert code(await manager_client.get(f"{PROJECTS}/{MISSING}/platform-limits")) == (
            404,
            "NOT_FOUND",
        )

        # The values follow a change of the Platform settings, with the version that holds them.
        changed = {
            **(await admin_client.get("/api/v1/admin/settings")).json()["data"],
            "run_default_token_budget": 10_000_000,
            "run_max_token_budget": 20_000_000,
            "max_active_runs_per_user": 4,
            "user_monthly_token_limit": 50_000_000,
            "platform_monthly_token_limit": 900_000_000,
            "max_active_runs_total": 99,
        }
        saved = await admin_client.put(
            "/api/v1/admin/settings", json=changed, headers=mutation_headers(admin["csrf_token"])
        )
        assert saved.status_code == 200, saved.text
        for client in (manager_client, reviewer_client):
            data = (await client.get(url)).json()["data"]
            assert data == {
                "version": 1,
                "run_default_token_budget": 10_000_000,
                "run_max_token_budget": 20_000_000,
                "max_active_runs_per_user": 4,
                "user_monthly_token_limit": 50_000_000,
            }
            # The Platform's own totals and operating settings are not part of the answer.
            assert not {"platform_monthly_token_limit", "max_active_runs_total"} & data.keys()
