import pytest
from httpx import AsyncClient
from sqlalchemy import select

from management.access.pdp import POLICY_VERSION
from management.audit.models import AuditEvent
from management.identity.bootstrap_admin import bootstrap_admin
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import (
    PROJECTS,
    add_member,
    code,
    create_project,
)


async def save(client: AsyncClient, session: dict, project_id: str, section: str, **values):
    url = f"{PROJECTS}/{project_id}/settings"
    version = (await client.get(url)).json()["data"]["version"]
    response = await client.patch(
        f"{url}/{section}",
        json={"version": version, "values": values},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert response.status_code == 200, response.text


async def invite(client: AsyncClient, session: dict, project_id: str, email: str, role: str):
    return await client.post(
        f"{PROJECTS}/{project_id}/members",
        json={"email": email, "role": role},
        headers=mutation_headers(session["csrf_token"]),
    )


async def context(client: AsyncClient, project_id: str):
    return await client.get(f"{PROJECTS}/{project_id}/access-context")


@pytest.mark.asyncio
async def test_inviters_setting_decides_who_may_invite(harness: Harness) -> None:
    async with (
        harness.client() as pm,
        harness.client() as researcher,
        harness.client() as reviewer,
        harness.client() as outsider,
        harness.client() as admin,
        harness.client() as anonymous,
    ):
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        await login(harness, admin, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        res = await login(harness, researcher, uid="res", email="res@example.com")
        rev = await login(harness, reviewer, uid="rev", email="rev@example.com")
        out = await login(harness, outsider, uid="out", email="out@example.com")
        for uid in ("a", "b", "c", "d"):
            async with harness.client() as other:
                await login(harness, other, uid=uid, email=f"{uid}@example.com")
        project = await create_project(pm, manager)
        pid = project["id"]
        await add_member(pm, manager, pid, "res@example.com", "researcher")
        await add_member(pm, manager, pid, "rev@example.com", "reviewer")
        candidates = f"{PROJECTS}/{pid}/invite-candidates"

        # Managers only (the default).
        assert code(await invite(researcher, res, pid, "a@example.com", "researcher")) == (
            403,
            "INVITE_NOT_ALLOWED",
        )
        assert code(await researcher.get(candidates)) == (403, "INVITE_NOT_ALLOWED")
        assert (await context(researcher, pid)).json()["data"] == {
            "settings_version": 0,
            "permissions": {
                "can_invite": False,
                "can_view_invite_candidates": False,
                "can_manage_members": False,
                "can_manage_settings": False,
                "can_read_raw_datasets": True,
            },
            "invitation": None,
        }

        await save(pm, manager, pid, "access", inviters="researchers")

        assert (await researcher.get(candidates)).status_code == 200
        sent = await invite(researcher, res, pid, "a@example.com", "researcher")
        assert sent.status_code == 201, sent.text
        # The Reviewer role is retired: nobody gives it out, by invitation or by a role change.
        assert (await invite(pm, manager, pid, "b@example.com", "reviewer")).status_code == 422
        changed = await pm.put(
            f"{PROJECTS}/{pid}/members/{sent.json()['data']['id']}",
            json={"role": "reviewer"},
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert changed.status_code == 422
        assert code(await invite(researcher, res, pid, "c@example.com", "project_manager")) == (
            403,
            "INVITE_NOT_ALLOWED",
        )
        researcher_context = (await context(researcher, pid)).json()["data"]
        assert researcher_context["permissions"]["can_invite"] is True
        assert researcher_context["permissions"]["can_manage_members"] is False
        assert researcher_context["invitation"]["default_role"] == "researcher"
        assert researcher_context["invitation"]["allowed_roles"] == ["researcher"]
        manager_context = (await context(pm, pid)).json()["data"]
        assert manager_context["invitation"]["allowed_roles"] == [
            "project_manager",
            "researcher",
        ]

        # Inviting is all a Researcher gains: settings, roles and removals stay with the PM.
        headers = mutation_headers(res["csrf_token"])
        assert code(await researcher.get(f"{PROJECTS}/{pid}/settings")) == (403, "ROLE_REQUIRED")
        assert code(
            await researcher.put(
                f"{PROJECTS}/{pid}/members/{sent.json()['data']['id']}",
                json={"role": "researcher"},
                headers=headers,
            )
        ) == (403, "ROLE_REQUIRED")
        assert code(
            await researcher.delete(
                f"{PROJECTS}/{pid}/members/{sent.json()['data']['id']}", headers=headers
            )
        ) == (403, "ROLE_REQUIRED")

        # Reviewers and outsiders never invite.
        assert code(await invite(reviewer, rev, pid, "d@example.com", "researcher")) == (
            403,
            "INVITE_NOT_ALLOWED",
        )
        assert code(await reviewer.get(candidates)) == (403, "INVITE_NOT_ALLOWED")
        assert code(await invite(outsider, out, pid, "d@example.com", "researcher")) == (
            404,
            "NOT_FOUND",
        )
        assert code(await context(outsider, pid)) == (404, "NOT_FOUND")

        # Someone signed out, outside the project or only invited to it sees no candidate,
        # a Platform Admin included.
        assert (await anonymous.get(candidates)).status_code == 401
        assert code(await outsider.get(candidates)) == (404, "NOT_FOUND")
        assert code(await admin.get(candidates)) == (404, "NOT_FOUND")
        invited = await invite(pm, manager, pid, "out@example.com", "project_manager")
        assert invited.status_code == 201, invited.text
        assert code(await outsider.get(candidates)) == (404, "NOT_FOUND")

        # The setting saved back to managers applies to the very next request.
        await save(pm, manager, pid, "access", inviters="managers")
        assert code(await invite(researcher, res, pid, "d@example.com", "researcher")) == (
            403,
            "INVITE_NOT_ALLOWED",
        )

        # Archived: nobody may invite, and the context says so.
        archived = await pm.post(
            f"{PROJECTS}/{pid}/archive", headers=mutation_headers(manager["csrf_token"])
        )
        assert archived.status_code == 200
        permissions = (await context(pm, pid)).json()["data"]["permissions"]
        assert permissions["can_invite"] is False
        assert permissions["can_manage_settings"] is False
        assert code(await pm.get(candidates)) == (409, "PROJECT_ARCHIVED")


@pytest.mark.asyncio
async def test_a_platform_admin_outside_a_project_is_refused_and_the_refusal_is_audited(
    harness: Harness,
) -> None:
    async with harness.client() as pm, harness.client() as admin:
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        await login(harness, admin, uid="pa", email="pa@example.com")
        await bootstrap_admin(
            "pa@example.com", settings=harness.settings, session_factory=harness.factory
        )
        pid = (await create_project(pm, manager))["id"]

        assert (await pm.get(f"{PROJECTS}/{pid}")).status_code == 200  # a member reads it
        assert code(await admin.get(f"{PROJECTS}/{pid}")) == (404, "NOT_FOUND")
        assert pid not in [item["id"] for item in (await admin.get(PROJECTS)).json()["data"]]

    async with harness.factory() as db:
        denied = (
            await db.scalars(select(AuditEvent).where(AuditEvent.action == "access.denied"))
        ).all()
    assert [(row.resource_id, row.outcome, row.error_code, row.project_id) for row in denied] == [
        (pid, "denied", "NOT_FOUND", None)
    ]
    assert denied[0].policy_version == POLICY_VERSION
