import pytest
from sqlalchemy import select

from management.access.pdp import POLICY_VERSION
from management.audit.models import AuditEvent
from management.identity.bootstrap_admin import bootstrap_admin
from tests.helpers.datasets import save
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import (
    PROJECTS,
    add_member,
    code,
    create_project,
)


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


@pytest.mark.asyncio
async def test_the_inviters_setting_decides_who_may_invite(harness: Harness) -> None:
    async with (
        harness.client() as pm,
        harness.client() as researcher,
        harness.client() as reviewer,
        harness.client() as outsider,
        harness.client() as guest,
    ):
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        res = await login(harness, researcher, uid="res", email="res@example.com")
        rev = await login(harness, reviewer, uid="rev", email="rev@example.com")
        out = await login(harness, outsider, uid="out", email="out@example.com")
        await login(harness, guest, uid="guest", email="guest@example.com")
        pid = (await create_project(pm, manager))["id"]
        await add_member(pm, manager, pid, "res@example.com", "researcher")
        await add_member(pm, manager, pid, "rev@example.com", "reviewer")

        async def invite(client, session, role):
            return await client.post(
                f"{PROJECTS}/{pid}/members",
                json={"email": "guest@example.com", "role": role},
                headers=mutation_headers(session["csrf_token"]),
            )

        refused = (403, "INVITE_NOT_ALLOWED")
        assert code(await invite(researcher, res, "reviewer")) == refused  # managers only at first
        await save(pm, manager, pid, "access", inviters="researchers")
        assert code(await invite(reviewer, rev, "reviewer")) == refused
        assert code(await invite(outsider, out, "reviewer")) == (404, "NOT_FOUND")
        # nobody hands out more than they hold
        assert code(await invite(researcher, res, "project_manager")) == refused
        assert (await invite(researcher, res, "reviewer")).status_code == 201
        # saved back, it holds for the very next request
        await save(pm, manager, pid, "access", inviters="managers")
        assert code(await invite(researcher, res, "reviewer")) == refused
