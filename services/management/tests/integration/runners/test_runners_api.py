from uuid import uuid4

import pytest
from sqlalchemy import select

from management.core.security import token_digest
from management.runners.models import Runner
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code, create_project
from tests.helpers.runners import CLAIM, bearer, create_runner


@pytest.mark.asyncio
async def test_a_runner_is_created_listed_and_revoked_and_its_token_is_shown_once(
    harness: Harness,
) -> None:
    harness.app.state.settings.job_long_poll_seconds = 0
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/runners"

        created = await create_runner(client, session, project["id"])
        assert created.status_code == 201, created.text
        runner = created.json()["data"]
        token = runner["token"]
        assert runner["name"] == "laptop" and len(token) >= 40

        async with harness.factory() as db:
            row = await db.scalar(select(Runner))
        assert row.token_digest == token_digest(token) and token not in row.token_digest

        listed = (await client.get(base)).json()["data"]
        assert len(listed) == 1
        assert "token" not in listed[0] and token not in str(listed)
        assert (listed[0]["online"], listed[0]["revoked"], listed[0]["last_seen_at"]) == (
            False,
            False,
            None,
        )

        # A call with the token marks the runner as seen, which makes it online.
        assert (await client.post(CLAIM, headers=bearer(token))).status_code == 204
        listed = (await client.get(base)).json()["data"]
        assert listed[0]["online"] is True and listed[0]["last_seen_at"] is not None

        revoked = await client.delete(
            f"{base}/{runner['id']}", headers=mutation_headers(session["csrf_token"])
        )
        assert revoked.status_code == 204
        again = await client.delete(
            f"{base}/{runner['id']}", headers=mutation_headers(session["csrf_token"])
        )
        assert again.status_code == 204
        listed = (await client.get(base)).json()["data"]
        assert (listed[0]["revoked"], listed[0]["online"]) == (True, False)
        refused = await client.post(CLAIM, headers=bearer(token))
        assert refused.status_code == 401 and refused.json()["code"] == "SERVICE_KEY_INVALID"

        audit = await client.get("/api/v1/audit", params={"project_id": project["id"]})
        actions = {item["action"] for item in audit.json()["data"]}
        assert {"runner.created", "runner.revoked"} <= actions


@pytest.mark.asyncio
async def test_runner_routes_follow_the_project_roles(harness: Harness) -> None:
    async with (
        harness.client() as pm,
        harness.client() as researcher,
        harness.client() as reviewer,
        harness.client() as outsider,
    ):
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        res = await login(harness, researcher, uid="res", email="res@example.com")
        rev = await login(harness, reviewer, uid="rev", email="rev@example.com")
        out = await login(harness, outsider, uid="out", email="out@example.com")
        project = await create_project(pm, manager)
        pid = project["id"]
        await add_member(pm, manager, pid, "res@example.com", "researcher")
        await add_member(pm, manager, pid, "rev@example.com", "reviewer")
        base = f"{PROJECTS}/{pid}/runners"

        made = await create_runner(researcher, res, pid, "res laptop")
        assert made.status_code == 201, made.text
        runner_id = made.json()["data"]["id"]

        assert code(await create_runner(reviewer, rev, pid)) == (403, "ROLE_REQUIRED")
        revoke = await reviewer.delete(
            f"{base}/{runner_id}", headers=mutation_headers(rev["csrf_token"])
        )
        assert code(revoke) == (403, "ROLE_REQUIRED")
        assert len((await reviewer.get(base)).json()["data"]) == 1

        assert (await create_runner(outsider, out, pid)).status_code == 404
        assert (await outsider.get(base)).status_code == 404


@pytest.mark.asyncio
async def test_revoking_an_unknown_runner_answers_runner_not_found(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        other = await create_project(client, session, name="Study B")
        made = await create_runner(client, session, other["id"])
        headers = mutation_headers(session["csrf_token"])
        for runner_id in (uuid4(), made.json()["data"]["id"]):
            response = await client.delete(
                f"{PROJECTS}/{project['id']}/runners/{runner_id}", headers=headers
            )
            assert code(response) == (404, "RUNNER_NOT_FOUND")
        assert (await client.post(CLAIM, headers=bearer("not-a-token"))).status_code == 401
