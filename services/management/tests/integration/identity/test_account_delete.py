from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import JSON, String, Text, cast, func, select

from management.audit.models import AuditEvent
from management.db.base import Base
from management.identity.bootstrap_admin import bootstrap_admin
from management.identity.models import AuthSession, User
from management.projects.models import ProjectMembership
from management.runners.models import Runner
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import ORIGIN, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code, create_project
from tests.helpers.runners import CLAIM, bearer, create_runner

AUTH = "/api/v1/auth"
HUNTER = "hunter.lee@example.com"


async def rows_holding(harness: Harness, needle: str) -> list[str]:
    """The columns that hold `needle` in any text or JSON column, in any letter case."""
    found = []
    async with harness.factory() as db:
        for table in Base.metadata.sorted_tables:
            for column in table.columns:
                if not isinstance(column.type, String | Text | JSON):
                    continue
                hit = await db.scalar(
                    select(func.count())
                    .select_from(table)
                    .where(func.lower(cast(column, String)).like(f"%{needle.lower()}%"))
                )
                if hit:
                    found.append(f"{table.name}.{column.name}")
    return found


@pytest.mark.asyncio
async def test_an_account_is_refused_while_it_owns_a_project_and_erased_after(
    harness: Harness,
) -> None:
    async with harness.client() as owner_client, harness.client() as member_client:
        owner = await login(harness, owner_client, uid="owner", email="owner@example.com")
        member = await login(harness, member_client, uid="hunter", email=HUNTER)
        project = await create_project(owner_client, owner)
        await add_member(owner_client, owner, project["id"], HUNTER, "researcher")
        added = await upload_dataset(member_client, member, project["id"])
        assert added.status_code in (200, 201), added.text
        member_id = UUID(member["user"]["id"])
        headers = mutation_headers(member["csrf_token"])

        # The matcher finds the address while the account exists.
        assert "users.email" in await rows_holding(harness, HUNTER)

        # An owner is refused and nothing changes.
        refused = await owner_client.delete(
            f"{AUTH}/me", headers=mutation_headers(owner["csrf_token"])
        )
        assert code(refused) == (409, "ACCOUNT_OWNS_PROJECTS")
        assert "hand it over" in refused.json()["message"]
        assert (await owner_client.get(f"{AUTH}/me")).status_code == 200

        # The origin and the CSRF token are checked like on every mutation.
        no_token = await member_client.delete(f"{AUTH}/me", headers={"Origin": ORIGIN})
        assert no_token.status_code == 403

        deleted = await member_client.delete(f"{AUTH}/me", headers=headers)
        assert deleted.status_code == 200, deleted.text
        assert (await member_client.get(f"{AUTH}/me")).status_code == 401

        assert await rows_holding(harness, HUNTER) == []
        async with harness.factory() as db:
            user = await db.get(User, member_id)
            assert user.status == "suspended" and user.display_name == "Deleted user"
            sessions = select(func.count()).select_from(AuthSession)
            assert await db.scalar(sessions.where(AuthSession.user_id == member_id)) == 0
            memberships = select(func.count()).select_from(ProjectMembership)
            assert await db.scalar(memberships.where(ProjectMembership.user_id == member_id)) == 0
            events = list(
                await db.scalars(select(AuditEvent).where(AuditEvent.actor_user_id == member_id))
            )
        # The audit log keeps the user's id, with the end of the account among its rows.
        assert "user.deleted" in {event.action for event in events}

        # The project and what the member added to it stay.
        listed = await owner_client.get(f"{PROJECTS}/{project['id']}/datasets")
        assert listed.status_code == 200 and listed.json()["data"]

        # The address can sign up again as a new user.
        async with harness.client() as again:
            fresh = await login(harness, again, uid="hunter", email=HUNTER)
        assert fresh["user"]["id"] != str(member_id)


@pytest.mark.asyncio
async def test_an_owner_can_delete_the_account_after_deleting_the_project(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        headers = mutation_headers(session["csrf_token"])
        project = await create_project(client, session)
        refused = await client.delete(f"{AUTH}/me", headers=headers)
        assert code(refused) == (409, "ACCOUNT_OWNS_PROJECTS")
        removed = await client.delete(f"{PROJECTS}/{project['id']}", headers=headers)
        assert removed.status_code == 200
        assert (await client.delete(f"{AUTH}/me", headers=headers)).status_code == 200
    assert await rows_holding(harness, "owner@example.com") == []


@pytest.mark.asyncio
async def test_the_last_platform_admin_cannot_delete_the_account(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="pa", email="pa@example.com")
        await bootstrap_admin(
            "pa@example.com", settings=harness.settings, session_factory=harness.factory
        )
        headers = mutation_headers(session["csrf_token"])
        assert code(await client.delete(f"{AUTH}/me", headers=headers)) == (
            409,
            "LAST_PLATFORM_ADMIN",
        )
        assert (await client.get(f"{AUTH}/me")).status_code == 200


@pytest.mark.asyncio
async def test_deleting_the_account_revokes_the_runners_the_user_registered(
    harness: Harness,
) -> None:
    harness.app.state.settings.job_long_poll_seconds = 0
    async with harness.client() as owner_client, harness.client() as member_client:
        owner = await login(harness, owner_client, uid="owner", email="owner@example.com")
        member = await login(harness, member_client, uid="hunter", email=HUNTER)
        project = await create_project(owner_client, owner)
        await add_member(owner_client, owner, project["id"], HUNTER, "researcher")
        token = (await create_runner(member_client, member, project["id"])).json()["data"]["token"]
        # Positive control: the token works while the account exists.
        assert (await member_client.post(CLAIM, headers=bearer(token))).status_code == 204

        deleted = await member_client.delete(
            f"{AUTH}/me", headers=mutation_headers(member["csrf_token"])
        )
        assert deleted.status_code == 200, deleted.text

        refused = await member_client.post(CLAIM, headers=bearer(token))
        assert refused.status_code == 401 and refused.json()["code"] == "SERVICE_KEY_INVALID"
        async with harness.factory() as db:
            runner = await db.scalar(select(Runner))
        assert runner.revoked_at is not None


@pytest.mark.asyncio
async def test_account_delete_needs_a_session(harness: Harness) -> None:
    async with AsyncClient(transport=harness.transport, base_url=ORIGIN) as client:
        assert (await client.delete(f"{AUTH}/me", headers={"Origin": ORIGIN})).status_code == 401
