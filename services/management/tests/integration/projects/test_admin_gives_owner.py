"""A Platform Admin gives a project whose Project Manager left a new owner."""

from uuid import UUID

from sqlalchemy import select, update

from management.audit.models import AuditEvent
from management.identity.bootstrap_admin import bootstrap_admin
from management.identity.models import User, UserStatus
from management.projects.models import Notification
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, code, create_project, invite_member


async def test_an_admin_gives_a_project_a_new_owner_and_still_cannot_read_it(harness: Harness):
    async with (
        harness.client() as owner_client,
        harness.client() as heir_client,
        harness.client() as admin_client,
    ):
        owner = await login(harness, owner_client, uid="owner", email="owner@example.com")
        heir = await login(harness, heir_client, uid="heir", email="heir@example.com")
        await login(harness, admin_client, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        admin = await login(harness, admin_client, uid="admin", email="admin@example.com")
        project = await create_project(owner_client, owner)
        await invite_member(owner_client, owner, project["id"], "heir@example.com", "researcher")
        url = f"/api/v1/admin/projects/{project['id']}/owner"

        async def give(client, session, user_id):
            return await client.post(
                url, json={"user_id": user_id}, headers=mutation_headers(session["csrf_token"])
            )

        heir_id, owner_id = heir["user"]["id"], owner["user"]["id"]
        assert (await give(owner_client, owner, heir_id)).status_code == 403
        assert code(await give(admin_client, admin, admin["user"]["id"])) == (
            403,
            "CANNOT_CHOOSE_SELF",
        )
        assert code(await give(admin_client, admin, owner_id)) == (409, "ALREADY_OWNER")

        async def set_status(status):
            async with harness.factory() as db:
                await db.execute(update(User).where(User.id == UUID(heir_id)).values(status=status))
                await db.commit()

        await set_status(UserStatus.SUSPENDED)
        assert code(await give(admin_client, admin, heir_id)) == (409, "USER_SUSPENDED")
        await set_status(UserStatus.ACTIVE)

        given = await give(admin_client, admin, heir_id)
        assert given.status_code == 200, given.text
        seen = (await heir_client.get(f"{PROJECTS}/{project['id']}")).json()["data"]
        assert (seen["my_role"], seen["owner_user_id"]) == ("project_manager", heir_id)
        former = (await owner_client.get(f"{PROJECTS}/{project['id']}")).json()["data"]
        assert former["my_role"] == "project_manager"
        assert (await admin_client.get(f"{PROJECTS}/{project['id']}")).status_code == 404
        async with harness.factory() as db:
            event = await db.scalar(
                select(AuditEvent).where(AuditEvent.action == "project.owner_assigned")
            )
            told = await db.scalar(
                select(Notification.recipient_user_id).where(
                    Notification.kind == "added_to_project"
                )
            )
        assert event.details["from_user_id"] == owner_id
        assert str(told) == heir_id
