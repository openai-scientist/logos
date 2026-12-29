from uuid import UUID, uuid4

import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from management.workspace.models import StudyRecord, Workspace
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code, create_project


@pytest.mark.asyncio
async def test_new_user_creates_a_project_right_after_signing_in(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="solo", email="solo@example.com")

        project = await create_project(
            client,
            session,
            name="  Sleep Study  ",
            description="Sleep and memory",
            domain="psychology",
            objective="Does sleep improve recall?",
            tags=["sleep", " Sleep ", "memory"],
        )
        assert project["name"] == "Sleep Study"
        assert project["tags"] == ["sleep", "memory"]
        assert project["status"] == "draft"
        assert project["owner_user_id"] == session["user"]["id"]
        assert project["my_role"] == "project_manager"

        listed = await client.get(PROJECTS)
        assert [item["id"] for item in listed.json()["data"]] == [project["id"]]
        assert listed.json()["meta"]["pagination"]["total"] == 1

        members = await client.get(f"{PROJECTS}/{project['id']}/members")
        assert [(item["email"], item["role"]) for item in members.json()["data"]] == [
            ("solo@example.com", "project_manager")
        ]


@pytest.mark.asyncio
async def test_project_roles_decide_who_can_read_and_manage(harness: Harness) -> None:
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
        await login(harness, reviewer_client, uid="reviewer", email="reviewer@example.com")
        outsider = await login(
            harness, outsider_client, uid="outsider", email="outsider@example.com"
        )
        admin = await login(harness, admin_client, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )

        project = await create_project(manager_client, manager)
        url = f"{PROJECTS}/{project['id']}"
        researcher_member = await add_member(
            manager_client, manager, project["id"], "Researcher@Example.com", "researcher"
        )
        await add_member(manager_client, manager, project["id"], "reviewer@example.com", "reviewer")

        # Members read; people outside the project cannot tell it exists.
        for client, role in ((researcher_client, "researcher"), (reviewer_client, "reviewer")):
            seen = await client.get(url)
            assert seen.status_code == 200
            assert seen.json()["data"]["my_role"] == role
            assert (await client.get(f"{url}/members")).json()["meta"]["pagination"]["total"] == 3
        assert (await outsider_client.get(url)).status_code == 404
        assert (await outsider_client.get(f"{url}/members")).status_code == 404
        assert (await outsider_client.get(PROJECTS)).json()["data"] == []
        hidden_write = await outsider_client.patch(
            url, json={"name": "Hijacked"}, headers=mutation_headers(outsider["csrf_token"])
        )
        assert hidden_write.status_code == 404

        # Only the Project Manager (or a Platform Admin) manages the project.
        researcher_headers = mutation_headers(researcher["csrf_token"])
        denied = [
            await researcher_client.patch(url, json={"name": "Mine"}, headers=researcher_headers),
            await researcher_client.post(f"{url}/archive", headers=researcher_headers),
            await researcher_client.post(
                f"{url}/members",
                json={"email": "outsider@example.com", "role": "researcher"},
                headers=researcher_headers,
            ),
        ]
        assert [response.status_code for response in denied] == [403, 403, 403]
        assert [response.json()["error"]["code"] for response in denied] == [
            "ROLE_REQUIRED",
            "ROLE_REQUIRED",
            "INVITE_NOT_ALLOWED",
        ]

        # The Platform Admin role gives no access inside a project it is not a member of.
        assert code(await admin_client.get(url)) == (404, "NOT_FOUND")
        assert (await admin_client.get(PROJECTS)).json()["data"] == []
        promoted = await admin_client.put(
            f"{url}/members/{researcher_member['id']}",
            json={"role": "project_manager"},
            headers=mutation_headers(admin["csrf_token"]),
        )
        assert code(promoted) == (404, "NOT_FOUND")

        # A member of one project is still free to create their own.
        own = await create_project(
            reviewer_client,
            await login(harness, reviewer_client, uid="reviewer", email="reviewer@example.com"),
            name="Reviewer Study",
        )
        assert own["my_role"] == "project_manager"


@pytest.mark.asyncio
async def test_member_management_rules(harness: Harness) -> None:
    async with harness.client() as manager_client, harness.client() as colleague_client:
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        await login(harness, colleague_client, uid="colleague", email="colleague@example.com")
        headers = mutation_headers(manager["csrf_token"])
        project = await create_project(manager_client, manager)
        url = f"{PROJECTS}/{project['id']}"

        bad_role = await manager_client.post(
            f"{url}/members",
            json={"email": "colleague@example.com", "role": "owner"},
            headers=headers,
        )
        assert bad_role.status_code == 422

        colleague = await add_member(
            manager_client, manager, project["id"], "colleague@example.com", "researcher"
        )
        duplicate = await manager_client.post(
            f"{url}/members",
            json={"email": "colleague@example.com", "role": "researcher"},
            headers=headers,
        )
        assert duplicate.status_code == 409
        assert duplicate.json()["error"]["code"] == "MEMBERSHIP_EXISTS"

        # The project always keeps one Project Manager.
        own_membership = next(
            item
            for item in (await manager_client.get(f"{url}/members")).json()["data"]
            if item["role"] == "project_manager"
        )
        demote = await manager_client.put(
            f"{url}/members/{own_membership['id']}", json={"role": "researcher"}, headers=headers
        )
        leave = await manager_client.delete(
            f"{url}/members/{own_membership['id']}", headers=headers
        )
        assert (demote.status_code, leave.status_code) == (409, 409)
        assert demote.json()["error"]["code"] == "LAST_PROJECT_MANAGER"

        removed = await manager_client.delete(f"{url}/members/{colleague['id']}", headers=headers)
        assert removed.status_code == 200
        assert removed.json()["data"] is None
        assert (await colleague_client.get(url)).status_code == 404
        # A removed member can be added again.
        again = await add_member(
            manager_client, manager, project["id"], "colleague@example.com", "reviewer"
        )

        # With a second Project Manager the owner still cannot be removed: nobody could then
        # transfer or delete the project.
        promoted = await manager_client.put(
            f"{url}/members/{again['id']}", json={"role": "project_manager"}, headers=headers
        )
        assert promoted.status_code == 200
        owner_leave = await manager_client.delete(
            f"{url}/members/{own_membership['id']}", headers=headers
        )
        assert owner_leave.status_code == 409
        assert owner_leave.json()["error"]["code"] == "OWNER_CANNOT_BE_REMOVED"

        # The owner's role is not anyone's to change, the second Project Manager's included.
        second = await login(
            harness, colleague_client, uid="colleague", email="colleague@example.com"
        )
        for client, session in ((manager_client, manager), (colleague_client, second)):
            refused = await client.put(
                f"{url}/members/{own_membership['id']}",
                json={"role": "researcher"},
                headers=mutation_headers(session["csrf_token"]),
            )
            assert code(refused) == (409, "OWNER_ROLE_PROTECTED")
        # The owner can take the Project Manager role back from the other one.
        demoted = await manager_client.put(
            f"{url}/members/{again['id']}", json={"role": "researcher"}, headers=headers
        )
        assert demoted.status_code == 200, demoted.text
        assert demoted.json()["data"]["role"] == "researcher"


@pytest.mark.asyncio
async def test_archived_project_is_read_only_and_restorable(harness: Harness) -> None:
    async with harness.client() as client, harness.client() as colleague_client:
        session = await login(harness, client, uid="manager", email="manager@example.com")
        await login(harness, colleague_client, uid="colleague", email="colleague@example.com")
        headers = mutation_headers(session["csrf_token"])
        project = await create_project(client, session)
        url = f"{PROJECTS}/{project['id']}"

        empty = await client.patch(url, json={}, headers=headers)
        assert empty.status_code == 422
        assert empty.json()["error"]["code"] == "EMPTY_UPDATE"
        updated = await client.patch(
            url, json={"description": None, "tags": ["pilot"]}, headers=headers
        )
        assert updated.status_code == 200
        assert updated.json()["data"]["tags"] == ["pilot"]

        archived = await client.post(f"{url}/archive", headers=headers)
        assert archived.json()["data"]["status"] == "archived"
        assert (await client.post(f"{url}/archive", headers=headers)).status_code == 200
        assert (await client.get(PROJECTS)).json()["data"] == []
        with_archived = await client.get(PROJECTS, params={"include_archived": True})
        assert [item["status"] for item in with_archived.json()["data"]] == ["archived"]
        assert (await client.get(url)).status_code == 200

        blocked = [
            await client.patch(url, json={"name": "Renamed"}, headers=headers),
            await client.post(
                f"{url}/members",
                json={"email": "colleague@example.com", "role": "researcher"},
                headers=headers,
            ),
        ]
        assert [response.status_code for response in blocked] == [409, 409]
        assert {response.json()["error"]["code"] for response in blocked} == {"PROJECT_ARCHIVED"}

        restored = await client.post(f"{url}/restore", headers=headers)
        assert restored.json()["data"]["status"] == "draft"
        renamed = await client.patch(url, json={"name": "Renamed"}, headers=headers)
        assert renamed.status_code == 200


@pytest.mark.asyncio
async def test_completed_project_is_reopened_to_the_status_its_data_shows(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="manager", email="manager@example.com")
        headers = mutation_headers(session["csrf_token"])
        project = await create_project(client, session)
        url = f"{PROJECTS}/{project['id']}"
        assert project["status"] == "draft"

        completed = await client.post(f"{url}/complete", headers=headers)
        assert completed.status_code == 200
        assert completed.json()["data"]["status"] == "completed"
        assert (await client.get(url)).json()["data"]["status"] == "completed"

        reopened = await client.post(f"{url}/reopen", headers=headers)
        assert reopened.status_code == 200
        assert reopened.json()["data"]["status"] == "draft"
        assert (await client.get(url)).json()["data"]["status"] == "draft"


@pytest.mark.asyncio
async def test_members_can_leave_a_project(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
        harness.client() as second_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        reviewer = await login(
            harness, reviewer_client, uid="reviewer", email="reviewer@example.com"
        )
        second = await login(harness, second_client, uid="second", email="second@example.com")
        project = await create_project(manager_client, manager)
        url = f"{PROJECTS}/{project['id']}"
        for email, role in (
            ("researcher@example.com", "researcher"),
            ("reviewer@example.com", "reviewer"),
            ("second@example.com", "project_manager"),
        ):
            await add_member(manager_client, manager, project["id"], email, role)
        listing = (await manager_client.get(f"{url}/members")).json()["data"]
        ids = {m["email"]: m["id"] for m in listing}

        # Someone else's membership stays the Project Manager's to remove.
        others = await researcher_client.delete(
            f"{url}/members/{ids['reviewer@example.com']}",
            headers=mutation_headers(researcher["csrf_token"]),
        )
        assert (others.status_code, others.json()["error"]["code"]) == (403, "ROLE_REQUIRED")

        for client, session, email in (
            (researcher_client, researcher, "researcher@example.com"),
            (reviewer_client, reviewer, "reviewer@example.com"),
        ):
            left = await client.delete(
                f"{url}/members/{ids[email]}", headers=mutation_headers(session["csrf_token"])
            )
            assert left.status_code == 200, left.text
            assert (await client.get(url)).status_code == 404

        # The owner cannot leave while another Project Manager exists; a second Project Manager can.
        owner_leave = await manager_client.delete(
            f"{url}/members/{ids['manager@example.com']}",
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert owner_leave.status_code == 409
        assert owner_leave.json()["error"]["code"] == "OWNER_CANNOT_BE_REMOVED"
        second_leave = await second_client.delete(
            f"{url}/members/{ids['second@example.com']}",
            headers=mutation_headers(second["csrf_token"]),
        )
        assert second_leave.status_code == 200, second_leave.text
        # The owner is the last Project Manager again.
        last = await manager_client.delete(
            f"{url}/members/{ids['manager@example.com']}",
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert last.json()["error"]["code"] == "LAST_PROJECT_MANAGER"


@pytest.mark.asyncio
async def test_progress_counts_the_runs_of_my_projects_and_names_their_people(
    harness: Harness,
) -> None:
    async with harness.client() as manager_client, harness.client() as outsider_client:
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        await login(harness, outsider_client, uid="outsider", email="outsider@example.com")
        project = await create_project(manager_client, manager)
        async with harness.factory() as db:
            workspace = Workspace(
                id=uuid4(), project_id=UUID(project["id"]), kind="data", name="Data"
            )
            db.add(workspace)
            await db.flush()
            events = (
                ("one", "run.started", None),
                ("one", "run.finished", "completed"),
                ("two", "run.started", None),
                ("three", "run.started", None),
                ("three", "run.finished", "stopped"),
            )
            for seq, (run_id, event, status) in enumerate(events, 1):
                db.add(
                    StudyRecord(
                        study_id=UUID(project["id"]),
                        workspace_id=workspace.id,
                        seq=seq,
                        kind=event,
                        object_kind="workspace.run",
                        object_id=run_id,
                        status=status,
                        actor_kind="user",
                        record_sha256="0" * 64,
                    )
                )
            await db.commit()

        (progress,) = (await manager_client.get(f"{PROJECTS}/progress")).json()["data"]
        assert progress["project_id"] == project["id"]
        assert [stage["kind"] for stage in progress["stages"]] == [
            "data",
            "question",
            "design",
            "execution",
        ]
        assert progress["stages"][0] == {
            "kind": "data",
            "completed": 1,
            "working": 0,
            "open": 1,
            "ended": 1,
        }
        assert progress["people_count"] == 1
        assert progress["people"][0]["user_id"] == manager["user"]["id"]

        assert (await outsider_client.get(f"{PROJECTS}/progress")).json()["data"] == []
