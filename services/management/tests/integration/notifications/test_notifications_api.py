from tests.helpers.harness import Harness
from tests.helpers.identity import mutation_headers
from tests.helpers.notifications import NOTIFICATIONS, kinds, team, unread
from tests.helpers.projects import PROJECTS


async def test_notifications_reach_the_right_people_and_are_read_by_them_only(
    harness: Harness,
) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
    ):
        manager, _, reviewer, project, _, members = await team(
            harness, manager_client, researcher_client, reviewer_client
        )
        # Joining follows the member's own acceptance, so only the inviter is told.
        assert await kinds(manager_client) == ["invite_accepted", "invite_accepted"]
        assert await kinds(researcher_client) == []
        accepted = (await manager_client.get(NOTIFICATIONS)).json()["data"][0]
        assert accepted["project_name"] == project["name"]
        assert accepted["actor_display_name"] == "Reviewer"

        removed = await manager_client.delete(
            f"{PROJECTS}/{project['id']}/members/{members['reviewer']['id']}",
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert removed.status_code == 200, removed.text
        # Someone removed sees that they were removed and nothing else of the project.
        assert await kinds(reviewer_client) == ["removed_from_project"]
        assert await unread(reviewer_client) == 1

        read_url = f"{NOTIFICATIONS}/{accepted['id']}/read"
        not_mine = await reviewer_client.post(
            read_url, headers=mutation_headers(reviewer["csrf_token"])
        )
        assert not_mine.status_code == 404
        assert (await manager_client.post(read_url)).status_code == 403
        headers = mutation_headers(manager["csrf_token"])
        read = await manager_client.post(read_url, headers=headers)
        assert read.json()["data"]["read_at"] is not None
        assert await unread(manager_client) == 1
        assert len(await kinds(manager_client, unread_only=True)) == 1
        everything = await manager_client.post(f"{NOTIFICATIONS}/read-all", headers=headers)
        assert everything.json()["data"]["marked"] == 1
        assert await unread(manager_client) == 0
        assert len(await kinds(manager_client)) == 2
        assert await unread(reviewer_client) == 1
