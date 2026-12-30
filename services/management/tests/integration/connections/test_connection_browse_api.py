import pytest
from httpx import AsyncClient

from management.infra.secret_box import SecretBox
from tests.helpers.audit import audit_events
from tests.helpers.connections import (
    connected_project,
    external_database,
    failure,
    preview,
)
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project

TABLE = {"type": "table", "schema": "public", "name": "orders"}


@pytest.mark.asyncio
async def test_only_contributors_of_an_active_project_read_through_a_connection(
    harness: Harness,
) -> None:
    external_database(harness)
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
        harness.client() as outsider_client,
    ):
        manager, project, url = await connected_project(
            harness, manager_client, uid="manager", email="manager@example.com"
        )
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        reviewer = await login(
            harness, reviewer_client, uid="reviewer", email="reviewer@example.com"
        )
        outsider = await login(
            harness, outsider_client, uid="outsider", email="outsider@example.com"
        )
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        await add_member(manager_client, manager, project["id"], "reviewer@example.com", "reviewer")

        async def every_read(client: AsyncClient, session: dict, at: str = url) -> list:
            return [
                await client.get(f"{at}/schemas"),
                await client.get(f"{at}/tables", params={"schema": "public"}),
                await client.get(f"{at}/columns", params={"schema": "public", "table": "orders"}),
                await preview(client, session, at, TABLE),
            ]

        for allowed in await every_read(researcher_client, researcher):
            assert allowed.status_code == 200, allowed.text
        calls = harness.connectors.tests_started

        for denied in await every_read(reviewer_client, reviewer):
            assert failure(denied) == (403, "ROLE_REQUIRED", None)
        for hidden in await every_read(outsider_client, outsider):
            assert hidden.status_code == 404

        # A connection is only reachable through its own project.
        elsewhere = await create_project(outsider_client, outsider, name="Elsewhere")
        crossed = f"{PROJECTS}/{elsewhere['id']}/connections/{url.rsplit('/', 1)[1]}"
        for hidden in await every_read(outsider_client, outsider, crossed):
            assert hidden.status_code == 404

        # A preview changes nothing here, but it is still a request that needs the token.
        no_token = await researcher_client.post(f"{url}/preview", json={"source": TABLE})
        assert no_token.status_code == 403

        headers = mutation_headers(manager["csrf_token"])
        box = harness.app.state.secret_box
        harness.app.state.secret_box = None
        for unconfigured in await every_read(manager_client, manager):
            assert failure(unconfigured) == (503, "CONNECTIONS_NOT_CONFIGURED", None)
        # After the key was replaced the stored credentials cannot be opened any more.
        harness.app.state.secret_box = SecretBox("b3RoZXIta2V5LW90aGVyLWtleS1vdGhlci1rZXktISE=")
        for unreadable in await every_read(manager_client, manager):
            assert failure(unreadable) == (409, "CONNECTION_SECRET_UNREADABLE", None)
        harness.app.state.secret_box = box

        archived = await manager_client.post(f"{PROJECTS}/{project['id']}/archive", headers=headers)
        assert archived.status_code == 200
        for blocked in await every_read(manager_client, manager):
            assert failure(blocked) == (409, "PROJECT_ARCHIVED", None)

        assert harness.connectors.tests_started == calls
    assert len(await audit_events(harness, "connection.previewed")) == 1
