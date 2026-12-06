import hashlib
import json

import pytest
from httpx import AsyncClient

from management.infra.secret_box import SecretBox
from tests.helpers.audit import audit_events
from tests.helpers.connections import (
    SECRET,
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
async def test_schemas_tables_and_columns_are_read_through_the_saved_connection(
    harness: Harness,
) -> None:
    external_database(harness)
    async with harness.client() as client:
        _, _, url = await connected_project(harness, client)

        schemas = await client.get(f"{url}/schemas")
        assert schemas.status_code == 200, schemas.text
        assert schemas.json()["data"] == ["public", "sales"]
        # The stored credentials were opened for the call, and never returned.
        assert harness.connectors.built[-1]["secret"] == {"password": SECRET}
        assert SECRET not in schemas.text

        tables = await client.get(f"{url}/tables", params={"schema": "public"})
        assert tables.status_code == 200, tables.text
        assert tables.json()["data"] == [
            {"schema": "public", "name": "customers", "type": "table", "column_count": 2},
            {"schema": "public", "name": "order_lines", "type": "table", "column_count": 1},
            {"schema": "public", "name": "orders", "type": "table", "column_count": 3},
        ]
        found = await client.get(f"{url}/tables", params={"schema": "public", "search": "ORDER"})
        assert [table["name"] for table in found.json()["data"]] == ["order_lines", "orders"]
        # An empty search box is no search at all.
        unfiltered = await client.get(f"{url}/tables", params={"schema": "public", "search": ""})
        assert unfiltered.json()["data"] == tables.json()["data"]
        empty = await client.get(f"{url}/tables", params={"schema": "nowhere"})
        assert empty.json()["data"] == []

        columns = await client.get(f"{url}/columns", params={"schema": "public", "table": "orders"})
        assert columns.status_code == 200, columns.text
        assert columns.json()["data"] == [
            {"name": "id", "type": "integer", "role": None},
            {"name": "note", "type": "text", "role": None},
            {"name": "paid", "type": "boolean", "role": None},
        ]
        missing = await client.get(f"{url}/columns", params={"schema": "public", "table": "gone"})
        assert failure(missing) == (422, "SOURCE_INVALID", "source_not_found")

        for incomplete in (
            await client.get(f"{url}/tables"),
            await client.get(f"{url}/columns", params={"schema": "public"}),
            await client.get(f"{url}/tables", params={"schema": ""}),
            await client.get(f"{url}/tables", params={"schema": "public", "search": "x" * 121}),
        ):
            assert failure(incomplete) == (422, "VALIDATION_ERROR", None)

    # Looking around is not audited; only previews are.
    assert await audit_events(harness, "connection.previewed") == []


@pytest.mark.asyncio
async def test_a_preview_returns_the_first_rows_as_text_and_is_audited(harness: Harness) -> None:
    external_database(harness)
    async with harness.client() as client:
        session, _, url = await connected_project(harness, client)

        first = await preview(client, session, url, TABLE)
        assert first.status_code == 200, first.text
        data = first.json()["data"]
        assert data["columns"] == [
            {"name": "id", "type": "integer", "role": None},
            {"name": "note", "type": "text", "role": None},
            {"name": "paid", "type": "boolean", "role": None},
        ]
        assert len(data["rows"]) == 100
        assert data["rows"][:2] == [["1", "note 1", "false"], ["2", "note 2", "true"]]
        assert data["truncated"] is True
        # One row more than is shown was asked for, and no more than that.
        assert harness.connectors.row_limits == [101]

        small = await preview(
            client, session, url, {"type": "table", "schema": "public", "name": "customers"}
        )
        data = small.json()["data"]
        assert data["truncated"] is False
        # A long value is cut and marked; a missing one stays missing.
        assert data["rows"] == [["1", "x" * 500 + "…"], ["2", None]]

        sql = "SELECT 1 AS n -- with a note nobody else should read"
        queried = await preview(client, session, url, {"type": "query", "sql": f"  {sql}\n"})
        assert queried.status_code == 200, queried.text
        assert queried.json()["data"] == {
            "columns": [{"name": "n", "type": "integer", "role": None}],
            "rows": [["1"]],
            "truncated": False,
        }
        assert harness.connectors.sources[-1].sql == sql

        gone = await preview(
            client, session, url, {"type": "table", "schema": "public", "name": "gone"}
        )
        assert failure(gone) == (422, "SOURCE_INVALID", "source_not_found")
        # Every stream that was opened was closed again.
        assert harness.connectors.streams_closed == 3

    events = await audit_events(harness, "connection.previewed")
    assert [event.details for event in events] == [
        {"source_type": "table", "schema": "public", "name": "orders"},
        {"source_type": "table", "schema": "public", "name": "customers"},
        {"source_type": "query", "sql_sha256": hashlib.sha256(sql.encode()).hexdigest()},
        # Recorded before the query runs, so a failed attempt is on record as well.
        {"source_type": "table", "schema": "public", "name": "gone"},
    ]
    assert "nobody else" not in json.dumps([event.details for event in events])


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
