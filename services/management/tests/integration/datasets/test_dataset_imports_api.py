import asyncio
import hashlib
import json

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.connections.connectors.base import Column, ConnectorError
from tests.fakes import FakeTable
from tests.helpers.audit import audit_events
from tests.helpers.connections import (
    connected_project,
    create_connection,
    external_database,
    failure,
)
from tests.helpers.datasets import (
    CSV,
    TABLE,
    import_dataset,
    import_version,
    save,
    stored_files,
)
from tests.helpers.harness import ORIGIN, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project

SCORES = FakeTable(
    columns=[
        Column("student_id", "integer"),
        Column("school", "text"),
        Column("exam_score", "numeric"),
    ],
    rows=[(1, "A", 70), (2, "B, north", 81), (3, None, 64)],
)
SCORES_CSV = b'student_id,school,exam_score\r\n1,A,70\r\n2,"B, north",81\r\n3,,64\r\n'
QUERY = {"type": "query", "sql": "SELECT * FROM scores WHERE secret_code = 'k9-private'"}


async def imported_project(harness: Harness, client: AsyncClient, **who: str):
    """A signed-in owner, their project and the id of a saved connection to a scores table."""
    external_database(harness)
    harness.connectors.tables["public", "scores"] = SCORES
    session, project, url = await connected_project(harness, client, **who)
    return session, project, url.rsplit("/", 1)[-1]


@pytest.mark.asyncio
async def test_an_import_becomes_a_dataset_version_independent_of_runs(harness: Harness) -> None:
    async with harness.client() as client:
        session, project, connection_id = await imported_project(harness, client)
        base = f"{PROJECTS}/{project['id']}/datasets"

        created = await import_dataset(
            client, session, project["id"], connection_id, name="  Exam scores ", description="T1"
        )
        assert created.status_code == 201, created.text
        dataset = created.json()["data"]
        assert (dataset["name"], dataset["description"]) == ("Exam scores", "T1")
        first = dataset["latest_version"]
        assert first["version_number"] == 1
        assert first["row_count"] == 3
        assert first["column_names"] == ["student_id", "school", "exam_score"]
        assert first["sha256"] == hashlib.sha256(SCORES_CSV).hexdigest()
        assert first["size_bytes"] == len(SCORES_CSV)
        assert first["original_filename"] == "scores.csv"
        assert first["source_type"] == "connection"
        fetched_at = first["source"].pop("fetched_at")
        assert fetched_at.endswith("Z")
        assert first["source"] == {
            "connection_id": connection_id,
            "connection_name": "Warehouse",
            "connection_kind": "postgres",
            "source": TABLE,
        }
        # The whole source was asked for, and its connection closed afterwards.
        assert harness.connectors.row_limits == [None]
        assert harness.connectors.streams_closed == 1

        download = await client.get(f"{base}/{dataset['id']}/versions/{first['id']}/download")
        assert download.status_code == 200
        assert download.content == SCORES_CSV
        status = (await client.get(f"{PROJECTS}/{project['id']}")).json()["data"]["status"]
        assert status == "data_ready"

        # Importing again adds a version each time, the same source or not.
        second = await import_version(
            client, session, project["id"], dataset["id"], connection_id, QUERY
        )
        assert second.status_code == 201, second.text
        second = second.json()["data"]
        assert (second["version_number"], second["row_count"]) == (2, 1)
        assert second["original_filename"] == "query.csv"
        assert second["source"]["source"] == QUERY
        third = await import_version(client, session, project["id"], dataset["id"], connection_id)
        assert third.json()["data"]["version_number"] == 3
        assert third.json()["data"]["sha256"] == first["sha256"]

        # An upload into the same dataset says so.
        uploaded = await client.post(
            f"{base}/{dataset['id']}/versions",
            files={"file": ("scores.csv", CSV, "text/csv")},
            headers=mutation_headers(session["csrf_token"]),
        )
        assert uploaded.status_code == 201, uploaded.text
        assert uploaded.json()["data"]["version_number"] == 4
        assert (uploaded.json()["data"]["source_type"], uploaded.json()["data"]["source"]) == (
            "upload",
            None,
        )

        versions = (await client.get(f"{base}/{dataset['id']}/versions")).json()["data"]
        assert [(item["version_number"], item["source_type"]) for item in versions] == [
            (4, "upload"),
            (3, "connection"),
            (2, "connection"),
            (1, "connection"),
        ]

        # Deleting the connection changes nothing about the versions read through it.
        deleted = await client.delete(
            f"{PROJECTS}/{project['id']}/connections/{connection_id}",
            headers=mutation_headers(session["csrf_token"]),
        )
        assert deleted.status_code == 200, deleted.text
        assert (await client.get(f"{base}/{dataset['id']}/versions")).json()["data"] == versions
        again = await client.get(f"{base}/{dataset['id']}/versions/{first['id']}/download")
        assert again.content == SCORES_CSV

    sql_hash = hashlib.sha256(QUERY["sql"].encode()).hexdigest()
    (made,) = await audit_events(harness, "dataset.created")
    assert made.details == {
        "name": "Exam scores",
        "sha256": first["sha256"],
        "size_bytes": len(SCORES_CSV),
        "source_type": "connection",
        "connection_id": connection_id,
    }
    added = await audit_events(harness, "dataset.version_added")
    assert [event.details["source_type"] for event in added] == [
        "connection",
        "connection",
        "upload",
    ]
    assert added[0].details["connection_id"] == connection_id
    assert added[0].details["sql_sha256"] == sql_hash
    assert "connection_id" not in added[2].details
    started = await audit_events(harness, "connection.import_started")
    assert [event.details for event in started] == [
        {"source_type": "table", "schema": "public", "name": "scores"},
        {"source_type": "query", "sql_sha256": sql_hash},
        {"source_type": "table", "schema": "public", "name": "scores"},
    ]
    # The SQL itself is on the version, for the project's members, and in no audit event.
    async with harness.factory() as db:
        events = await db.scalars(select(AuditEvent))
        assert "k9-private" not in json.dumps([event.details for event in events])


@pytest.mark.asyncio
async def test_an_import_that_fails_stores_nothing(harness: Harness, tmp_path) -> None:
    async with harness.client() as client:
        session, project, connection_id = await imported_project(harness, client)
        connectors = harness.connectors

        async def attempt(source: dict = TABLE):
            return await import_dataset(client, session, project["id"], connection_id, source)

        empty = await attempt({"type": "table", "schema": "public", "name": "order_lines"})
        assert failure(empty) == (422, "INVALID_DATASET", None)
        assert "no rows" in empty.json()["message"]

        # Columns that share a name, as a join gives, are refused before any row is read.
        connectors.query_result = FakeTable(
            columns=[Column("id", "integer"), Column("id", "integer")], rows=[(1, 1)] * 50
        )
        read_before = connectors.rows_read
        joined = await attempt({"type": "query", "sql": "SELECT * FROM a JOIN b USING (x)"})
        assert failure(joined) == (422, "INVALID_DATASET", None)
        assert " AS " in joined.json()["message"]
        assert connectors.rows_read == read_before
        connectors.query_result = FakeTable(columns=[Column(" ", "text")], rows=[("x",)])
        unnamed = await attempt({"type": "query", "sql": "SELECT ' '"})
        assert failure(unnamed) == (422, "INVALID_DATASET", None)
        assert connectors.rows_read == read_before

        # A result over the size of a dataset file is refused, not cut, and reading stops there.
        harness.settings.dataset_max_upload_bytes = 1024
        too_large = await attempt({"type": "table", "schema": "public", "name": "orders"})
        assert failure(too_large) == (413, "DATASET_TOO_LARGE", None)
        assert "SELECT" in too_large.json()["message"]
        assert 0 < connectors.rows_read - read_before < 150
        harness.settings.dataset_max_upload_bytes = 52_428_800

        connectors.tables["public", "documents"] = FakeTable(
            columns=[Column("id", "integer"), Column("body", "text")],
            rows=[(1, "short"), (2, "x" * 100_001)],
        )
        long_cell = await attempt({"type": "table", "schema": "public", "name": "documents"})
        assert failure(long_cell) == (422, "SOURCE_INVALID", "cell_too_large")
        assert "'body'" in long_cell.json()["message"]

        # A failure part-way through the rows fails the import: no partial dataset is kept.
        connectors.query_result = FakeTable(
            columns=[Column("n", "integer")], rows=[(1,), (2,), ConnectorError("query_failed")]
        )
        broken = await attempt({"type": "query", "sql": "SELECT broken"})
        assert failure(broken) == (422, "SOURCE_INVALID", "query_failed")
        gone = await attempt({"type": "table", "schema": "public", "name": "gone"})
        assert failure(gone) == (422, "SOURCE_INVALID", "source_not_found")

        connectors.fail_with = ConnectorError("auth_failed")
        assert failure(await attempt()) == (422, "CONNECTION_FAILED", "auth_failed")
        connectors.fail_with = None

        # A server that never answers is given up on at the import's own deadline.
        harness.settings.connection_import_timeout_seconds = 0.05
        connectors.hold = asyncio.Event()
        silent = await asyncio.wait_for(attempt(), 5)
        assert failure(silent) == (422, "SOURCE_INVALID", "query_timeout")
        connectors.hold = None
        # So is one that stops part-way through the rows, with some already written.
        connectors.query_result = FakeTable(
            columns=[Column("n", "integer")], rows=[(n,) for n in range(250)] + [asyncio.Event()]
        )
        read_before = connectors.rows_read
        stalled = await asyncio.wait_for(attempt({"type": "query", "sql": "SELECT stalls"}), 5)
        assert failure(stalled) == (422, "SOURCE_INVALID", "query_timeout")
        assert connectors.rows_read == read_before + 250
        harness.settings.connection_import_timeout_seconds = 300

        assert (await client.get(f"{PROJECTS}/{project['id']}/datasets")).json()["data"] == []
        assert stored_files(tmp_path) == []
        assert (await client.get(f"{PROJECTS}/{project['id']}")).json()["data"]["status"] == "draft"
        # Every stream that was opened was closed again; the missing table never opened one.
        assert connectors.streams_closed == len(connectors.sources) - 1

        # Each attempt that reached the external server is on record; nothing else is.
        assert len(await audit_events(harness, "connection.import_started")) == 10
        # No failure kept its slot.
        assert harness.app.state.connection_gate._active == 0
        assert await audit_events(harness, "dataset.created") == []

        # Every slot was given back, and the same name is still free. An import may also take
        # longer than one query is given.
        harness.settings.connection_query_timeout_seconds = 0.05
        connectors.hold = asyncio.Event()
        slow = asyncio.create_task(attempt())
        await asyncio.sleep(0.3)
        connectors.hold.set()
        assert (await slow).status_code == 201
        assert len(stored_files(tmp_path)) == 1


@pytest.mark.asyncio
async def test_importing_follows_project_roles_and_stays_inside_the_project(
    harness: Harness, tmp_path
) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
        harness.client() as outsider_client,
    ):
        manager, project, connection_id = await imported_project(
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
        await save(manager_client, manager, project["id"], "access", reviewers_see_data=True)
        base = f"{PROJECTS}/{project['id']}/datasets"

        created = await import_dataset(researcher_client, researcher, project["id"], connection_id)
        assert created.status_code == 201, created.text
        dataset = created.json()["data"]
        added = await import_version(
            researcher_client, researcher, project["id"], dataset["id"], connection_id
        )
        assert added.status_code == 201, added.text
        built = len(harness.connectors.built)

        for denied in (
            await import_dataset(
                reviewer_client, reviewer, project["id"], connection_id, name="Other"
            ),
            await import_version(
                reviewer_client, reviewer, project["id"], dataset["id"], connection_id
            ),
        ):
            assert failure(denied) == (403, "ROLE_REQUIRED", None)
        # A Reviewer reads what was imported, source included.
        seen = (await reviewer_client.get(f"{base}/{dataset['id']}")).json()["data"]
        assert seen["latest_version"]["source"]["connection_id"] == connection_id

        for hidden in (
            await import_dataset(
                outsider_client, outsider, project["id"], connection_id, name="Other"
            ),
            await import_version(
                outsider_client, outsider, project["id"], dataset["id"], connection_id
            ),
        ):
            assert failure(hidden) == (404, "NOT_FOUND", None)

        # A connection or a dataset is only reachable through its own project.
        elsewhere = await create_project(outsider_client, outsider, name="Elsewhere")
        other = await create_connection(outsider_client, outsider, elsewhere["id"])
        other_id = other.json()["data"]["id"]
        built = len(harness.connectors.built)
        for crossed in (
            await import_dataset(
                outsider_client, outsider, elsewhere["id"], connection_id, name="Taken"
            ),
            await import_dataset(manager_client, manager, project["id"], other_id, name="Taken"),
            await import_version(manager_client, manager, project["id"], dataset["id"], other_id),
            await import_version(
                outsider_client, outsider, elsewhere["id"], dataset["id"], other_id
            ),
        ):
            assert failure(crossed) == (404, "NOT_FOUND", None)

        # A taken name adds a version by default (`data.same_name` is `version`).
        duplicate = await import_dataset(
            manager_client, manager, project["id"], connection_id, name="exam SCORES"
        )
        assert duplicate.status_code == 201, duplicate.text
        assert duplicate.json()["meta"]["upload"]["outcome"] == "created_version"
        assert duplicate.json()["data"]["id"] == dataset["id"]
        built = len(harness.connectors.built)

        url = f"{base}/from-connection"
        body = {"name": "Other", "connection_id": connection_id, "source": TABLE}
        no_csrf = await manager_client.post(url, json=body, headers={"Origin": ORIGIN})
        assert no_csrf.status_code == 403
        headers = mutation_headers(manager["csrf_token"])
        for invalid in (
            {**body, "name": " x "},
            {**body, "source": {"type": "table", "name": "scores"}},
            {**body, "source": {"type": "query", "sql": "  "}},
            {**body, "source": {**TABLE, "limit": 5}},
            {**body, "connection_id": "not-an-id"},
            {**body, "max_rows": 10},
        ):
            refused = await manager_client.post(url, json=invalid, headers=headers)
            assert failure(refused) == (422, "VALIDATION_ERROR", None)

        # Without the server's key no connection can be used at all.
        box, harness.app.state.secret_box = harness.app.state.secret_box, None
        off = await manager_client.post(url, json=body, headers=headers)
        assert failure(off) == (503, "CONNECTIONS_NOT_CONFIGURED", None)
        harness.app.state.secret_box = box

        archived = await manager_client.post(f"{PROJECTS}/{project['id']}/archive", headers=headers)
        assert archived.status_code == 200
        for blocked in (
            await manager_client.post(url, json=body, headers=headers),
            await import_version(
                manager_client, manager, project["id"], dataset["id"], connection_id
            ),
        ):
            assert failure(blocked) == (409, "PROJECT_ARCHIVED", None)

        # None of the refused requests reached the external server or stored a file.
        assert len(harness.connectors.built) == built
        assert len(stored_files(tmp_path)) == 3
