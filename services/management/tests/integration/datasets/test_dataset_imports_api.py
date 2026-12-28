import hashlib
import json

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.connections.connectors.base import Column
from tests.fakes import FakeTable
from tests.helpers.audit import audit_events
from tests.helpers.connections import (
    connected_project,
    create_connection,
    external_database,
)
from tests.helpers.datasets import (
    CSV,
    TABLE,
    import_dataset,
    import_version,
    upload_dataset,
)
from tests.helpers.harness import Harness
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
async def test_roles_decide_who_imports_deletes_and_downloads_datasets(harness: Harness) -> None:
    async with (
        harness.client() as pm,
        harness.client() as researcher,
        harness.client() as reviewer,
        harness.client() as outsider,
    ):
        manager, project, connection = await imported_project(
            harness, pm, uid="manager", email="manager@example.com"
        )
        res = await login(harness, researcher, uid="res", email="res@example.com")
        rev = await login(harness, reviewer, uid="rev", email="rev@example.com")
        out = await login(harness, outsider, uid="out", email="out@example.com")
        pid = project["id"]
        await add_member(pm, manager, pid, "res@example.com", "researcher")
        await add_member(pm, manager, pid, "rev@example.com", "reviewer")
        mine = (await upload_dataset(pm, manager, pid, name="Mine")).json()["data"]["id"]
        theirs = (await upload_dataset(researcher, res, pid, name="Theirs")).json()["data"]["id"]
        base = f"{PROJECTS}/{pid}/datasets"

        async def bulk(client, session, action, ids, at=base):
            headers = mutation_headers(session["csrf_token"])
            return await client.post(
                f"{at}/bulk-{action}", json={"dataset_ids": ids}, headers=headers
            )

        # what each may do to the dataset the manager uploaded; the manager deletes it last
        found = {}
        for who, client, session in (
            ("outsider", outsider, out),
            ("reviewer", reviewer, rev),
            ("researcher", researcher, res),
            ("manager", pm, manager),
        ):
            headers = mutation_headers(session["csrf_token"])
            found[who] = [
                (await import_dataset(client, session, pid, connection, name=who)).status_code,
                (await bulk(client, session, "download", [mine])).status_code,
                (await client.delete(f"{base}/{mine}", headers=headers)).status_code,
            ]
        assert found == {
            "outsider": [404, 404, 404],
            "reviewer": [403, 403, 403],
            "researcher": [201, 200, 403],
            "manager": [201, 200, 200],
        }

        # in bulk each dataset keeps its own rule: a researcher deletes only what they uploaded
        kept = (await upload_dataset(pm, manager, pid, name="Kept")).json()["data"]["id"]
        assert (await bulk(outsider, out, "delete", [kept])).status_code == 404
        assert (await bulk(reviewer, rev, "delete", [kept])).status_code == 403
        done = (await bulk(researcher, res, "delete", [kept, theirs])).json()["data"]
        assert [item["id"] for item in done["deleted"]] == [theirs]
        assert [(i["id"], i["code"]) for i in done["failed"]] == [(kept, "DATASET_OWNER_ONLY")]

        # a connection or a dataset of another project is not reachable through one's own
        own = (await create_project(outsider, out, name="Elsewhere"))["id"]
        other = (await create_connection(outsider, out, own)).json()["data"]["id"]
        there = f"{PROJECTS}/{own}/datasets"
        assert (await import_dataset(outsider, out, own, connection)).status_code == 404
        assert (await import_dataset(pm, manager, pid, other)).status_code == 404
        assert (await bulk(outsider, out, "download", [kept], there)).status_code == 404
        crossed = (await bulk(outsider, out, "delete", [kept], there)).json()["data"]
        assert crossed["deleted"] == []
        removed = (await bulk(pm, manager, "delete", [kept])).json()["data"]
        assert [item["id"] for item in removed["deleted"]] == [kept]
