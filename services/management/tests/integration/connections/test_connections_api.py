import json

import pytest
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.connections.connectors import build_connector_factory
from management.connections.connectors.base import ConnectorError
from management.connections.models import DataConnection
from management.infra.secret_box import SecretBox
from tests.helpers.audit import audit_events
from tests.helpers.connections import SECRET, connection_body, create_connection
from tests.helpers.harness import CONNECTION_KEY, ORIGIN, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project


def without_times(item: dict) -> dict:
    """SQLite gives times back without a zone, so a re-read item differs in those fields only."""
    return {key: value for key, value in item.items() if not key.endswith("_at")}


@pytest.mark.asyncio
async def test_create_read_rename_test_and_delete(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/connections"
        headers = mutation_headers(session["csrf_token"])

        missing_csrf = await client.post(base, json=connection_body(), headers={"Origin": ORIGIN})
        assert missing_csrf.status_code == 403
        response = await create_connection(client, session, project["id"], name="  Warehouse ")
        assert response.status_code == 201, response.text
        created = response.json()["data"]
        assert created["name"] == "Warehouse"
        assert created["kind"] == "database"
        assert created["config"] == {
            "engine": "postgres",
            "host": "db.example.com",
            "port": 5432,
            "database": "analytics",
            "username": "reader",
            "ssl": "require",
        }
        assert created["last_tested_at"] is not None
        assert created["last_error_code"] is None
        assert "secret" not in created
        # The connection was tried once, with the password, before anything was saved.
        assert harness.connectors.tests_started == 1
        assert harness.connectors.built[0]["secret"] == {"password": SECRET}
        url = f"{base}/{created['id']}"

        second = await create_connection(
            client, session, project["id"], name="Replica", port=6543, host=" replica.example.com "
        )
        assert second.status_code == 201, second.text
        assert second.json()["data"]["config"]["host"] == "replica.example.com"
        listed = await client.get(base)
        assert [item["name"] for item in listed.json()["data"]] == ["Replica", "Warehouse"]
        assert listed.json()["meta"]["pagination"]["total"] == 2
        found = await client.get(base, params={"q": "WARE"})
        assert [item["name"] for item in found.json()["data"]] == ["Warehouse"]
        assert without_times((await client.get(url)).json()["data"]) == without_times(created)

        taken = await create_connection(
            client, session, project["id"], name="warehouse", database="other"
        )
        assert taken.status_code == 409
        assert taken.json()["error"]["code"] == "CONNECTION_NAME_EXISTS"
        taken = await client.patch(url, json={"name": "REPLICA"}, headers=headers)
        assert taken.json()["error"]["code"] == "CONNECTION_NAME_EXISTS"
        renamed = await client.patch(url, json={"name": "Main warehouse"}, headers=headers)
        assert renamed.status_code == 200, renamed.text
        assert renamed.json()["data"]["name"] == "Main warehouse"
        assert renamed.json()["data"]["config"] == created["config"]

        # A failed re-test is an answer, not an error: the state says what went wrong.
        harness.connectors.fail_with = ConnectorError("auth_failed")
        tested = await client.post(f"{url}/test", headers=headers)
        assert tested.status_code == 200, tested.text
        assert tested.json()["data"]["last_error_code"] == "auth_failed"
        assert harness.connectors.built[-1]["secret"] == {"password": SECRET}
        harness.connectors.fail_with = None
        tested = await client.post(f"{url}/test", headers=headers)
        assert tested.json()["data"]["last_error_code"] is None

        everything = [response.text, listed.text, renamed.text, tested.text]
        assert not any(SECRET in text for text in everything)

        async with harness.factory() as db:
            row = await db.scalar(select(DataConnection).where(DataConnection.name == "Replica"))
            assert SECRET not in row.secret_ciphertext
            assert SecretBox(CONNECTION_KEY).open(row.secret_ciphertext) == {"password": SECRET}

        deleted = await client.delete(url, headers=headers)
        assert deleted.status_code == 200, deleted.text
        gone = await client.get(url)
        assert gone.status_code == 404
        # Errors that existed before data connections keep their exact shape.
        assert gone.json()["error"] == {"code": "NOT_FOUND", "details": []}
        assert (await client.post(f"{url}/test", headers=headers)).status_code == 404

    async with harness.factory() as db:
        events = list(
            await db.scalars(select(AuditEvent).where(AuditEvent.resource_id == created["id"]))
        )
        every_event = list(await db.scalars(select(AuditEvent)))
    assert sorted(event.action for event in events) == [
        "connection.created",
        "connection.deleted",
        "connection.renamed",
        "connection.test_failed",
        "connection.tested",
    ]
    failed = next(event for event in events if event.action == "connection.test_failed")
    assert failed.details == {
        "kind": "database",
        "host": "db.example.com",
        "port": 5432,
        "engine": "postgres",
        "reason": "auth_failed",
    }
    assert SECRET not in json.dumps([event.details for event in every_event])


@pytest.mark.asyncio
async def test_a_failed_first_test_saves_nothing_but_is_audited(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        harness.connectors.fail_with = ConnectorError("auth_failed")

        response = await create_connection(client, session, project["id"])

        assert response.status_code == 422, response.text
        assert response.json()["error"] == {
            "code": "CONNECTION_FAILED",
            "details": [],
            "reason": "auth_failed",
        }
        assert response.json()["message"] == "The user name or password was rejected"
        listed = await client.get(f"{PROJECTS}/{project['id']}/connections")
        assert listed.json()["data"] == []

    failures = await audit_events(harness, "connection.test_failed")
    assert [event.details for event in failures] == [
        {
            "kind": "database",
            "host": "db.example.com",
            "port": 5432,
            "engine": "postgres",
            "reason": "auth_failed",
        }
    ]
    assert str(failures[0].project_id) == project["id"]
    assert await audit_events(harness, "connection.created") == []


@pytest.mark.asyncio
async def test_roles_decide_who_reads_and_who_manages_connections(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
        harness.client() as outsider_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        reviewer = await login(
            harness, reviewer_client, uid="reviewer", email="reviewer@example.com"
        )
        outsider = await login(
            harness, outsider_client, uid="outsider", email="outsider@example.com"
        )
        project = await create_project(manager_client, manager)
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        await add_member(manager_client, manager, project["id"], "reviewer@example.com", "reviewer")
        base = f"{PROJECTS}/{project['id']}/connections"

        created = await create_connection(researcher_client, researcher, project["id"])
        assert created.status_code == 201, created.text
        url = f"{base}/{created.json()['data']['id']}"

        # A Reviewer sees that a connection exists but cannot use or change it.
        reviewer_headers = mutation_headers(reviewer["csrf_token"])
        assert (await reviewer_client.get(base)).status_code == 200
        assert (await reviewer_client.get(url)).status_code == 200
        for denied in (
            await create_connection(reviewer_client, reviewer, project["id"], name="Mine"),
            await reviewer_client.patch(url, json={"name": "Mine"}, headers=reviewer_headers),
            await reviewer_client.post(f"{url}/test", headers=reviewer_headers),
            await reviewer_client.delete(url, headers=reviewer_headers),
        ):
            assert denied.status_code == 403
            assert denied.json()["error"]["code"] == "ROLE_REQUIRED"

        outsider_headers = mutation_headers(outsider["csrf_token"])
        for hidden in (
            await outsider_client.get(base),
            await outsider_client.get(url),
            await create_connection(outsider_client, outsider, project["id"]),
            await outsider_client.post(f"{url}/test", headers=outsider_headers),
            await outsider_client.delete(url, headers=outsider_headers),
        ):
            assert hidden.status_code == 404

        # A connection is only reachable through its own project.
        elsewhere = await create_project(outsider_client, outsider, name="Elsewhere")
        crossed = f"{PROJECTS}/{elsewhere['id']}/connections/{created.json()['data']['id']}"
        assert (await outsider_client.get(crossed)).status_code == 404
        assert (
            await outsider_client.post(f"{crossed}/test", headers=outsider_headers)
        ).status_code == 404
        assert (await outsider_client.delete(crossed, headers=outsider_headers)).status_code == 404

        attempts_before = harness.connectors.tests_started
        manager_headers = mutation_headers(manager["csrf_token"])
        archived = await manager_client.post(
            f"{PROJECTS}/{project['id']}/archive", headers=manager_headers
        )
        assert archived.status_code == 200
        for blocked in (
            await create_connection(manager_client, manager, project["id"], name="Late"),
            await manager_client.patch(url, json={"name": "Late"}, headers=manager_headers),
            await manager_client.post(f"{url}/test", headers=manager_headers),
            await manager_client.delete(url, headers=manager_headers),
        ):
            assert blocked.status_code == 409
            assert blocked.json()["error"]["code"] == "PROJECT_ARCHIVED"
        assert (await manager_client.get(url)).status_code == 200
        assert harness.connectors.tests_started == attempts_before


@pytest.mark.asyncio
async def test_internal_hosts_are_refused_by_the_real_connector_factory(harness: Harness) -> None:
    async def resolver(host: str, port: int) -> list[str]:
        return {"localhost": ["127.0.0.1"], "internal.example.com": ["10.0.0.5"]}[host]

    harness.app.state.connector_factory = build_connector_factory(harness.settings, resolver)
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)

        hosts = [
            "127.0.0.1",
            "localhost",
            "internal.example.com",
            "10.0.0.5",
            "169.254.169.254",
            "::1",
            "::ffff:127.0.0.1",
            "::10.0.0.5",
            "224.0.0.1",
        ]
        for host in hosts:
            response = await create_connection(client, session, project["id"], host=host)
            assert response.status_code == 422, host
            assert response.json()["error"]["code"] == "CONNECTION_FAILED"
            assert response.json()["error"]["reason"] == "host_not_allowed"

        listed = await client.get(f"{PROJECTS}/{project['id']}/connections")
        assert listed.json()["data"] == []
    failures = await audit_events(harness, "connection.test_failed")
    assert [event.details["host"] for event in failures] == hosts


PRIVATE_KEY = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkq-secret\n-----END PRIVATE KEY-----\n"


def key_file(**changes: object) -> str:
    data = {
        "type": "service_account",
        "project_id": "acme-data",
        "private_key_id": "abc123",
        "private_key": PRIVATE_KEY,
        "client_email": "reader@acme-data.iam.gserviceaccount.com",
        "token_uri": "https://oauth2.googleapis.com/token",
        **changes,
    }
    return json.dumps({key: value for key, value in data.items() if value is not None})


def bigquery_body(name: str = "Warehouse", config: dict | None = None, **changes: object) -> dict:
    body = {
        "name": name,
        "kind": "bigquery",
        "secret": {"service_account_json": key_file(**changes)},
    }
    return body if config is None else {**body, "config": config}


@pytest.mark.asyncio
async def test_a_bigquery_connection_keeps_its_key_file_to_itself(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/connections"
        headers = mutation_headers(session["csrf_token"])

        response = await client.post(base, json=bigquery_body(), headers=headers)
        assert response.status_code == 201, response.text
        created = response.json()["data"]
        assert created["kind"] == "bigquery"
        # The project is the one of the service account unless another is named.
        assert created["config"] == {"project_id": "acme-data", "location": None}
        built = harness.connectors.built[-1]
        assert built["kind"] == "bigquery"
        assert built["config"] == created["config"]
        assert json.loads(built["secret"]["service_account_json"])["private_key"] == PRIVATE_KEY
        url = f"{base}/{created['id']}"

        other = bigquery_body("Billing", {"project_id": "acme-billing", "location": "EU"})
        billed = await client.post(base, json=other, headers=headers)
        assert billed.status_code == 201, billed.text
        assert billed.json()["data"]["config"] == {"project_id": "acme-billing", "location": "EU"}

        harness.connectors.fail_with = ConnectorError("auth_failed")
        tested = await client.post(f"{url}/test", headers=headers)
        assert tested.json()["data"]["last_error_code"] == "auth_failed"
        refused = await client.post(base, json=bigquery_body("Third"), headers=headers)
        assert refused.status_code == 422
        assert refused.json()["error"]["reason"] == "auth_failed"
        harness.connectors.fail_with = None

        # Only the name can change here too.
        for patch in (
            {"name": "Other", "config": {"project_id": "someone-elses"}},
            {"name": "Other", "secret": {"service_account_json": key_file()}},
        ):
            assert (await client.patch(url, json=patch, headers=headers)).status_code == 422
        renamed = await client.patch(url, json={"name": "Main"}, headers=headers)
        assert renamed.json()["data"]["config"] == created["config"]

        listed = await client.get(base)
        answers = [response, billed, tested, refused, renamed, listed, await client.get(url)]
        for answer in answers:
            assert "PRIVATE KEY" not in answer.text
            assert "MIIEvQIBADANBgkq" not in answer.text
            assert "service_account_json" not in answer.text

    async with harness.factory() as db:
        row = await db.scalar(select(DataConnection).where(DataConnection.name == "Main"))
        assert "MIIEvQIBADANBgkq" not in row.secret_ciphertext
        stored = SecretBox(CONNECTION_KEY).open(row.secret_ciphertext)
        assert json.loads(stored["service_account_json"])["private_key"] == PRIVATE_KEY
        events = list(await db.scalars(select(AuditEvent)))
    assert "MIIEvQIBADANBgkq" not in json.dumps([event.details for event in events])
    details = {
        event.action: event.details for event in events if str(event.resource_id) == str(row.id)
    }
    assert details["connection.created"] == {
        "name": "Warehouse",
        "kind": "bigquery",
        "project_id": "acme-data",
    }
    assert details["connection.test_failed"] == {
        "kind": "bigquery",
        "project_id": "acme-data",
        "reason": "auth_failed",
    }


@pytest.mark.asyncio
async def test_a_connection_whose_engine_is_mysql_is_created_and_built_as_a_database(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/connections"
        headers = mutation_headers(session["csrf_token"])
        body = connection_body(name="Rfam", engine="mysql", port=3306)

        response = await client.post(base, json=body, headers=headers)
        assert response.status_code == 201, response.text
        created = response.json()["data"]
        assert created["kind"] == "database"
        assert created["config"] == {
            "engine": "mysql",
            "host": "db.example.com",
            "port": 3306,
            "database": "analytics",
            "username": "reader",
            "ssl": "require",
        }
        assert SECRET not in response.text
        built = harness.connectors.built[-1]
        assert (built["kind"], built["secret"]) == ("database", {"password": SECRET})
        assert built["config"]["engine"] == "mysql"

        # A public server may have no password at all, but there is always a database.
        open_to_all = {
            **body,
            "name": "Open",
            "config": {**body["config"], "username": "anonymous"},
            "secret": {},
        }
        assert (await client.post(base, json=open_to_all, headers=headers)).status_code == 201
        assert harness.connectors.built[-1]["secret"] == {"password": ""}

        attempts_before = harness.connectors.tests_started
        without_database = {**body, "name": "Bad", "config": {"host": "h.example.com"}}
        bad_bodies = [
            without_database,
            {**body, "name": "Bad", "config": {**body["config"], "database": ""}},
            {**body, "name": "Bad", "config": {**body["config"], "ssl": "prefer"}},
            {**body, "name": "Bad", "config": {**body["config"], "local_infile": True}},
            {**body, "name": "Bad", "config": {**body["config"], "host": "h.example.com:3306"}},
            {key: value for key, value in body.items() if key != "kind"},
        ]
        for bad in bad_bodies:
            refused = await client.post(base, json=bad, headers=headers)
            assert refused.status_code == 422, bad
            assert refused.json()["error"]["code"] == "VALIDATION_ERROR"
            fields = [issue["field"] for issue in refused.json()["error"]["details"]]
            assert not any(field.endswith(".name") for field in fields), bad
            assert SECRET not in refused.text
        assert harness.connectors.tests_started == attempts_before
