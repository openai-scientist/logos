from uuid import UUID

import pytest
from pydantic import SecretStr
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, code, create_project
from tests.helpers.runners import DATASETS, RUNNER_KEY, bearer, create_runner, registration


def flat(response) -> tuple[int, str]:
    """Status and code of an internal route's error, which has no `error` envelope."""
    return response.status_code, response.json()["code"]


async def _signed_in_runner(harness: Harness, client, name="owner"):
    session = await login(harness, client, uid=name, email=f"{name}@example.com")
    project = await create_project(client, session)
    token = (await create_runner(client, session, project["id"])).json()["data"]["token"]
    return session, project, token


@pytest.mark.asyncio
async def test_a_runner_registers_a_new_dataset_and_a_new_version(harness: Harness) -> None:
    async with harness.client() as client:
        session, project, token = await _signed_in_runner(harness, client)
        base = f"{PROJECTS}/{project['id']}/datasets"

        first = await client.post(
            DATASETS, json=registration(disclosure="strict"), headers=bearer(token)
        )
        assert first.status_code == 201, first.text
        registered = first.json()
        assert registered["version_number"] == 1

        listed = (await client.get(base)).json()["data"]
        assert [item["name"] for item in listed] == ["Local survey"]
        version = listed[0]["latest_version"]
        assert version["id"] == registered["dataset_version_id"]
        assert (version["storage"], version["disclosure"]) == ("local", "strict")
        assert version["runner_id"] is not None
        assert version["sha256"] == "b" * 64 and version["row_count"] == 12
        assert (version["source_type"], version["size_bytes"]) == ("upload", 120)

        second = await client.post(
            DATASETS,
            json=registration(dataset_id=registered["dataset_id"], sha256="c" * 64, row_count=15),
            headers=bearer(token),
        )
        assert second.status_code == 201, second.text
        assert second.json()["dataset_id"] == registered["dataset_id"]
        assert second.json()["version_number"] == 2
        versions = (await client.get(f"{base}/{registered['dataset_id']}/versions")).json()["data"]
        assert [(item["version_number"], item["disclosure"]) for item in versions] == [
            (2, "standard"),
            (1, "strict"),
        ]

        async with harness.factory() as db:
            rows = list(await db.scalars(select(DatasetVersion)))
        assert {row.storage_key for row in rows} == {None}

        audit = await client.get("/api/v1/audit", params={"project_id": project["id"]})
        actions = {item["action"] for item in audit.json()["data"]}
        assert {"dataset.created", "dataset.version_added"} <= actions


@pytest.mark.asyncio
async def test_a_column_dictionary_is_kept_by_alias_and_refused_when_misaligned(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        _, _, token = await _signed_in_runner(harness, client)
        dictionary = {
            "unit_of_observation": "person",
            "columns": [
                {"alias": "v1", "kind": "identifier", "role": "exclude", "sensitivity": "personal"},
                {"alias": "v2", "kind": "continuous", "role": "outcome", "sensitivity": "none"},
            ],
        }
        # One column's real name was not shared: it arrives as its alias.
        body = registration(column_names=["v1", "score"], dictionary=dictionary)
        done = await client.post(DATASETS, json=body, headers=bearer(token))
        assert done.status_code == 201, done.text
        async with harness.factory() as db:
            version = await db.get(DatasetVersion, UUID(done.json()["dataset_version_id"]))
        assert version.column_names == ["v1", "score"]
        assert version.source_details == {"dictionary": dictionary}

        short = registration(
            name="Short", dictionary=dictionary | {"columns": dictionary["columns"][:1]}
        )
        refused = await client.post(DATASETS, json=short, headers=bearer(token))
        assert refused.status_code == 422, refused.text
        for bad in (
            {"alias": "age", "kind": "continuous", "role": "outcome", "sensitivity": "none"},
            {"alias": "v2", "kind": "free text", "role": "outcome", "sensitivity": "none"},
            {
                "alias": "v2",
                "kind": "continuous",
                "role": "outcome",
                "sensitivity": "none",
                "note": "x",
            },
        ):
            columns = [dictionary["columns"][0], bad]
            body = registration(name="Bad", dictionary=dictionary | {"columns": columns})
            refused = await client.post(DATASETS, json=body, headers=bearer(token))
            assert refused.status_code == 422, bad


@pytest.mark.asyncio
async def test_registration_refuses_other_projects_datasets_names_taken_and_other_callers(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session, project, token = await _signed_in_runner(harness, client)
        other = await create_project(client, session, name="Study B")
        foreign = (await upload_dataset(client, session, other["id"])).json()["data"]

        refused = await client.post(
            DATASETS, json=registration(dataset_id=foreign["id"]), headers=bearer(token)
        )
        assert flat(refused) == (404, "NOT_FOUND")
        garbled = await client.post(
            DATASETS, json=registration(dataset_id="nope"), headers=bearer(token)
        )
        assert flat(garbled) == (404, "NOT_FOUND")

        assert (
            await client.post(DATASETS, json=registration(), headers=bearer(token))
        ).status_code == 201
        taken = await client.post(
            DATASETS, json=registration(name="LOCAL survey"), headers=bearer(token)
        )
        assert flat(taken) == (409, "DATASET_NAME_EXISTS")
        short = await client.post(DATASETS, json=registration(name=" a "), headers=bearer(token))
        assert flat(short) == (422, "VALIDATION_ERROR")

        # Only a runner token registers a file: the cloud worker's key and no key are refused.
        harness.app.state.settings.runner_service_key = SecretStr(RUNNER_KEY["X-Service-Key"])
        service = await client.post(DATASETS, json=registration(name="Third"), headers=RUNNER_KEY)
        assert flat(service) == (403, "RUNNER_TOKEN_REQUIRED")
        anonymous = await client.post(DATASETS, json=registration(name="Third"))
        assert anonymous.status_code == 401


@pytest.mark.asyncio
async def test_a_local_version_has_no_file_to_download_or_preview(harness: Harness) -> None:
    async with harness.client() as client:
        session, project, token = await _signed_in_runner(harness, client)
        registered = (
            await client.post(DATASETS, json=registration(), headers=bearer(token))
        ).json()
        path = (
            f"{PROJECTS}/{project['id']}/datasets/{registered['dataset_id']}"
            f"/versions/{registered['dataset_version_id']}"
        )
        download = await client.get(f"{path}/download")
        assert code(download) == (409, "DATASET_IS_LOCAL")
        assert "own machine" in download.json()["message"]
        assert code(await client.get(f"{path}/preview")) == (409, "DATASET_IS_LOCAL")


@pytest.mark.asyncio
async def test_a_dataset_with_a_local_version_can_be_deleted(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session, project, token = await _signed_in_runner(harness, client)
        base = f"{PROJECTS}/{project['id']}/datasets"
        registered = (
            await client.post(DATASETS, json=registration(), headers=bearer(token))
        ).json()
        deleted = await client.delete(
            f"{base}/{registered['dataset_id']}", headers=mutation_headers(session["csrf_token"])
        )
        assert deleted.status_code == 200, deleted.text
        assert (await client.get(base)).json()["data"] == []
        async with harness.factory() as db:
            assert await db.scalar(select(DatasetVersion.id)) is None
