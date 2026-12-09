import io
import json
import zipfile
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.identity.models import User
from management.research.models import ResearchRun
from tests.helpers.datasets import upload_dataset
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import case_dict


@pytest.mark.asyncio
async def test_upload_package_files_and_described_zip(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        created = await upload_dataset(client, session, project["id"])
        dataset = created.json()["data"]
        url = f"{PROJECTS}/{project['id']}/datasets/{dataset['id']}/versions/package"
        headers = mutation_headers(session["csrf_token"])
        response = await client.post(
            url,
            files=[
                ("files", ("one.csv", b"id,x\n1,2\n", "text/csv")),
                ("files", ("two.csv", b"id,y\n1,3\n", "text/csv")),
            ],
            headers=headers,
        )
        assert response.status_code == 201, response.text
        inferred = response.json()["data"]["descriptor"]["resources"]
        assert [resource["logos:role"] for resource in inferred] == ["primary", "aside"]

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("one.csv", "id,x\n1,2\n")
            archive.writestr("two.csv", "id,y\n1,3\n")
        response = await client.post(
            url, files={"files": ("inferred.zip", buffer.getvalue())}, headers=headers
        )
        assert response.status_code == 201, response.text
        assert response.json()["data"]["descriptor"]["resources"][0]["logos:role"] == "primary"
        descriptor = {"title": "Test", "resources": [{"name": "main", "path": "one.csv"}]}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("datapackage.json", json.dumps(descriptor))
            archive.writestr("one.csv", "id,x\n1,2\n")
        response = await client.post(
            url, files={"files": ("data.zip", buffer.getvalue())}, headers=headers
        )
        assert response.status_code == 201, response.text
        assert response.json()["data"]["layout"] == "package"
        assert response.json()["data"]["descriptor"]["title"] == "Test"

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("dataset-metadata.json", json.dumps(descriptor))
            archive.writestr("one.csv", "id,x\n1,2\n")
        response = await client.post(
            url, files={"files": ("kaggle.zip", buffer.getvalue())}, headers=headers
        )
        assert response.status_code == 201, response.text
        assert response.json()["data"]["descriptor"]["resources"][0]["name"] == "main"

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("../outside.csv", "id,x\n1,2\n")
        response = await client.post(
            url, files={"files": ("unsafe.zip", buffer.getvalue())}, headers=headers
        )
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_patch_package_and_preview(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        created = await upload_dataset(client, session, project["id"])
        base = f"{PROJECTS}/{project['id']}/datasets/{created.json()['data']['id']}/versions"
        headers = mutation_headers(session["csrf_token"])
        response = await client.post(
            base + "/package",
            headers=headers,
            files=[
                ("files", ("main.csv", b"id,x\n1,2\n2,3\n")),
                ("files", ("lookup.csv", b"id,y\n1,a\n1,b\n")),
            ],
        )
        assert response.status_code == 201, response.text
        version_id = response.json()["data"]["id"]
        url = f"{base}/{version_id}"
        response = await client.patch(
            url + "/package",
            headers=headers,
            json={
                "resources": [
                    {"name": "main", "role": "primary"},
                    {"name": "lookup", "role": "lookup", "key": "id"},
                ]
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["data"]["combine"]["reason"] == "lookup_key_not_unique"
        async with harness.factory() as db:
            version = await db.get(DatasetVersion, UUID(version_id))
            assert version.descriptor_key.endswith(f"/descriptors/{version.package_sha256}.json")
            assert version.storage_key == version.descriptor_key
        response = await client.get(url)
        assert response.status_code == 200
        assert response.json()["data"]["resources"][1]["key"] == "id"
        response = await client.get(url + "/resources/main/preview?limit=1")
        assert response.status_code == 200, response.text
        assert len(response.json()["data"]["rows"]) == 1
        assert (await client.get(url + "/resources/main/preview?limit=501")).status_code == 422
        async with harness.factory() as db:
            owner = await db.scalar(select(User).where(User.email == "owner@example.com"))
            db.add(
                ResearchRun(
                    id=uuid4(),
                    project_id=UUID(project["id"]),
                    created_by_user_id=owner.id,
                    dataset_version_id=UUID(version_id),
                    research_case=case_dict(),
                    token_budget=100000,
                    status="completed",
                )
            )
            await db.commit()
        response = await client.patch(
            url + "/package", headers=headers, json={"metadata": {"title": "Changed"}}
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "PACKAGE_IN_USE"
