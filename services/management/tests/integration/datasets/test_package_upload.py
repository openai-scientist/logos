import io
import json
import zipfile

import pytest

from tests.helpers.datasets import upload_dataset
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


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
