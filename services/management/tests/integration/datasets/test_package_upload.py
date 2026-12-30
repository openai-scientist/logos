import io
import json
import zipfile
from collections import Counter
from types import SimpleNamespace

import pytest

from management.datasets.relations import _read_sample_frame
from tests.helpers.datasets import upload_dataset
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


def test_relation_column_preserves_leading_zeroes(tmp_path):
    path = tmp_path / "keys.csv"
    path.write_text(" id \n001\n002\n003\n", encoding="utf-8")
    table = SimpleNamespace(row_count=3, column_names=["id"])
    frame = _read_sample_frame(path, table, Counter(["id"]), 3)
    assert frame["id"].tolist() == ["001", "002", "003"]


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
        assert [resource["logos:role"] for resource in inferred] == ["aside", "aside"]
        assert inferred[0]["schema"]["fields"][0] == {"name": "id", "type": "integer"}

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("one.csv", "id,x\n1,2\n")
            archive.writestr("two.csv", "id,y\n1,3\n")
        response = await client.post(
            url, files={"files": ("inferred.zip", buffer.getvalue())}, headers=headers
        )
        assert response.status_code == 201, response.text
        assert response.json()["data"]["descriptor"]["resources"][0]["logos:role"] == "aside"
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
        relations = {
            "resources": [
                {
                    "name": "main",
                    "path": "main.csv",
                    "schema": {
                        "fields": [],
                        "foreignKeys": [
                            {"fields": "id", "reference": {"resource": "lookup", "fields": "id"}}
                        ],
                    },
                },
                {"name": "lookup", "path": "lookup.csv"},
            ]
        }
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("datapackage.json", json.dumps(relations))
            archive.writestr("main.csv", "id,x\n1,2\n")
            archive.writestr("lookup.csv", "id,y\n9,3\n")
        response = await client.post(
            url, files={"files": ("relations.zip", buffer.getvalue())}, headers=headers
        )
        assert response.status_code == 201, response.text
        declared = response.json()["data"]["descriptor"]["resources"]
        assert [(item["logos:role"], item["logos:key"]) for item in declared] == [
            ("aside", None),
            ("aside", None),
        ]
        assert declared[0]["schema"]["foreignKeys"][0]["reference"]["resource"] == "lookup"
        relations["resources"][0]["schema"] = {"fields": []}
        relations["resources"][0]["logos:role"] = "primary"
        relations["resources"][1].update({"logos:role": "lookup", "logos:key": "id"})
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("datapackage.json", json.dumps(relations))
            archive.writestr("main.csv", "id,x\n1,2\n")
            archive.writestr("lookup.csv", "id,y\n1,3\n")
        response = await client.post(
            url, files={"files": ("roles.zip", buffer.getvalue())}, headers=headers
        )
        assert response.status_code == 201, response.text
        primary_schema = response.json()["data"]["descriptor"]["resources"][0]["schema"]
        assert "foreignKeys" not in primary_schema

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("../outside.csv", "id,x\n1,2\n")
        response = await client.post(
            url, files={"files": ("unsafe.zip", buffer.getvalue())}, headers=headers
        )
        assert response.status_code == 422
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for index in range(21):
                archive.writestr(f"{index}.csv", "id,x\n1,2\n")
        response = await client.post(
            url, files={"files": ("too-many.zip", buffer.getvalue())}, headers=headers
        )
        assert response.status_code == 422
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("one.csv", "id,x\n1,2\n")
        encrypted = bytearray(buffer.getvalue())
        encrypted[6] |= 1
        central = encrypted.index(b"PK\x01\x02")
        encrypted[central + 8] |= 1
        response = await client.post(
            url, files={"files": ("encrypted.zip", bytes(encrypted))}, headers=headers
        )
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_personal_columns_cover_every_package_resource(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        created = await upload_dataset(client, session, project["id"])
        base = f"{PROJECTS}/{project['id']}/datasets/{created.json()['data']['id']}"
        headers = mutation_headers(session["csrf_token"])
        uploaded = await client.post(
            base + "/versions/package",
            headers=headers,
            files=[
                ("files", ("main.csv", b"id,value\n1,2\n")),
                ("files", ("extra.csv", b"id,city\n1,Hanoi\n")),
            ],
        )
        assert uploaded.status_code == 201, uploaded.text
        version_id = uploaded.json()["data"]["id"]
        detail = await client.get(base + f"/versions/{version_id}")
        assert detail.status_code == 200
        assert "Hanoi" not in detail.text
        columns = await client.get(base + "/personal-columns")
        assert "city" in [column["column"] for column in columns.json()["data"]["columns"]]
        changed = await client.put(
            base + "/personal-columns",
            headers=headers,
            json={"columns": [{"column": "city", "personal": True}]},
        )
        assert changed.status_code == 200, changed.text
        preview = await client.get(base + f"/versions/{version_id}/resources/extra/preview")
        assert preview.status_code == 200, preview.text
        assert preview.json()["data"]["rows"][0][1] == "[REDACTED]"
        assert "no-store" in preview.headers["cache-control"]


@pytest.mark.asyncio
async def test_create_collection_atomic_for_files_zip_and_limits(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="collection@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])
        harness.settings.dataset_max_upload_bytes = 1024
        data = b"id,value\n" + b"1,largevalue\n" * 200
        response = await client.post(
            base + "/package",
            headers=headers,
            data={"name": "Collection"},
            files=[("files", ("one.csv", data)), ("files", ("two.csv", b"id,x\n1,2\n"))],
        )
        assert response.status_code == 201, response.text
        assert response.json()["meta"]["upload"]["outcome"] == "created_dataset"
        dataset = response.json()["data"]
        assert dataset["latest_version"]["layout"] == "package"
        versions = (await client.get(base + f"/{dataset['id']}/versions?kind=all")).json()["data"]
        assert len(versions) == 1 and versions[0]["layout"] == "package"
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("one.csv", "id,x\n1,2\n")
            zipped.writestr("two.csv", "id,y\n1,3\n")
        zipped_response = await client.post(
            base + "/package",
            headers=headers,
            data={"name": "Zipped"},
            files={"files": ("data.zip", archive.getvalue())},
        )
        assert zipped_response.status_code == 201, zipped_response.text
        before = len((await client.get(base)).json()["data"])
        invalid = await client.post(
            base + "/package",
            headers=headers,
            data={"name": "Invalid"},
            files={"files": ("bad.zip", b"not a zip")},
        )
        assert invalid.status_code == 422
        assert len((await client.get(base)).json()["data"]) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_create_collection_storage_failure_compensates(harness, cancel):
    import asyncio

    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="rollback@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])
        started = await client.post(
            base + "/package/progress", headers=headers, json={"files": ["one.csv", "two.csv"]}
        )
        progress_id = started.json()["data"]["id"]
        real_store = harness.app.state.file_store
        written = []

        class FailingStore:
            async def put(self, key, chunks):
                result = await real_store.put(key, chunks)
                written.append(key)
                if len(written) == 2:
                    if cancel:
                        raise asyncio.CancelledError()
                    raise OSError("synthetic storage failure")
                return result

            async def exists(self, key):
                return await real_store.exists(key)

            async def delete(self, key):
                await real_store.delete(key)

            def open(self, key):
                return real_store.open(key)

        harness.app.state.file_store = FailingStore()
        try:
            try:
                response = await client.post(
                    base + "/package",
                    headers=headers,
                    data={"name": "Broken", "progress_id": progress_id},
                    files=[
                        ("files", ("one.csv", b"id,x\n1,2\n")),
                        ("files", ("two.csv", b"id,y\n1,3\n")),
                    ],
                )
                assert response.status_code == 500
            except asyncio.CancelledError:
                assert cancel
        finally:
            harness.app.state.file_store = real_store
        assert written and all([not await real_store.exists(key) for key in written])
        assert (await client.get(base)).json()["data"] == []
        state = (await client.get(base + f"/package/progress/{progress_id}")).json()["data"]
        assert state["status"] == ("cancelled" if cancel else "failed")
        assert state["dataset_id"] is None and state["version_id"] is None
        assert all(f["status"] != "committed" for f in state["files"])
