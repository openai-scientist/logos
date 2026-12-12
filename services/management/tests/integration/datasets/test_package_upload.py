import io
import json
import zipfile
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd
import pyreadstat
import pytest
from sqlalchemy import select

from management.datasets.governance import versions_allowed
from management.datasets.models import DatasetVersion, DatasetVersionResource
from management.datasets.relations import _column
from management.identity.models import User
from management.research.models import ResearchRun
from tests.helpers.datasets import save, upload_dataset
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project
from tests.helpers.research import case_dict


def test_relation_column_preserves_leading_zeroes(tmp_path):
    path = tmp_path / "keys.csv"
    path.write_text(" id \n001\n002\n003\n", encoding="utf-8")
    assert _column(path, "id", 3).tolist() == ["001", "002", "003"]


@pytest.mark.parametrize("extension", ["xlsx", "sav", "dta"])
def test_relation_column_reads_supported_formats(tmp_path, extension):
    path = tmp_path / f"keys.{extension}"
    frame = pd.DataFrame({"id": [1, 2, 3], "other": [4, 5, 6]})
    if extension == "xlsx":
        frame.to_excel(path, index=False)
    elif extension == "sav":
        pyreadstat.write_sav(frame, str(path))
    else:
        pyreadstat.write_dta(frame, str(path))
    assert _column(path, "id", 2).tolist() == [1, 2]


@pytest.mark.asyncio
async def test_check_level_relation_is_not_applied(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        created = await upload_dataset(client, session, project["id"])
        base = f"{PROJECTS}/{project['id']}/datasets/{created.json()['data']['id']}/versions"
        main = "id,x\n" + "".join(f"{i},{i}\n" for i in range(10))
        lookup = "id,y\n" + "".join(f"{i},value{i}\n" for i in range(9))
        response = await client.post(
            base + "/package",
            headers=mutation_headers(session["csrf_token"]),
            files=[
                ("files", ("main.csv", main.encode())),
                ("files", ("lookup.csv", lookup.encode())),
            ],
        )
        assert response.status_code == 201, response.text
        data = response.json()["data"]
        entry = next(r for r in data["descriptor"]["resources"] if r["name"] == "lookup")
        assert entry["logos:role"] == "aside"
        suggested = await client.get(base + f"/{data['id']}/relations/suggest")
        suggestion = next(r for r in suggested.json()["data"]["resources"] if r["name"] == "lookup")
        assert (suggestion["confidence"], suggestion["coverage"]) == ("check", 0.9)


@pytest.mark.asyncio
async def test_detected_chain_and_reorder(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        created = await upload_dataset(client, session, project["id"])
        base = f"{PROJECTS}/{project['id']}/datasets/{created.json()['data']['id']}/versions"
        headers = mutation_headers(session["csrf_token"])
        content = {
            "items.csv": (
                "order_id,product_id,seller_id\n1,11,21\n1,12,21\n"
                "2,11,22\n2,12,22\n3,11,21\n3,12,22\n"
            ),
            "orders.csv": "order_id,customer_id\n1,31\n2,32\n3,33\n",
            "customers.csv": "customer_id,zip_code\n31,10\n32,20\n33,10\n",
            "products.csv": "product_id,category_name\n11,a\n12,b\n",
            "sellers.csv": "seller_id,city\n21,a\n22,b\n",
            "payments.csv": "order_id,amount\n1,5\n1,6\n2,7\n3,8\n",
            "reviews.csv": "order_id,rating\n1,5\n2,4\n2,3\n3,2\n",
            "geolocation.csv": "zip_code,latitude\n10,1\n10,2\n20,3\n20,4\n",
            "categories.csv": "category_name,english\na,A\nb,B\n",
        }
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zipped:
            for name, body in content.items():
                zipped.writestr(name, body)
        response = await client.post(
            base + "/package", headers=headers, files={"files": ("olist.zip", archive.getvalue())}
        )
        assert response.status_code == 201, response.text
        data = response.json()["data"]
        roles = {item["name"]: item["logos:role"] for item in data["descriptor"]["resources"]}
        assert set(roles.values()) == {"aside"}
        url = f"{base}/{data['id']}"
        response = await client.get(url)
        assert response.json()["data"]["combine"]["status"] == "unconfigured"
        response = await client.patch(
            url + "/package",
            headers=headers,
            json={
                "resources": [
                    {"name": "items", "role": "primary", "position": 0},
                    {"name": "customers", "role": "lookup", "key": "customer_id", "position": 1},
                    {"name": "orders", "role": "lookup", "key": "order_id", "position": 2},
                ]
            },
        )
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "PACKAGE_RELATION_AMBIGUOUS"
        response = await client.patch(
            url + "/package",
            headers=headers,
            json={
                "resources": [
                    {"name": "items", "role": "primary", "position": 0},
                    {"name": "orders", "role": "lookup", "key": "order_id", "position": 1},
                    {"name": "customers", "role": "lookup", "key": "customer_id", "position": 2},
                ]
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["data"]["combine"]["status"] == "ok"


@pytest.mark.asyncio
async def test_suggest_package_relations(harness, monkeypatch):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        created = await upload_dataset(client, session, project["id"])
        base = f"{PROJECTS}/{project['id']}/datasets/{created.json()['data']['id']}/versions"
        response = await client.post(
            base + "/package",
            headers=mutation_headers(session["csrf_token"]),
            files=[
                ("files", ("main.csv", b"id,x\n1,10\n1,20\n2,30\n")),
                ("files", ("lookup.csv", b"id,y\n1,a\n2,b\n")),
            ],
        )
        assert response.status_code == 201, response.text
        version = response.json()["data"]["id"]
        response = await client.get(f"{base}/{version}/relations/suggest")
        assert response.status_code == 200, response.text
        result = response.json()["data"]
        assert result["primary"] == "main"
        lookup = next(item for item in result["resources"] if item["name"] == "lookup")
        assert (lookup["role"], lookup["key"], lookup["coverage"]) == ("lookup", "id", 1.0)
        assert not result["sampled"]
        monkeypatch.setattr("management.datasets.relations.MAX_KEY_CELLS", 8)
        response = await client.get(f"{base}/{version}/relations/suggest")
        assert response.status_code == 200, response.text
        assert response.json()["data"]["sampled"]
        lookup = next(
            item for item in response.json()["data"]["resources"] if item["name"] == "lookup"
        )
        assert (lookup["role"], lookup["confidence"]) == ("lookup", "high")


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
                ("files", ("lookup.csv", b"id,y\n8,a\n8,b\n")),
            ],
        )
        assert response.status_code == 201, response.text
        package = response.json()["data"]
        version_id = package["id"]
        assert (package["layout"], package["resource_count"]) == ("package", 2)
        detail = (await client.get(base.rsplit("/versions", 1)[0])).json()["data"]
        assert (detail["latest_version"]["layout"], detail["latest_version"]["resource_count"]) == (
            "package",
            2,
        )
        versions = (await client.get(base + "?kind=all")).json()["data"]
        assert {(v["layout"], v["resource_count"]) for v in versions} == {
            ("package", 2),
            ("file", 1),
        }
        url = f"{base}/{version_id}"
        preview = await client.get(url + "/resources/main/preview?limit=1")
        assert preview.status_code == 200, preview.text
        assert preview.json()["data"]["rows"] == [["1", "2"]]
        download = await client.get(url + "/download")
        assert (
            download.status_code == 409 and download.json()["error"]["code"] == "USE_PACKAGE_EXPORT"
        )
        bulk = await client.post(
            base.rsplit("/versions", 1)[0].rsplit("/", 1)[0] + "/bulk-download",
            headers=headers,
            json={"dataset_ids": [detail["id"]]},
        )
        assert bulk.status_code == 409 and bulk.json()["error"]["code"] == "NOTHING_TO_DOWNLOAD"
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
        package_hash = response.json()["data"]["package_sha256"]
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
        exported = await client.get(url + "/export?format=datapackage")
        assert exported.status_code == 200, exported.text
        imported = await client.post(
            base + "/package",
            headers=headers,
            files={"files": ("export.zip", exported.content, "application/zip")},
        )
        assert imported.status_code == 201, imported.text
        assert imported.json()["data"]["package_sha256"] != package_hash
        assert imported.json()["data"]["combine"]["status"] == "unconfigured"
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
        async with harness.factory() as db:
            resource = await db.scalar(
                select(DatasetVersionResource).where(
                    DatasetVersionResource.version_id == UUID(version_id)
                )
            )
            resource_path = harness.app.state.file_store._path(resource.storage_key)
            original = resource_path.read_bytes()
            resource_path.write_bytes(b"corrupt")
        response = await client.get(url + "/export?format=datapackage")
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "PACKAGE_INTEGRITY_ERROR"
        resource_path.write_bytes(original)
        resource_path.unlink()
        missing = await client.get(url + "/preview")
        assert (
            missing.status_code == 409 and missing.json()["error"]["code"] == "DATASET_FILE_MISSING"
        )
        resource_path.write_bytes(original)
        async with harness.factory() as db:
            version = await db.get(DatasetVersion, UUID(version_id))
            descriptor_path = harness.app.state.file_store._path(version.descriptor_key)
            descriptor_path.write_bytes(b"corrupt")
        response = await client.get(url + "/export?format=datapackage")
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "PACKAGE_INTEGRITY_ERROR"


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


@pytest.mark.asyncio
async def test_package_upload_and_edit_follow_approval(harness):
    async with harness.client() as manager_client, harness.client() as researcher_client:
        manager = await login(harness, manager_client, uid="pm", email="pm@example.com")
        researcher = await login(harness, researcher_client, uid="res", email="res@example.com")
        project = await create_project(manager_client, manager)
        await save(manager_client, manager, project["id"], "data", approval="manager")
        await add_member(manager_client, manager, project["id"], "res@example.com", "researcher")
        created = await upload_dataset(manager_client, manager, project["id"])
        base = f"{PROJECTS}/{project['id']}/datasets/{created.json()['data']['id']}"
        headers = mutation_headers(researcher["csrf_token"])
        uploaded = await researcher_client.post(
            base + "/versions/package",
            headers=headers,
            files=[
                ("files", ("main.csv", b"id,x\n1,2\n")),
                ("files", ("aside.csv", b"id,y\n1,3\n")),
            ],
        )
        assert uploaded.status_code == 201, uploaded.text
        assert (await manager_client.get(base)).json()["data"]["approval"]["status"] == "pending"
        classification = await manager_client.post(
            base + "/classification",
            json={"level": "confidential"},
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert classification.status_code == 200, classification.text
        async with harness.factory() as db:
            assert not await versions_allowed(
                db, UUID(project["id"]), [UUID(uploaded.json()["data"]["id"])]
            )
        approved = await manager_client.post(
            base + "/approval",
            json={"decision": "approve"},
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert approved.status_code == 200
        edited = await researcher_client.patch(
            base + f"/versions/{uploaded.json()['data']['id']}/package",
            headers=headers,
            json={"metadata": {"title": "Revised"}},
        )
        assert edited.status_code == 200, edited.text
        assert (await manager_client.get(base)).json()["data"]["approval"]["status"] == "pending"


@pytest.mark.asyncio
async def test_package_upload_returns_resources_and_combine_and_detail_skips_file_store(
    harness, monkeypatch
):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        created = await upload_dataset(client, session, project["id"])
        base = f"{PROJECTS}/{project['id']}/datasets/{created.json()['data']['id']}/versions"
        headers = mutation_headers(session["csrf_token"])
        uploaded = await client.post(
            base + "/package",
            headers=headers,
            files=[
                ("files", ("main.csv", b"id,x\n1,10\n1,20\n2,30\n")),
                ("files", ("lookup.csv", b"id,y\n1,a\n2,b\n")),
            ],
        )
        assert uploaded.status_code == 201, uploaded.text
        upload_data = uploaded.json()["data"]
        version_id = upload_data["id"]
        assert len(upload_data["resources"]) == 2
        assert upload_data["combine"]["status"] == "unconfigured"
        assert upload_data["relations"] is None

        real_store = harness.app.state.file_store
        store_reads: list[str] = []

        class _SpyStore:
            def open(self, key: str):
                store_reads.append(key)
                return real_store.open(key)

            async def exists(self, key: str) -> bool:
                store_reads.append(key)
                return await real_store.exists(key)

            async def put(self, key: str, chunks):
                return await real_store.put(key, chunks)

            async def delete(self, key: str) -> None:
                await real_store.delete(key)

        harness.app.state.file_store = _SpyStore()
        try:
            detail = await client.get(f"{base}/{version_id}")
            assert detail.status_code == 200, detail.text
            assert detail.json()["data"]["resources"] == upload_data["resources"]
            assert detail.json()["data"]["combine"] == upload_data["combine"]
            assert store_reads == []

            suggested = await client.get(f"{base}/{version_id}/relations/suggest")
            assert suggested.status_code == 200, suggested.text
            assert suggested.json()["data"]["primary"] == "main"
            assert store_reads
            store_reads.clear()

            # PATCH recomputes combine only, never relation detection.
            async def _forbid_suggest(*_args, **_kwargs):
                raise AssertionError("PATCH must not run relation detection")

            monkeypatch.setattr("management.datasets.router.suggest_resources", _forbid_suggest)
            patched = await client.patch(
                f"{base}/{version_id}/package",
                headers=headers,
                json={
                    "resources": [
                        {"name": "main", "role": "primary"},
                        {"name": "lookup", "role": "aside"},
                    ]
                },
            )
            assert patched.status_code == 200, patched.text
            patched_combine = patched.json()["data"]["combine"]
            assert patched_combine["columns"] == ["id", "x"]
            assert patched_combine["parts"] == []

            # Detail and suggest after PATCH still do not touch file storage.
            store_reads.clear()
            detail_after = await client.get(f"{base}/{version_id}")
            assert detail_after.status_code == 200, detail_after.text
            assert detail_after.json()["data"]["combine"] == patched_combine
            assert store_reads == []

            suggested_after = await client.get(f"{base}/{version_id}/relations/suggest")
            assert suggested_after.status_code == 200, suggested_after.text
            assert suggested_after.json()["data"] == suggested.json()["data"]
            assert store_reads == []
        finally:
            harness.app.state.file_store = real_store


@pytest.mark.asyncio
async def test_package_limit_is_separate_and_errors_allow_cors(harness):
    async with harness.client() as client:
        session = await login(
            harness, client, uid="package-owner", email="package-owner@example.com"
        )
        project = await create_project(client, session)
        created = await upload_dataset(client, session, project["id"])
        url = f"{PROJECTS}/{project['id']}/datasets/{created.json()['data']['id']}/versions/package"
        harness.settings.dataset_max_upload_bytes = 1024
        harness.settings.dataset_package_max_upload_bytes = 5000
        origin = harness.settings.allowed_origins[0]
        headers = {**mutation_headers(session["csrf_token"]), "Origin": origin}
        csv = ("id,value\n" + "".join(f"{i},value\n" for i in range(200))).encode()
        assert len(csv) > harness.settings.dataset_max_upload_bytes
        accepted = await client.post(url, headers=headers, files={"files": ("data.csv", csv)})
        assert accepted.status_code == 201, accepted.text
        rejected = await client.post(
            url, headers=headers, files={"files": ("data.csv", b"x" * 5001)}
        )
        assert rejected.status_code == 413
        assert rejected.json()["error"]["code"] == "DATASET_TOO_LARGE"
        assert rejected.headers["access-control-allow-origin"] == origin
        middleware_rejection = await client.post(
            url, headers=headers, content=b"x" * (1_048_576 + 5001)
        )
        assert middleware_rejection.status_code == 413
        assert middleware_rejection.json()["error"]["code"] == "REQUEST_BODY_TOO_LARGE"
        assert middleware_rejection.headers["access-control-allow-origin"] == origin


async def test_collection_resource_checks_and_reconstruction(harness):
    from management.workspace.data.store import projections_of
    from tests.integration.workspace.helpers import study, workspace
    from tests.integration.workspace.test_workspace_eda import table
    from tests.integration.workspace.test_workspace_eda_gate import _job

    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        uploaded = await upload_dataset(client, s.session, s.project["id"])
        dataset_id = uploaded.json()["data"]["id"]
        base = f"{PROJECTS}/{s.project['id']}/datasets/{dataset_id}/versions"
        response = await client.post(
            base + "/package",
            headers=s.headers,
            files=[("files", ("bank.csv", table())), ("files", ("other.csv", b"id,x\n1,2\n2,3\n"))],
        )
        assert response.status_code == 201, response.text
        package = response.json()["data"]
        assert package["descriptor"]["logos:combination_confirmed"] is False
        assert all(r["role"] == "aside" for r in package["resources"])
        assert package["combine"]["status"] == "unconfigured"
        url = f"{s.base}/{ws['id']}/data"
        refused = await client.post(
            f"{url}/checks", json={"dataset_version_id": package["id"]}, headers=s.headers
        )
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "PACKAGE_RESOURCE_REQUIRED"
        checked = await client.post(
            f"{url}/checks",
            json={"dataset_version_id": package["id"], "resource_name": "bank"},
            headers=s.headers,
        )
        await _job(harness, client, url, checked)
        projections_of(harness.app.state).held.clear()
        schema = await client.get(
            f"{url}/schema", params={"dataset_version_id": package["id"], "resource_name": "bank"}
        )
        assert schema.status_code == 200, schema.text
        assert schema.json()["data"]["rows"] == 1200
        result = await client.get(f"{url}/findings", headers=s.headers)
        assert result.status_code == 200, result.text
        await _job(harness, client, url, await client.post(f"{url}/eda", headers=s.headers))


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


@pytest.mark.asyncio
async def test_create_collection_honors_same_name_policy(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="names@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])

        async def upload():
            return await client.post(
                base + "/package",
                headers=headers,
                data={"name": "Collection"},
                files={"files": ("one.csv", b"id,x\n1,2\n")},
            )

        first = await upload()
        assert first.status_code == 201, first.text
        second = await upload()
        assert second.status_code == 201, second.text
        assert second.json()["meta"]["upload"]["outcome"] == "created_version"
        assert second.json()["data"]["id"] == first.json()["data"]["id"]
        settings = await client.patch(
            f"{PROJECTS}/{project['id']}/settings/data",
            headers=headers,
            json={"version": 0, "values": {"same_name": "copy"}},
        )
        assert settings.status_code == 200, settings.text
        third = await upload()
        assert third.status_code == 201, third.text
        assert third.json()["meta"]["upload"]["outcome"] == "created_copy"
        assert third.json()["data"]["id"] != first.json()["data"]["id"]


@pytest.mark.asyncio
async def test_create_collection_requires_project_access(harness):
    async with harness.client() as owner_client, harness.client() as other_client:
        owner = await login(harness, owner_client, uid="owner", email="owner@example.com")
        other = await login(harness, other_client, uid="other", email="other@example.com")
        project = await create_project(owner_client, owner)
        base = f"{PROJECTS}/{project['id']}/datasets"
        refused = await other_client.post(
            base + "/package",
            headers=mutation_headers(other["csrf_token"]),
            data={"name": "Unauthorized"},
            files={"files": ("x.csv", b"id,x\n1,2\n")},
        )
        assert refused.status_code in (403, 404)
        assert (await owner_client.get(base)).json()["data"] == []


@pytest.mark.asyncio
async def test_collection_progress_is_per_file_and_committed_atomically(harness):
    import asyncio

    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="progress@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])
        started = await client.post(
            base + "/package/progress", headers=headers, json={"files": ["one.csv", "two.csv"]}
        )
        assert started.status_code == 201, started.text
        progress_id = started.json()["data"]["id"]
        real_store = harness.app.state.file_store
        second_started, release = asyncio.Event(), asyncio.Event()
        calls = 0

        class SlowStore:
            async def put(self, key, chunks):
                nonlocal calls
                calls += 1
                if calls == 2:
                    second_started.set()
                    await release.wait()
                return await real_store.put(key, chunks)

            async def exists(self, key):
                return await real_store.exists(key)

            async def delete(self, key):
                await real_store.delete(key)

            def open(self, key):
                return real_store.open(key)

        harness.app.state.file_store = SlowStore()
        try:
            upload = asyncio.create_task(
                client.post(
                    base + "/package",
                    headers=headers,
                    data={"name": "Progress collection", "progress_id": progress_id},
                    files=[
                        ("files", ("one.csv", b"id,x\n1,2\n")),
                        ("files", ("two.csv", b"id,y\n1,3\n")),
                    ],
                )
            )
            await asyncio.wait_for(second_started.wait(), timeout=10)
            current = await client.get(base + f"/package/progress/{progress_id}")
            assert current.status_code == 200, current.text
            state = current.json()["data"]
            assert state["status"] == "processing"
            assert [f["status"] for f in state["files"]] == ["stored_pending_commit", "saving"]
            assert state["dataset_id"] is None and state["version_id"] is None
            release.set()
            result = await upload
            assert result.status_code == 201, result.text
            final = (await client.get(base + f"/package/progress/{progress_id}")).json()["data"]
            assert final["status"] == "committed"
            assert [f["status"] for f in final["files"]] == ["committed", "committed"]
            assert final["dataset_id"] == result.json()["data"]["id"]
            assert final["version_id"] == result.json()["meta"]["upload"]["version_id"]
            replay = await client.post(
                base + "/package",
                headers=headers,
                data={"name": "Duplicate", "progress_id": progress_id},
                files=[
                    ("files", ("one.csv", b"id,x\n1,2\n")),
                    ("files", ("two.csv", b"id,y\n1,3\n")),
                ],
            )
            assert replay.status_code == 409
            assert replay.json()["error"]["code"] == "PROGRESS_ALREADY_USED"
        finally:
            release.set()
            harness.app.state.file_store = real_store


@pytest.mark.asyncio
async def test_collection_progress_is_owner_scoped_and_files_must_match(harness):
    async with harness.client() as owner_client, harness.client() as other_client:
        owner = await login(harness, owner_client, uid="owner", email="owner@example.com")
        await login(harness, other_client, uid="other", email="other@example.com")
        project = await create_project(owner_client, owner)
        await add_member(owner_client, owner, project["id"], "other@example.com", "researcher")
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(owner["csrf_token"])
        started = await owner_client.post(
            base + "/package/progress", headers=headers, json={"files": ["one.csv"]}
        )
        progress_id = started.json()["data"]["id"]
        denied = await other_client.get(base + f"/package/progress/{progress_id}")
        assert denied.status_code == 404
        mismatch = await owner_client.post(
            base + "/package",
            headers=headers,
            data={"name": "Mismatch", "progress_id": progress_id},
            files={"files": ("other.csv", b"id,x\n1,2\n")},
        )
        assert mismatch.status_code == 422
        assert mismatch.json()["error"]["code"] == "PROGRESS_FILES_MISMATCH"
        assert (await owner_client.get(base)).json()["data"] == []


@pytest.mark.asyncio
async def test_collection_progress_unknown_on_commit_error(harness, monkeypatch):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="unknown@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])
        started = await client.post(
            base + "/package/progress", headers=headers, json={"files": ["one.csv"]}
        )
        ident = started.json()["data"]["id"]

        async def commit_error(*args):
            raise OSError("synthetic ambiguous commit")

        monkeypatch.setattr("management.datasets.package._commit", commit_error)
        await client.post(
            base + "/package",
            headers=headers,
            data={"name": "Unknown", "progress_id": ident},
            files={"files": ("one.csv", b"id,x\n1,2\n")},
        )
        status = (await client.get(base + f"/package/progress/{ident}")).json()["data"]
        assert status["status"] == "unknown"
        assert status["files"][0]["status"] == "unknown"
        assert status["dataset_id"] is None and status["version_id"] is None


@pytest.mark.asyncio
async def test_collection_progress_marks_failing_file_and_rolls_back_others(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="invalid@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])
        started = await client.post(
            base + "/package/progress",
            headers=headers,
            json={"files": ["valid.csv", "invalid.csv"]},
        )
        ident = started.json()["data"]["id"]
        result = await client.post(
            base + "/package",
            headers=headers,
            data={"name": "Bad", "progress_id": ident},
            files=[
                ("files", ("valid.csv", b"id,x\n1,2\n")),
                ("files", ("invalid.csv", b"\xff\xfe")),
            ],
        )
        assert result.status_code == 422
        state = (await client.get(base + f"/package/progress/{ident}")).json()["data"]
        assert state["status"] == "failed"
        assert [f["status"] for f in state["files"]] == ["rolled_back", "failed"]
        assert (await client.get(base)).json()["data"] == []


@pytest.mark.asyncio
async def test_package_version_can_use_progress_token(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="versions@example.com")
        project = await create_project(client, session)
        dataset = (await upload_dataset(client, session, project["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])
        started = await client.post(
            base + "/package/progress", headers=headers, json={"files": ["table.csv"]}
        )
        ident = started.json()["data"]["id"]
        result = await client.post(
            base + f"/{dataset['id']}/versions/package",
            headers=headers,
            data={"progress_id": ident},
            files={"files": ("table.csv", b"id,x\n1,2\n")},
        )
        assert result.status_code == 201, result.text
        state = (await client.get(base + f"/package/progress/{ident}")).json()["data"]
        assert state["status"] == "committed"
        assert state["dataset_id"] == dataset["id"]
        assert state["version_id"] == result.json()["data"]["id"]


@pytest.mark.asyncio
async def test_collection_inspect_precedes_creation_and_never_stores(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="inspect", email="inspect@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])
        files = [
            ("files", ("orders.csv", b"id,x\n1,2\n1,3\n2,4\n")),
            ("files", ("lookup.csv", b"id,y\n1,a\n2,b\n")),
            ("files", ("unrelated.csv", b"other,z\n5,a\n6,b\n")),
        ]
        response = await client.post(base + "/package/inspect", headers=headers, files=files)
        assert response.status_code == 200, response.text
        result = response.json()["data"]
        assert result["method"] == "heuristic"
        assert result["counts"]["tables"] == 3
        assert result["counts"]["unlinked_tables"] == 1
        assert result["counts"]["suggested_relationships"] == 1
        assert len(result["resources"]) == 3
        assert (await client.get(base)).json()["data"] == []
        created = await client.post(
            base + "/package", headers=headers, data={"name": "Collection"}, files=files
        )
        assert created.status_code == 201, created.text
        assert created.json()["data"]["latest_version"]["layout"] == "package"
        version = created.json()["meta"]["upload"]["version_id"]
        dataset = created.json()["data"]["id"]
        detail = (await client.get(base + f"/{dataset}/versions/{version}")).json()["data"]
        assert detail["descriptor"]["logos:combination_confirmed"] is False
        assert all(resource["role"] == "aside" for resource in detail["resources"])


@pytest.mark.asyncio
async def test_collection_inspect_zip_limits_permissions_and_cleanup(
    harness, monkeypatch, tmp_path
):
    import tempfile

    from management.datasets import package as package_module

    original = tempfile.TemporaryDirectory
    directories = []

    def temporary(*args, **kwargs):
        kwargs["dir"] = tmp_path
        instance = original(*args, **kwargs)
        directories.append(instance.name)
        return instance

    monkeypatch.setattr(package_module.tempfile, "TemporaryDirectory", temporary)
    async with harness.client() as owner_client, harness.client() as other_client:
        owner = await login(harness, owner_client, uid="owner", email="owner@example.com")
        other = await login(harness, other_client, uid="other", email="other@example.com")
        project = await create_project(owner_client, owner)
        base = f"{PROJECTS}/{project['id']}/datasets"
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("one.csv", "id,x\n1,2\n")
            zipped.writestr("two.csv", "id,y\n1,3\n")
        denied = await other_client.post(
            base + "/package/inspect",
            headers=mutation_headers(other["csrf_token"]),
            files={"files": ("data.zip", archive.getvalue())},
        )
        assert denied.status_code in (403, 404)
        headers = mutation_headers(owner["csrf_token"])
        harness.settings.dataset_max_upload_bytes = 1024
        ok = await owner_client.post(
            base + "/package/inspect",
            headers=headers,
            files={"files": ("data.zip", archive.getvalue())},
        )
        assert ok.status_code == 200, ok.text
        assert len(ok.json()["data"]["resources"]) == 2
        assert directories and all(not Path(name).exists() for name in directories)
        harness.settings.dataset_package_max_upload_bytes = 1024
        rejected = await owner_client.post(
            base + "/package/inspect",
            headers=headers,
            files={"files": ("data.csv", b"x" * 1025)},
        )
        assert rejected.status_code == 413
        assert (await owner_client.get(base)).json()["data"] == []


@pytest.mark.asyncio
async def test_column_profiles_are_truthful_and_conservatively_scoped(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="profile", email="profile@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        changed = await client.patch(
            f"{PROJECTS}/{project['id']}/settings/data",
            headers=mutation_headers(session["csrf_token"]),
            json={"version": 0, "values": {"mask": False}},
        )
        assert changed.status_code == 200, changed.text
        uploaded = await upload_dataset(
            client,
            session,
            project["id"],
            name="Profile",
            content=b"value,group,email\n1,a,person@example.com\n2,a,other@example.com\n, b,\n",
            filename="profile.csv",
        )
        dataset = uploaded.json()["data"]
        version = dataset["latest_version"]["id"]
        response = await client.get(base + f"/{dataset['id']}/versions/{version}/profile")
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["method"] == "prefix" and data["sampled"] is False
        value, group, _email = data["columns"]
        assert (value["null_count"], value["valid_count"], value["distinct_count"]) == (1, 2, 2)
        assert value["numeric"]["min"] == 1 and value["numeric"]["max"] == 2
        assert sum(bucket["count"] for bucket in value["numeric"]["histogram"]) == 2
        assert group["kind"] == "categorical" and group["distinct_count"] == 2
        settings = await client.patch(
            f"{PROJECTS}/{project['id']}/settings/data",
            headers=mutation_headers(session["csrf_token"]),
            json={"version": 1, "values": {"pii": True, "mask": True}},
        )
        assert settings.status_code == 200, settings.text
        masked = await client.get(base + f"/{dataset['id']}/versions/{version}/profile")
        assert masked.status_code == 200, masked.text
        value, group, email = masked.json()["data"]["columns"]
        assert value["availability"] == group["availability"] == "available"
        assert value["numeric"]["mean"] == 1.5
        assert email["availability"] == "masked" and email["distinct_count"] is None
        assert email["categories"] == [] and email["numeric"] is None
        assert "person@example.com" not in masked.text


@pytest.mark.asyncio
async def test_collection_inspect_cleans_temporary_files_on_detection_error(
    harness, monkeypatch, tmp_path
):
    import tempfile

    from management.datasets import package as package_module

    original = tempfile.TemporaryDirectory
    directories = []

    def temporary(*args, **kwargs):
        kwargs["dir"] = tmp_path
        instance = original(*args, **kwargs)
        directories.append(instance.name)
        return instance

    def fail(_pairs):
        raise RuntimeError("synthetic detector failure")

    monkeypatch.setattr(package_module.tempfile, "TemporaryDirectory", temporary)
    monkeypatch.setattr(package_module, "suggest_files", fail)
    async with harness.client() as client:
        session = await login(harness, client, uid="inspect", email="inspect@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        failed = await client.post(
            base + "/package/inspect",
            headers=mutation_headers(session["csrf_token"]),
            files={"files": ("one.csv", b"id,x\n1,2\n")},
        )
        assert failed.status_code == 500
        assert directories and all(not Path(name).exists() for name in directories)
        assert (await client.get(base)).json()["data"] == []


@pytest.mark.asyncio
async def test_collection_resource_profile_requires_selection_and_respects_seal(
    harness, monkeypatch
):
    from management.datasets import holdings as holdings_module

    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="profile2@example.com")
        project = await create_project(client, session)
        headers = mutation_headers(session["csrf_token"])
        settings = await client.patch(
            f"{PROJECTS}/{project['id']}/settings/data",
            headers=headers,
            json={"version": 0, "values": {"mask": False}},
        )
        assert settings.status_code == 200
        base = f"{PROJECTS}/{project['id']}/datasets"
        created = await client.post(
            base + "/package",
            headers=headers,
            data={"name": "Package"},
            files={"files": ("items.csv", b"id,kind\n1,a\n2,b\n")},
        )
        assert created.status_code == 201, created.text
        dataset = created.json()["data"]["id"]
        version = created.json()["meta"]["upload"]["version_id"]
        url = base + f"/{dataset}/versions/{version}"
        assert (await client.get(url + "/profile")).status_code == 409
        profiled = await client.get(url + "/resources/items/profile")
        assert profiled.status_code == 200, profiled.text
        assert profiled.json()["data"]["resource_name"] == "items"
        assert profiled.json()["data"]["sample_rows"] == 2

        async def sealed(*args):
            return {version: holdings_module.Holding(sealed={uuid4(): "Workspace"})}

        monkeypatch.setattr(holdings_module, "holdings", sealed)
        refused = await client.get(url + "/resources/items/profile")
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "PROFILE_SEAL_RESTRICTED"


def test_inspect_counts_stack_links_and_unlinked_tables():
    from management.datasets.package import inspect_collection

    result = inspect_collection(
        [
            ("first.csv", b"id,value\n1,2\n"),
            ("second.csv", b"id,value\n3,4\n"),
            ("other.csv", b"other,flag\nx,yes\n"),
        ],
        100_000,
    )
    assert result["counts"]["suggested_stack_links"] == 1
    assert result["counts"]["suggested_relationships"] == 1
    assert result["counts"]["unlinked_tables"] == 1


@pytest.mark.asyncio
async def test_column_profile_denies_other_projects(harness):
    async with harness.client() as owner_client, harness.client() as outsider_client:
        owner = await login(harness, owner_client, uid="owner", email="owner-profile@example.com")
        await login(harness, outsider_client, uid="outsider", email="outsider-profile@example.com")
        project = await create_project(owner_client, owner)
        result = await upload_dataset(owner_client, owner, project["id"])
        dataset = result.json()["data"]
        version = dataset["latest_version"]["id"]
        url = f"{PROJECTS}/{project['id']}/datasets/{dataset['id']}/versions/{version}/profile"
        denied = await outsider_client.get(url)
        assert denied.status_code in (403, 404)
