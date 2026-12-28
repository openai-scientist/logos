"""Project document indexing does not imply paper classification."""

from uuid import UUID

import httpx
from pydantic import SecretStr
from sqlalchemy import select

from management.papers import jobs
from management.papers.models import PaperIndex
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


async def test_index_lifecycle_and_permissions(harness):
    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("test-token")
    harness.app.state.papers_transport = httpx.MockTransport(lambda _: httpx.Response(415))
    async with harness.client() as http:
        auth = await login(harness, http, uid="doc-index", email="doc-index@example.com")
        headers = mutation_headers(auth["csrf_token"])
        project = await create_project(http, auth)
        base = f"{PROJECTS}/{project['id']}"
        upload = await http.post(
            f"{base}/files", files={"file": ("table.csv", b"name,value\na,1\n")}, headers=headers
        )
        item = upload.json()["data"]
        file_id = item["id"]
        assert item["index_supported"] is True and item["classification"] is None
        duplicate = await http.post(
            f"{base}/files", files={"file": ("table.csv", b"name,value\na,1\n")}, headers=headers
        )
        assert duplicate.json()["meta"]["duplicate"] is True
        listed = (await http.get(f"{base}/papers")).json()["data"]["items"]
        assert len(listed) == 1 and listed[0]["document_type"] == "document"
        assert (await http.get(f"{base}/papers/{file_id}/profile")).status_code == 404
        naming = await http.post(f"{base}/papers/{file_id}/name-suggestion", headers=headers)
        assert naming.status_code == 409
        assert naming.json()["error"]["code"] == "DOCUMENT_NOT_PAPER"
        assert await jobs.poll_once(harness.app.state)
        async with harness.factory() as db:
            row = await db.scalar(
                select(PaperIndex).where(PaperIndex.project_file_id == UUID(file_id))
            )
            assert row.status == "failed" and "415" in row.error
        assert not await jobs.poll_once(harness.app.state)
        assert (
            await http.post(f"{base}/papers/{file_id}/reindex", headers=headers)
        ).status_code == 202
        async with harness.client() as outsider:
            other = await login(harness, outsider, uid="doc-other", email="doc-other@example.com")
            denied = await outsider.post(
                f"{base}/papers/{file_id}/reindex", headers=mutation_headers(other["csrf_token"])
            )
            assert denied.status_code in (403, 404)
        assert (await http.delete(f"{base}/papers/{file_id}", headers=headers)).status_code == 200
        assert (await http.get(f"{base}/papers")).json()["data"]["items"] == []
        assert (
            await http.post(f"{base}/papers", json={"project_file_id": file_id}, headers=headers)
        ).status_code == 202
