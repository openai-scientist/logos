"""Project document indexing does not imply paper classification."""

from types import SimpleNamespace
from uuid import UUID

import httpx
from pydantic import SecretStr
from sqlalchemy import select

from management.papers import jobs, service
from management.papers.models import PaperIndex
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


def test_supported_document_suffix_and_size():
    def supported(name, size):
        suffix = name.lower().rsplit(".", 1)[-1]
        kind = {"csv": "csv", "tsv": "csv", "xlsx": "excel", "xls": "excel"}.get(suffix, "text")
        return service.index_supported(
            SimpleNamespace(original_filename=name, size_bytes=size, kind=kind)
        )

    assert supported("data.CSV", 5 * 1024 * 1024)
    assert supported("data.tsv", 12)
    assert supported("data.xlsx", 12)
    assert not supported("data.xlsx", 5 * 1024 * 1024 + 1)
    assert not supported("data.xls", 12)
    assert supported("notes.txt", 20 * 1024 * 1024)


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


async def test_paused_legacy_job_is_resubmitted(harness):
    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("test-token")
    calls = []

    def respond(request):
        calls.append(request.method)
        return httpx.Response(
            200, json={"status": "paused" if request.method == "GET" else "queued"}
        )

    harness.app.state.papers_transport = httpx.MockTransport(respond)
    async with harness.client() as http:
        auth = await login(harness, http, uid="doc-paused", email="doc-paused@example.com")
        project = await create_project(http, auth)
        headers = mutation_headers(auth["csrf_token"])
        uploaded = await http.post(
            f"{PROJECTS}/{project['id']}/files",
            files={"file": ("notes.txt", b"A document")},
            headers=headers,
        )
        file_id = UUID(uploaded.json()["data"]["id"])
        async with harness.factory() as db:
            row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == file_id))
            row.status = "parsing"
            await db.commit()
        assert await jobs.poll_once(harness.app.state)
        async with harness.factory() as db:
            row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == file_id))
            assert row.status == "queued"
            row.next_run_at = None
            await db.commit()
        assert await jobs.poll_once(harness.app.state)
        assert calls == ["GET", "POST"]


async def test_who_added_documents_hears_once_that_they_were_read(harness):
    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("test-token")
    said = {"status": "searchable", "chunk_count": 1}
    harness.app.state.papers_transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json=said)
    )
    async with harness.client() as http:
        auth = await login(harness, http, uid="doc-read", email="doc-read@example.com")
        project = await create_project(http, auth)
        headers = mutation_headers(auth["csrf_token"])
        base = f"{PROJECTS}/{project['id']}"

        async def add(name: str) -> str:
            files = {"file": (name, name.encode())}
            made = await http.post(f"{base}/files", files=files, headers=headers)
            assert await jobs.poll_once(harness.app.state)
            return made.json()["data"]["id"]

        async def notes() -> list[str]:
            items = (await http.get("/api/v1/notifications")).json()["data"]
            return sorted(n["note"] for n in items if n["kind"] == "documents_read")

        first = await add("one.txt")
        assert await notes() == ["ready: 1: one.txt"]
        await add("two - draft.txt")
        assert await notes() == ["ready: 2: two - draft.txt"]  # one notice for both
        said["status"], said["error"] = "failed", "No text was found"
        await add("three.txt")
        assert await notes() == ["failed: 1: three.txt", "ready: 2: two - draft.txt"]
        # reading a document again is no news
        said["status"] = "searchable"
        again = await http.post(f"{base}/papers/{first}/reindex", headers=headers)
        assert again.status_code == 202
        assert await jobs.poll_once(harness.app.state)
        assert await notes() == ["failed: 1: three.txt", "ready: 2: two - draft.txt"]
