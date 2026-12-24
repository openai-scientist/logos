import asyncio
import hashlib
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.papers.models import PaperProfile
from management.projects.models import DocumentClassification, ProjectFile
from tests.helpers.harness import ORIGIN, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project
from tests.integration.db.test_postgres_invariants import postgres_harness  # noqa: F401

PDF = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"
CSV = b"student_id,score\n1,70\n"
XLSX = b"PK\x03\x04" + b"\x00" * 26
XLS = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 24
TXT = "Prénom: the first name of the student.\n".encode()
MD = b"# Codebook\n\n- score: exam score, 0 to 100\n"


@pytest.mark.db
@pytest.mark.asyncio
async def test_concurrent_duplicate_uploads(postgres_harness: Harness, tmp_path) -> None:  # noqa: F811
    async with postgres_harness.client() as client:
        session = await login(postgres_harness, client, uid="race", email="race@example.com")
        project = await create_project(client, session)
        results = await asyncio.gather(
            upload_file(client, session, project["id"], "one.pdf", PDF),
            upload_file(client, session, project["id"], "two.pdf", PDF),
        )
        assert [result.status_code for result in results] == [201, 201]
        assert sorted(result.json()["meta"]["duplicate"] for result in results) == [False, True]
        assert len({result.json()["data"]["id"] for result in results}) == 1
        assert len(list((tmp_path / "storage").rglob("original.pdf"))) == 1
        async with postgres_harness.factory() as db:
            assert len((await db.scalars(select(ProjectFile))).all()) == 1
            assert len((await db.scalars(select(DocumentClassification))).all()) == 1


@pytest.mark.asyncio
async def test_duplicate_upload_and_existing_duplicates(harness: Harness, tmp_path) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="dup-owner", email="dup@example.com")
        project = await create_project(client, session)
        other = await create_project(client, session, name="Other project")
        first = await upload_file(client, session, project["id"], "first.pdf", PDF)
        repeated = await upload_file(client, session, project["id"], "renamed.pdf", PDF)
        separate = await upload_file(client, session, other["id"], "other.pdf", PDF)
        assert first.json()["meta"]["duplicate"] is False
        assert repeated.json()["meta"]["duplicate"] is True
        assert repeated.json()["data"]["id"] == first.json()["data"]["id"]
        assert repeated.json()["data"]["filename"] == "first.pdf"
        assert separate.json()["meta"]["duplicate"] is False
        assert separate.json()["data"]["id"] != first.json()["data"]["id"]
        assert len(list((tmp_path / "storage").rglob("original.pdf"))) == 2

        async with harness.factory() as db:
            original = await db.get(ProjectFile, UUID(first.json()["data"]["id"]))
            legacy = ProjectFile(
                id=uuid4(),
                project_id=original.project_id,
                kind=original.kind,
                original_filename="legacy.pdf",
                content_type=original.content_type,
                storage_key="legacy-key",
                size_bytes=original.size_bytes,
                sha256=original.sha256,
                created_by_user_id=original.created_by_user_id,
            )
            db.add(legacy)
            db.add(
                PaperProfile(
                    project_file_id=original.id,
                    sha256=original.sha256,
                    profile={"title": "Distinctive research title"},
                    model="test",
                    prompt_version="1",
                )
            )
            await db.commit()
            classifications = (await db.scalars(select(DocumentClassification))).all()
            assert len(classifications) == 2  # One per actual upload, none for reuse.

        base = f"{PROJECTS}/{project['id']}/files"
        page = (await client.get(base, params={"limit": 1})).json()
        assert page["meta"]["pagination"]["total"] == 2
        assert page["data"][0]["duplicate"] is True
        found = (await client.get(base, params={"q": "distinctive research"})).json()
        assert [item["id"] for item in found["data"]] == [first.json()["data"]["id"]]
        assert found["data"][0]["duplicate"] is True


async def upload_file(
    client: AsyncClient, session: dict, project_id: str, filename: str, content: bytes
):
    return await client.post(
        f"{PROJECTS}/{project_id}/files",
        # The client's content type is deliberately wrong: the server decides from the name.
        files={"file": (filename, content, "application/octet-stream")},
        headers=mutation_headers(session["csrf_token"]),
    )


@pytest.mark.asyncio
async def test_upload_list_download_and_delete(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/files"

        created = {}
        for filename, content in (
            ("Résumé.pdf", PDF),
            ("scores.csv", CSV),
            ("Budget.XLSX", XLSX),
            ("legacy.xls", XLS),
            ("codebook.txt", TXT),
            ("README.MD", MD),
        ):
            response = await upload_file(client, session, project["id"], filename, content)
            assert response.status_code == 201, response.text
            created[filename] = response.json()["data"]

        assert created["codebook.txt"]["kind"] == created["README.MD"]["kind"] == "text"
        assert created["codebook.txt"]["content_type"] == "text/plain; charset=utf-8"
        assert created["README.MD"]["content_type"] == "text/markdown; charset=utf-8"
        # Text is checked as UTF-8 with no NUL byte, and any other type is still refused.
        for filename, content, status, code in (
            ("latin.txt", "café".encode("latin-1"), 422, "INVALID_FILE"),
            ("nul.md", b"a\x00b", 422, "INVALID_FILE"),
            ("blank.txt", b"", 422, "EMPTY_FILE"),
            ("notes.rtf", TXT, 415, "UNSUPPORTED_FILE_TYPE"),
        ):
            refused = await upload_file(client, session, project["id"], filename, content)
            assert (refused.status_code, refused.json()["error"]["code"]) == (status, code)

        pdf = created["Résumé.pdf"]
        assert pdf["kind"] == "pdf"
        assert pdf["content_type"] == "application/pdf"
        assert pdf["size_bytes"] == len(PDF)
        assert pdf["sha256"] == hashlib.sha256(PDF).hexdigest()
        assert created["Budget.XLSX"]["kind"] == created["legacy.xls"]["kind"] == "excel"
        assert created["scores.csv"]["content_type"] == "text/csv; charset=utf-8"

        listed = await client.get(base)
        assert listed.json()["meta"]["pagination"]["total"] == 6
        excel = await client.get(base, params={"kind": "excel"})
        assert sorted(item["filename"] for item in excel.json()["data"]) == [
            "Budget.XLSX",
            "legacy.xls",
        ]
        found = await client.get(base, params={"q": "SCORE"})
        assert [item["filename"] for item in found.json()["data"]] == ["scores.csv"]
        assert (await client.get(base, params={"kind": "word"})).status_code == 422

        download = await client.get(f"{base}/{pdf['id']}/download")
        assert download.status_code == 200
        assert download.content == PDF
        assert download.headers["content-type"] == "application/pdf"
        assert download.headers["content-length"] == str(len(PDF))
        assert download.headers["content-disposition"].startswith("attachment;")
        assert download.headers["x-content-type-options"] == "nosniff"

        storage_key = f"projects/{project['id']}/files/{pdf['id']}/original.pdf"
        assert await harness.app.state.file_store.exists(storage_key)
        missing_csrf = await client.delete(f"{base}/{pdf['id']}", headers={"Origin": ORIGIN})
        assert missing_csrf.status_code == 403
        deleted = await client.delete(
            f"{base}/{pdf['id']}", headers=mutation_headers(session["csrf_token"])
        )
        assert deleted.status_code == 200, deleted.text
        assert not await harness.app.state.file_store.exists(storage_key)
        assert (await client.get(f"{base}/{pdf['id']}/download")).status_code == 404
        assert (await client.get(base)).json()["meta"]["pagination"]["total"] == 5
        again = await client.delete(
            f"{base}/{pdf['id']}", headers=mutation_headers(session["csrf_token"])
        )
        assert again.status_code == 404

    async with harness.factory() as db:
        actions = (
            await db.scalars(select(AuditEvent.action).where(AuditEvent.resource_id == pdf["id"]))
        ).all()
    # The download is a delivery of the file and is audited too.
    assert sorted(actions) == ["data.delivered", "project_file.deleted", "project_file.uploaded"]


@pytest.mark.asyncio
async def test_file_access_follows_project_roles(harness: Harness) -> None:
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
        base = f"{PROJECTS}/{project['id']}/files"

        uploaded = await upload_file(researcher_client, researcher, project["id"], "a.pdf", PDF)
        assert uploaded.status_code == 201, uploaded.text
        file_id = uploaded.json()["data"]["id"]
        download_url = f"{base}/{file_id}/download"

        # A Reviewer reads but neither uploads nor deletes.
        denied = await upload_file(reviewer_client, reviewer, project["id"], "b.pdf", PDF)
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "ROLE_REQUIRED"
        denied = await reviewer_client.delete(
            f"{base}/{file_id}", headers=mutation_headers(reviewer["csrf_token"])
        )
        assert denied.status_code == 403
        assert (await reviewer_client.get(base)).status_code == 200
        assert (await reviewer_client.get(download_url)).content == PDF

        assert (await outsider_client.get(base)).status_code == 404
        assert (await outsider_client.get(download_url)).status_code == 404
        hidden = await upload_file(outsider_client, outsider, project["id"], "c.pdf", PDF)
        assert hidden.status_code == 404

        # A file is only reachable through its own project.
        other_project = await create_project(outsider_client, outsider, name="Elsewhere")
        crossed = await outsider_client.get(
            f"{PROJECTS}/{other_project['id']}/files/{file_id}/download"
        )
        assert crossed.status_code == 404
        crossed = await outsider_client.delete(
            f"{PROJECTS}/{other_project['id']}/files/{file_id}",
            headers=mutation_headers(outsider["csrf_token"]),
        )
        assert crossed.status_code == 404

        archived = await manager_client.post(
            f"{PROJECTS}/{project['id']}/archive",
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert archived.status_code == 200
        for blocked in (
            await upload_file(manager_client, manager, project["id"], "late.pdf", PDF),
            await manager_client.delete(
                f"{base}/{file_id}", headers=mutation_headers(manager["csrf_token"])
            ),
        ):
            assert blocked.status_code == 409
            assert blocked.json()["error"]["code"] == "PROJECT_ARCHIVED"
        assert (await manager_client.get(download_url)).status_code == 200
