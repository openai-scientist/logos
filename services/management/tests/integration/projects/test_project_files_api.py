import asyncio

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from management.projects.models import DocumentClassification, ProjectFile
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project
from tests.integration.db.test_postgres_invariants import postgres_harness  # noqa: F401

PDF = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"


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
