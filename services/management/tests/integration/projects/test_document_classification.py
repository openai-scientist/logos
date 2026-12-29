"""Document suggestions are separate from the human paper decision."""

import asyncio
from uuid import UUID

import httpx
from pydantic import SecretStr
from sqlalchemy import select

from management.papers import jobs as paper_jobs
from management.papers.models import PaperIndex, PaperProfile
from management.projects import classification
from management.projects.models import DocumentClassification
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

TEXT = b"Research methodology and results require careful consideration. " * 4


async def test_suggestion_confirmation_and_reclassification_preserve_file_and_index(harness):
    async def classify(_state, _db, _filename, preview, *_whose):
        assert "methodology" in preview
        return "paper", "Research methods and results are present.", "model-test"

    harness.app.state.classify_document = classify
    async with harness.client() as http:
        auth = await login(harness, http, uid="class-owner", email="class@example.com")
        headers = mutation_headers(auth["csrf_token"])
        project = await create_project(http, auth)
        base = f"{PROJECTS}/{project['id']}"
        uploaded = await http.post(
            f"{base}/files", files={"file": ("notes.txt", TEXT)}, headers=headers
        )
        assert uploaded.status_code == 201
        item = uploaded.json()["data"]
        file_id = item["id"]
        assert item["classification"]["status"] == "queued"
        async with harness.factory() as db:
            index = await db.scalar(select(PaperIndex))
            assert index is not None and index.name_suggestion is None
        assert await classification.poll_once(harness.app.state)
        result = (await http.get(f"{base}/files/{file_id}/classification")).json()["data"]
        assert result["status"] == "suggested" and result["suggestion"] == "paper"
        assert result["confirmed_type"] is None and result["model"] == "model-test"
        # Confirmation is retained and queues indexing even when Papers is currently disabled.
        confirmed = await http.put(
            f"{base}/files/{file_id}/classification", json={"type": "paper"}, headers=headers
        )
        assert confirmed.status_code == 200
        async with harness.factory() as db:
            paper = await db.scalar(
                select(PaperIndex).where(PaperIndex.project_file_id == UUID(file_id))
            )
            assert paper.status == "queued"
            assert paper.name_suggestion == {"status": "pending", "attempts": 0}
        assert not await paper_jobs.poll_once(harness.app.state)
        harness.settings.papers_service_url = "http://papers.test"
        harness.settings.papers_service_token = SecretStr("test-token")
        harness.app.state.papers_transport = httpx.MockTransport(
            lambda _request: httpx.Response(
                202, json={"status": "queued", "pipeline_version": "v1"}
            )
        )
        assert await paper_jobs.poll_once(harness.app.state)
        async with harness.factory() as db:
            paper = await db.scalar(
                select(PaperIndex).where(PaperIndex.project_file_id == UUID(file_id))
            )
            db.add(
                PaperProfile(
                    project_file_id=paper.project_file_id,
                    sha256=paper.sha256,
                    edited_by=paper.created_by_user_id,
                    profile={"title": "My edited title"},
                    model="test",
                    prompt_version="1",
                )
            )
            await db.commit()
        other = await http.put(
            f"{base}/files/{file_id}/classification", json={"type": "other"}, headers=headers
        )
        assert other.status_code == 200 and other.json()["data"]["confirmed_type"] == "other"
        assert (await http.get(f"{base}/papers")).json()["data"]["items"][0][
            "document_type"
        ] == "document"
        selection = await http.post(
            f"{base}/explore/sessions", json={"paper_file_ids": [file_id]}, headers=headers
        )
        assert selection.status_code == 201
        forbidden = await http.post(
            f"{base}/papers", json={"project_file_id": file_id}, headers=headers
        )
        assert forbidden.status_code == 202
        assert (await http.get(f"{base}/papers/{file_id}/profile")).status_code == 404
        restored = await http.put(
            f"{base}/files/{file_id}/classification", json={"type": "paper"}, headers=headers
        )
        assert restored.status_code == 200
        assert (await http.get(f"{base}/papers")).json()["data"]["items"][0][
            "display_name"
        ] == "My edited title"
        async with harness.factory() as db:
            assert await db.scalar(
                select(PaperIndex.id).where(PaperIndex.project_file_id == UUID(file_id))
            )
        assert (await http.get(f"{base}/files/{file_id}/download")).status_code == 200
        async with harness.client() as outsider:
            outsider_auth = await login(
                harness, outsider, uid="outside-class", email="outside-class@example.com"
            )
            rejected = await outsider.put(
                f"{base}/files/{file_id}/classification",
                json={"type": "paper"},
                headers=mutation_headers(outsider_auth["csrf_token"]),
            )
            assert rejected.status_code in (403, 404)


async def test_classifier_retry_and_user_decision_are_independent(harness):
    started, release = asyncio.Event(), asyncio.Event()

    async def classify(*_args):
        started.set()
        await release.wait()
        return None, "Insufficient evidence.", "model-test"

    harness.app.state.classify_document = classify
    async with harness.client() as http:
        auth = await login(harness, http, uid="race-class", email="race-class@example.com")
        headers = mutation_headers(auth["csrf_token"])
        project = await create_project(http, auth)
        base = f"{PROJECTS}/{project['id']}"
        uploaded = await http.post(
            f"{base}/files", files={"file": ("notes.txt", TEXT)}, headers=headers
        )
        file_id = uploaded.json()["data"]["id"]
        task = asyncio.create_task(classification.poll_once(harness.app.state))
        await asyncio.wait_for(started.wait(), 5)
        assert (
            await http.put(
                f"{base}/files/{file_id}/classification", json={"type": "other"}, headers=headers
            )
        ).status_code == 200
        release.set()
        await task
        result = (await http.get(f"{base}/files/{file_id}/classification")).json()["data"]
        assert result["status"] == "uncertain" and result["confirmed_type"] == "other"


async def test_classifier_failure_exhausts_retry_and_is_explicit(harness):
    async def failing(*_args):
        raise RuntimeError("private provider details")

    harness.app.state.classify_document = failing
    async with harness.client() as http:
        auth = await login(harness, http, uid="fail-class", email="fail-class@example.com")
        headers = mutation_headers(auth["csrf_token"])
        project = await create_project(http, auth)
        base = f"{PROJECTS}/{project['id']}"
        uploaded = await http.post(
            f"{base}/files", files={"file": ("notes.txt", TEXT)}, headers=headers
        )
        file_id = uploaded.json()["data"]["id"]
        for attempt in range(3):
            assert await classification.poll_once(harness.app.state)
            async with harness.factory() as db:
                row = await db.get(DocumentClassification, UUID(file_id))
                assert row.attempts == attempt + 1
                row.next_run_at = None
                await db.commit()
        result = (await http.get(f"{base}/files/{file_id}/classification")).json()["data"]
        assert result["status"] == "failed" and result["suggestion"] is None
        assert "private provider details" not in result["error"]
        retried = await http.post(f"{base}/files/{file_id}/classification/suggest", headers=headers)
        assert retried.status_code == 202 and retried.json()["data"]["status"] == "queued"


async def test_legacy_index_is_not_relabelled_or_processed_before_confirmation(harness):
    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("test-token")
    async with harness.client() as http:
        auth = await login(harness, http, uid="legacy-class", email="legacy-class@example.com")
        headers = mutation_headers(auth["csrf_token"])
        project = await create_project(http, auth)
        base = f"{PROJECTS}/{project['id']}"
        uploaded = await http.post(
            f"{base}/files", files={"file": ("legacy.txt", TEXT)}, headers=headers
        )
        file_id = uploaded.json()["data"]["id"]
        async with harness.factory() as db:
            decision = await db.get(DocumentClassification, UUID(file_id))
            await db.delete(decision)
            await db.commit()
        state = (await http.get(f"{base}/files/{file_id}/classification")).json()["data"]
        assert state["status"] == "not_requested" and state["legacy_indexed"] is True
        assert state["confirmed_type"] is None
        assert not await paper_jobs.profile_once(harness.app.state)
        confirmed = await http.put(
            f"{base}/files/{file_id}/classification", json={"type": "other"}, headers=headers
        )
        assert confirmed.status_code == 200
        async with harness.factory() as db:
            assert await db.scalar(
                select(PaperIndex.id).where(PaperIndex.project_file_id == UUID(file_id))
            )
