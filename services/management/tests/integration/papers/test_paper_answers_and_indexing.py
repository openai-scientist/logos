"""Answers from a project's papers, with their evidence and source scope, and the indexing that
feeds them: a legal hold pauses it, a late delivery does not undo a reindex. The paper service is a
fake."""

import asyncio
import hashlib
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
from pydantic import SecretStr

from management.core.errors import APIError
from management.explore import paper_answers
from management.papers import jobs, profiles
from management.papers.jobs import poll_once, profile_once
from management.papers.models import PaperIndex
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

PDF = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"
SHA = hashlib.sha256(PDF).hexdigest()


async def test_paper_answer_evidence_and_source_scope(harness, monkeypatch):
    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("test-token")

    async def fake_http(request):
        assert request.headers["x-papers-token"] == "test-token"
        if request.url.path == "/index":
            return httpx.Response(202, json={"status": "queued", "pipeline_version": "v1"})
        if request.url.path.startswith("/index/"):
            return httpx.Response(
                200,
                json={
                    "status": "searchable",
                    "chunk_count": 1,
                    "sha256": SHA,
                    "pipeline_version": "v1",
                },
            )
        if request.url.path == "/retrieve":
            body = json.loads(request.content)
            file_id = body["file_ids"][0]
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "file_id": file_id,
                            "sha256": SHA,
                            "pipeline_version": "v1",
                            "chunk_id": "chunk-1",
                            "content": "The score is 78.4.",
                            "score": 0.03,
                            "page": 1,
                            "bboxes": [[1, 1, 2, 30, 40]],
                            "page_width": 612,
                            "page_height": 792,
                            "headings": ["Results"],
                        }
                    ]
                },
            )
        return httpx.Response(404)

    harness.app.state.papers_transport = httpx.MockTransport(fake_http)

    async def model(*_args):
        return SimpleNamespace(model="test-model")

    async def complete(*_args, **_kwargs):
        if _args[-2].startswith("Verify each claim"):
            claims = json.loads(_args[-1])["claims"]
            return json.dumps(
                {
                    "claims": [
                        {
                            "id": claim["id"],
                            "status": "supported",
                            "spans": ["1:0"],
                        }
                        for claim in claims
                    ]
                }
            )
        if "Show a table" in _args[-1]:
            return (
                "| Claim [1] | Evidence [1] |\n|---|---|\n"
                "| Retrieved paper excerpt [1] | The score is 78.4 [1] |"
            )
        return "The score is 78.4 [1]."

    monkeypatch.setattr(paper_answers.formulator, "model", model)
    monkeypatch.setattr(paper_answers, "complete", complete)

    async def generate(*_args):
        return profiles.Profile(
            title="Original", authors=["Author"], topics=["retrieval"], summary="A paper."
        ), "test-model"

    async def embed(*_args):
        pass

    harness.app.state.generate_paper_profile = generate
    monkeypatch.setattr(profiles, "embed", embed)
    async with harness.client() as http:
        auth = await login(harness, http, uid="paper-owner", email="paper@example.com")
        headers = mutation_headers(auth["csrf_token"])
        project = await create_project(http, auth)
        other = await create_project(http, auth)
        base = f"{PROJECTS}/{project['id']}"
        uploaded = await http.post(
            f"{base}/files", files={"file": ("paper.pdf", PDF)}, headers=headers
        )
        assert uploaded.status_code == 201, uploaded.text
        file_id = uploaded.json()["data"]["id"]
        assert (
            await http.put(
                f"{base}/files/{file_id}/classification", json={"type": "paper"}, headers=headers
            )
        ).status_code == 200
        queued = (await http.get(f"{base}/papers")).json()["data"]["items"][0]
        assert queued["name_suggestion"]["status"] == "pending"
        assert await poll_once(harness.app.state)
        async with harness.factory() as db:
            from sqlalchemy import select

            row = await db.scalar(
                select(PaperIndex).where(PaperIndex.project_file_id == UUID(file_id))
            )
            row.next_run_at = None
            await db.commit()
        assert await poll_once(harness.app.state)
        listed = (await http.get(f"{base}/papers")).json()["data"]
        assert listed["items"][0]["status"] == "searchable"
        assert await profile_once(harness.app.state)
        profile = await http.get(f"{base}/papers/{file_id}/profile")
        assert profile.status_code == 200
        edited = {"title": "Edited title", "field": None}
        response = await http.patch(
            f"{base}/papers/{file_id}/profile", json=edited, headers=headers
        )
        assert response.status_code == 200, response.text
        assert response.json()["data"]["profile"]["topics"] == ["retrieval"]
        async with harness.factory() as db:
            from sqlalchemy import select

            row = await db.scalar(
                select(PaperIndex).where(PaperIndex.project_file_id == UUID(file_id))
            )
            row.status = "searchable"
            await db.commit()
        assert await profile_once(harness.app.state)
        assert (await http.get(f"{base}/papers/{file_id}/profile")).json()["data"]["profile"][
            "title"
        ] == "Edited title"
        foreign = await http.post(
            f"{PROJECTS}/{other['id']}/explore/sessions",
            json={"paper_file_ids": [file_id]},
            headers=headers,
        )
        assert foreign.status_code == 404
        session = await http.post(
            f"{base}/explore/sessions", json={"paper_file_ids": [file_id]}, headers=headers
        )
        assert session.status_code == 201, session.text
        explore = f"{base}/explore/sessions/{session.json()['data']['id']}"
        entered = asyncio.Event()
        original_answer = paper_answers.answer

        async def blocked_answer(*_args):
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(paper_answers, "answer", blocked_answer)
        request_id = str(uuid4())
        pending = asyncio.create_task(
            http.post(
                f"{explore}/ask",
                json={"question": "What is the score?", "request_id": request_id},
                headers=headers,
            )
        )
        await asyncio.wait_for(entered.wait(), 10)
        duplicate = await http.post(
            f"{explore}/ask",
            json={"question": "What is the score?", "request_id": request_id},
            headers=headers,
        )
        assert (
            duplicate.status_code == 409
            and duplicate.json()["error"]["code"] == "ASK_ALREADY_RUNNING"
        )
        cancelled = await http.post(f"{explore}/ask/{request_id}/cancel", headers=headers)
        result = await pending
        assert cancelled.status_code == 202 and result.json()["error"]["code"] == "ASK_CANCELLED"
        assert (await http.get(explore)).json()["data"]["steps"] == []
        monkeypatch.setattr(paper_answers, "answer", original_answer)
        suggestions = await http.get(f"{explore}/suggestions")
        assert suggestions.status_code == 200 and len(suggestions.json()["data"]) >= 3
        streamed = await http.post(
            f"{explore}/ask/stream", json={"question": "What is the score?"}, headers=headers
        )
        assert streamed.status_code == 200
        frames = [frame.splitlines() for frame in streamed.text.strip().split("\n\n")]
        events = [(lines[0].removeprefix("event: "), json.loads(lines[1][6:])) for lines in frames]
        assert [name for name, _ in events] == [
            "start",
            "progress",
            "progress",
            "progress",
            "progress",
            "result",
        ]
        assert [payload["type"] for name, payload in events if name == "progress"] == [
            "route",
            "retrieve",
            "synthesize",
            "verify",
        ]
        assert events[-2][1]["label"] == "Checking citations"
        assert events[2][1]["sources"] == [{"id": file_id, "label": "paper.pdf", "kind": "paper"}]
        assert events[-1][1]["progress"] == [
            payload for name, payload in events if name == "progress"
        ]
        streamed_step = (await http.get(f"{explore}/steps/{events[-1][1]['id']}")).json()["data"]
        assert streamed_step["progress"] == events[-1][1]["progress"]
        table_response = await http.post(
            f"{explore}/ask/stream", json={"question": "Show a table"}, headers=headers
        )
        table_frames = [frame.splitlines() for frame in table_response.text.strip().split("\n\n")]
        table_events = [
            (frame[0].removeprefix("event: "), json.loads(frame[1][6:])) for frame in table_frames
        ]
        table_answer = table_events[-1][1]["paper_answer"]
        assert table_answer["answer"] == (
            "| Claim  | Evidence  |\n|---|---|\n"
            "| Retrieved paper excerpt [1] | The score is 78.4 [1] |"
        )
        assert [citation["n"] for citation in table_answer["citations"]] == [1]
        answer = await http.post(
            f"{explore}/ask", json={"question": "What is the score?"}, headers=headers
        )
        assert answer.status_code == 201, answer.text
        step = answer.json()["data"]
        assert step["paper_answer"]["citations"][0]["project_file_id"] == file_id
        assert step["paper_answer"]["citations"][0]["section_heading"] == "Results"
        assert step["paper_answer"]["citations"][0]["authors"] == ["Author"]
        assert step["paper_answer"]["snapshot"]["sources"][file_id]["sha256"] == SHA
        assert step["paper_answer"]["sources_snapshot"][0]["sha256"] == SHA
        evidence = await http.post(
            f"{explore}/steps/{step['id']}/citations/1/confirm", headers=headers
        )
        assert evidence.status_code == 200, evidence.text
        assert evidence.json()["data"]["step_id"] == step["id"]
        assert evidence.json()["data"]["n"] == 1
        evidence_id = evidence.json()["data"]["id"]
        repeated = await http.post(
            f"{explore}/steps/{step['id']}/citations/1/confirm", headers=headers
        )
        assert repeated.status_code == 200 and repeated.json()["data"]["id"] == evidence_id
        reopened = (await http.get(explore)).json()["data"]
        saved_step = next(item for item in reopened["steps"] if item["id"] == step["id"])
        saved_citation = saved_step["paper_answer"]["citations"][0]
        assert saved_citation["confirmed"] is True and saved_citation["evidence_id"] == evidence_id
        single = (await http.get(f"{explore}/steps/{step['id']}")).json()["data"]
        assert single["paper_answer"]["citations"][0]["evidence_id"] == evidence_id
        from management.papers.models import PaperEvidence

        async with harness.factory() as db:
            existing = await db.get(PaperEvidence, UUID(evidence_id))
            original_citation = existing.citation
            existing.citation = {**original_citation, "chunk_id": "different-chunk"}
            await db.commit()
        mismatched = (await http.get(f"{explore}/steps/{step['id']}")).json()["data"]
        assert mismatched["paper_answer"]["citations"][0]["confirmed"] is False
        async with harness.factory() as db:
            existing = await db.get(PaperEvidence, UUID(evidence_id))
            existing.citation = original_citation
            await db.commit()
        changed = await http.put(
            f"{base}/files/{file_id}/classification", json={"type": "other"}, headers=headers
        )
        assert changed.status_code == 200
        history = await http.get(f"{explore}/steps/{step['id']}")
        assert (
            history.json()["data"]["paper_answer"]["snapshot"]["sources"][file_id]["sha256"] == SHA
        )
        async with harness.factory() as db:
            assert await db.get(PaperEvidence, UUID(evidence.json()["data"]["id"])) is not None
            from management.explore.models import ProjectExploreStep

            stored = await db.get(ProjectExploreStep, UUID(step["id"]))
            assert "confirmed" not in stored.paper_answer["citations"][0]
        deleted = await http.delete(f"{base}/files/{file_id}", headers=headers)
        assert deleted.status_code == 409
        assert deleted.json()["error"]["code"] == "PAPER_HAS_EVIDENCE"
        async with harness.client() as outsider:
            await login(harness, outsider, uid="outsider", email="outside@example.com")
            denied = await outsider.get(f"{base}/files/{file_id}/content")
            assert denied.status_code in (403, 404)
            assert (await outsider.get(explore)).status_code == 404
            assert (await outsider.get(f"{explore}/steps/{step['id']}")).status_code == 404


async def test_legal_hold_pauses_indexing_without_rejecting_file_upload(harness, monkeypatch):
    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("test-token")

    async def held(*_args):
        raise APIError(409, "LEGAL_HOLD", "held")

    monkeypatch.setattr(jobs, "ensure_no_legal_hold", held)
    async with harness.client() as http:
        auth = await login(harness, http, uid="hold-owner", email="hold@example.com")
        headers = mutation_headers(auth["csrf_token"])
        project = await create_project(http, auth)
        base = f"{PROJECTS}/{project['id']}"
        uploaded = await http.post(
            f"{base}/files", files={"file": ("paper.pdf", PDF)}, headers=headers
        )
        assert uploaded.status_code == 201, uploaded.text
        file_id = uploaded.json()["data"]["id"]
        assert (
            await http.put(
                f"{base}/files/{file_id}/classification", json={"type": "paper"}, headers=headers
            )
        ).status_code == 200
        assert await poll_once(harness.app.state)
        item = (await http.get(f"{base}/papers")).json()["data"]["items"][0]
        assert item["status"] == "queued" and "legal hold" in item["error"]


async def test_late_delivery_result_does_not_override_reindex(harness):
    from sqlalchemy import select

    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("test-token")
    started, release = asyncio.Event(), asyncio.Event()

    async def fake_http(_request):
        started.set()
        await release.wait()
        return httpx.Response(202, json={"status": "queued", "pipeline_version": "old"})

    harness.app.state.papers_transport = httpx.MockTransport(fake_http)
    async with harness.client() as http:
        auth = await login(harness, http, uid="race-owner", email="race@example.com")
        headers = mutation_headers(auth["csrf_token"])
        project = await create_project(http, auth)
        base = f"{PROJECTS}/{project['id']}"
        uploaded = await http.post(
            f"{base}/files", files={"file": ("paper.pdf", PDF)}, headers=headers
        )
        file_id = uploaded.json()["data"]["id"]
        assert (
            await http.put(
                f"{base}/files/{file_id}/classification", json={"type": "paper"}, headers=headers
            )
        ).status_code == 200
        task = asyncio.create_task(poll_once(harness.app.state))
        await asyncio.wait_for(started.wait(), timeout=5)
        response = await http.post(f"{base}/papers/{file_id}/reindex", headers=headers)
        assert response.status_code == 202, response.text
        release.set()
        await task
        async with harness.factory() as db:
            row = await db.scalar(
                select(PaperIndex).where(PaperIndex.project_file_id == UUID(file_id))
            )
            assert row.status == "queued" and row.pipeline_version is None
