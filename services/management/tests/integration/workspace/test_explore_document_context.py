"""Offline endpoint coverage for selected document context and citations."""

import asyncio
import json
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select

from management.explore import paper_answers, reports, titles
from management.papers.models import PaperIndex
from tests.helpers.projects import PROJECTS, create_project
from tests.integration.workspace.helpers import study
from tests.integration.workspace.test_project_explore import (
    REPLY,
    _model,  # noqa: F401
    _session,
    _titles,  # noqa: F401
    _upload,
    _url,
)


async def _document(harness, client, s, name, content, *, project=None, paper=False):
    base = f"{PROJECTS}/{(project or s.project)['id']}"
    upload = await client.post(f"{base}/files", files={"file": (name, content)}, headers=s.headers)
    assert upload.status_code == 201, upload.text
    file_id = upload.json()["data"]["id"]
    if paper:
        response = await client.put(
            f"{base}/files/{file_id}/classification", json={"type": "paper"}, headers=s.headers
        )
        assert response.status_code == 200, response.text
    async with harness.factory() as db:
        row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == UUID(file_id)))
        row.status = "searchable"
        row.pipeline_version = "v1"
        digest = row.sha256
        await db.commit()
    return file_id, digest


def _setup(harness, contents):
    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("test")
    harness.settings.explorer_url = "http://explorer.test"
    retrieved, invoked = [], []

    def papers(request):
        body = json.loads(request.content)
        file_id = body["file_ids"][0]
        retrieved.append(file_id)
        sha, content, locator = contents[file_id]
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "file_id": file_id,
                        "sha256": sha,
                        "pipeline_version": "v1",
                        "chunk_id": file_id,
                        "content": content,
                        "score": 0.9,
                        "headings": ["Details"],
                        "locator": locator,
                    }
                ]
            },
        )

    def explorer(request):
        invoked.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/explore":
            return httpx.Response(200, json=REPLY)
        if request.url.path == "/analyze":
            events = [
                {"type": "report", "report": {"title": "Report", "summary": "", "blocks": []}},
                {"type": "final", "status": "ok"},
            ]
            return httpx.Response(200, text="".join(json.dumps(e) + "\n" for e in events))
        return httpx.Response(500)

    harness.app.state.papers_transport = httpx.MockTransport(papers)
    harness.app.state.explorer_transport = httpx.MockTransport(explorer)
    return retrieved, invoked


async def test_mixed_paper_document_citations_and_history(harness, monkeypatch):
    contents = {}
    retrieved, _ = _setup(harness, contents)

    async def complete(_state, _model_value, system, prompt, on_text=None):
        if system.startswith("Verify each claim"):
            claims = json.loads(prompt)["claims"]
            return json.dumps(
                {
                    "claims": [
                        {
                            "id": claim["id"],
                            "status": "supported",
                            "spans": [f"{claim['id'] + 1}:0"],
                        }
                        for claim in claims
                    ]
                }
            )
        return "The study describes age [1]. The codebook defines age in years [2]."

    async def generated(_state, question, *_args):
        return "Age in the Study Sources"

    monkeypatch.setattr(paper_answers, "complete", complete)
    monkeypatch.setattr(titles, "generate", generated)
    async with harness.client() as client:
        s = await study(harness, client)
        paper, sha1 = await _document(harness, client, s, "study.txt", b"Study age", paper=True)
        doc, sha2 = await _document(harness, client, s, "codebook.txt", b"age means years")
        classified = await client.put(
            f"{PROJECTS}/{s.project['id']}/files/{doc}/classification",
            json={"type": "other"},
            headers=s.headers,
        )
        assert classified.status_code == 200
        contents.update(
            {
                paper: (sha1, "The study describes age.", {"type": "page", "page": 1}),
                doc: (sha2, "The codebook defines age in years.", {"type": "row", "row": 2}),
            }
        )
        created = await client.post(
            _url(s, "/sessions"), headers=s.headers, json={"paper_file_ids": [paper, doc]}
        )
        assert created.status_code == 201, created.text
        path = _url(s, f"/sessions/{created.json()['data']['id']}")
        answer = await client.post(
            path + "/ask",
            headers=s.headers,
            json={"question": "What do the sources say?", "scope": "papers"},
        )
        assert answer.status_code == 201, answer.text
        item = answer.json()["data"]
        citations = item["paper_answer"]["citations"]
        assert {c["project_file_id"] for c in citations} == {paper, doc}
        assert next(c for c in citations if c["project_file_id"] == doc)["locator"] == {
            "type": "row",
            "row": 2,
        }
        history = (await client.get(path + f"/steps/{item['id']}")).json()["data"]
        assert history["paper_answer"]["citations"] == citations
        # An answered paper question names its session like a data answer does.
        for _ in range(100):
            session = (await client.get(path)).json()["data"]["session"]
            if session["title_source"] == "auto":
                break
            await asyncio.sleep(0.01)
        assert session["title"] == "Age in the Study Sources"
        doc_citation = next(c for c in citations if c["project_file_id"] == doc)
        confirmed = await client.post(
            path + f"/steps/{item['id']}/citations/{doc_citation['n']}/confirm", headers=s.headers
        )
        assert confirmed.status_code == 200, confirmed.text
        assert confirmed.json()["data"]["locator"] == {"type": "row", "row": 2}
        history = (await client.get(path + f"/steps/{item['id']}")).json()["data"]
        assert (
            next(c for c in history["paper_answer"]["citations"] if c["project_file_id"] == doc)[
                "confirmed"
            ]
            is True
        )
        assert set(retrieved) == {paper, doc}


@pytest.mark.parametrize("mode", ["ask", "analyze"])
async def test_reference_endpoints_reject_foreign_and_stale_before_provider(harness, mode):
    contents = {}
    retrieved, invoked = _setup(harness, contents)
    async with harness.client() as client:
        s = await study(harness, client)
        other = await create_project(client, s.session)
        doc, sha = await _document(
            harness, client, s, "codebook.csv", b"column,meaning\nage,years\n"
        )
        foreign, _ = await _document(harness, client, s, "foreign.txt", b"foreign", project=other)
        contents[doc] = (sha, "age means years", {"type": "row", "row": 2})
        session = await _session(client, s, [await _upload(client, s)])
        path = _url(s, f"/sessions/{session['id']}/{mode}")
        body = {"question": "Summarize", "reference_document_ids": [foreign]}
        if mode == "ask":
            body["scope"] = "data"
        response = await client.post(path, json=body, headers=s.headers)
        assert response.status_code == 404, response.text
        assert not retrieved and not invoked
        async with harness.factory() as db:
            row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == UUID(doc)))
            row.sha256 = "stale"
            await db.commit()
        body["reference_document_ids"] = [doc]
        response = await client.post(path, json=body, headers=s.headers)
        assert (
            response.status_code == 409
            and response.json()["error"]["code"] == "PAPER_NOT_SEARCHABLE"
        )
        assert not retrieved and not invoked
        async with harness.factory() as db:
            row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == UUID(doc)))
            row.sha256 = sha
            await db.commit()
        body["request_id"] = str(uuid4())
        response = await client.post(path, json=body, headers=s.headers)
        assert response.status_code == (201 if mode == "ask" else 202), response.text
        item = response.json()["data"]
        if mode == "analyze":
            task = reports.running.get(UUID(item["id"]))
            if task:
                await asyncio.wait_for(task, 10)
        analysis = [
            payload
            for url, payload in invoked
            if url == f"/{'explore' if mode == 'ask' else 'analyze'}"
        ]
        assert len(analysis) == 1 and "age means years" in analysis[0]["question"]
        assert retrieved == [doc]
        history = (
            await client.get(_url(s, f"/sessions/{session['id']}/steps/{item['id']}"))
        ).json()["data"]
        assert history["reference_provenance"][0]["locator"] == {"type": "row", "row": 2}
        assert history["provenance"]["used_sources"] is None
        if mode == "ask":  # a follow-up keeps the references its parent read
            dropped = await client.post(
                path,
                json={"question": "Another", "scope": "data", "parent_step_id": item["id"]},
                headers=s.headers,
            )
            assert dropped.status_code == 409, dropped.text
            assert dropped.json()["error"]["code"] == "SOURCE_CHANGED"
            assert len([url for url, _ in invoked if url == "/explore"]) == 1
        if mode == "analyze":
            replay = await client.post(path, json=body, headers=s.headers)
            assert replay.status_code == 202 and replay.json()["data"]["id"] == item["id"]
            assert len([url for url, _ in invoked if url == "/analyze"]) == 1
        async with harness.factory() as db:
            row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == UUID(doc)))
            row.sha256 = "stale"
            await db.commit()
        if mode == "ask":
            body = {**body, "parent_step_id": item["id"], "request_id": str(uuid4())}
        retrieved_before, invoked_before = len(retrieved), len(invoked)
        rejected = await client.post(path, json=body, headers=s.headers)
        assert rejected.status_code == 409
        assert rejected.json()["error"]["code"] == "PAPER_NOT_SEARCHABLE"
        assert len(retrieved) == retrieved_before and len(invoked) == invoked_before
