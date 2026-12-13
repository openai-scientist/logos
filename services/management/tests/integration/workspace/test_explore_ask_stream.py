"""Single-turn progress streaming keeps cancellation and project permissions."""

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import func, select

from management.core.errors import APIError
from management.explore import ask_progress, routes
from management.explore.models import ProjectExploreStep
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


async def test_stream_cancel_and_access(harness, monkeypatch):
    entered = asyncio.Event()

    async def slow_ask(*_args):
        ask_progress.emit("route", "Selected papers source")
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(routes, "ask_in_session", slow_ask)
    async with harness.client() as owner, harness.client() as outsider:
        auth = await login(harness, owner, uid="stream-owner", email="stream@example.com")
        headers = mutation_headers(auth["csrf_token"])
        project = await create_project(owner, auth)
        base = f"{PROJECTS}/{project['id']}/explore"
        created = await owner.post(f"{base}/sessions", json={}, headers=headers)
        session_id = created.json()["data"]["id"]
        request_id = str(uuid4())
        outsider_auth = await login(
            harness, outsider, uid="stream-outsider", email="outsider@example.com"
        )
        denied = await outsider.post(
            f"{base}/sessions/{session_id}/ask/stream",
            json={"question": "hello", "request_id": request_id},
            headers=mutation_headers(outsider_auth["csrf_token"]),
        )
        assert denied.status_code in (403, 404)
        pending = asyncio.create_task(
            owner.post(
                f"{base}/sessions/{session_id}/ask/stream",
                json={"question": "hello", "request_id": request_id},
                headers=headers,
            )
        )
        await asyncio.wait_for(entered.wait(), 5)
        cancelled = await owner.post(
            f"{base}/sessions/{session_id}/ask/{request_id}/cancel", headers=headers
        )
        assert cancelled.status_code == 202
        stream = await asyncio.wait_for(pending, 5)
        frames = [frame.splitlines() for frame in stream.text.strip().split("\n\n")]
        events = [(frame[0].removeprefix("event: "), json.loads(frame[1][6:])) for frame in frames]
        assert [name for name, _ in events] == ["start", "progress", "error"]
        assert events[-1][1]["code"] == "ASK_CANCELLED"
        async with harness.factory() as db:
            assert await db.scalar(select(func.count()).select_from(ProjectExploreStep)) == 0
        assert not routes._running


async def test_stream_disconnect_cancels_uncommitted_work(harness, monkeypatch):
    entered = asyncio.Event()
    cleaned = asyncio.Event()

    async def allowed(*_args):
        pass

    async def slow_ask(*_args):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    monkeypatch.setattr(routes, "_writer", allowed)
    monkeypatch.setattr(routes.service, "session_of", allowed)
    monkeypatch.setattr(routes, "ask_in_session", slow_ask)
    async with harness.factory() as db:
        response = await routes.stream_ask(
            uuid4(),
            uuid4(),
            routes.SessionAsk(question="test"),
            SimpleNamespace(app=harness.app),
            None,
            db,
        )
        iterator = response.body_iterator
        assert "event: start" in await iterator.__anext__()
        await asyncio.wait_for(entered.wait(), 5)
        await iterator.aclose()
        await asyncio.wait_for(cleaned.wait(), 5)
        assert not routes._running


async def test_stream_delivers_known_errors_after_headers(harness, monkeypatch):
    async def allowed(*_args):
        pass

    async def refused(*_args):
        raise APIError(409, "PAPER_NOT_SEARCHABLE", "Choose searchable papers before asking")

    monkeypatch.setattr(routes, "_writer", allowed)
    monkeypatch.setattr(routes.service, "session_of", allowed)
    monkeypatch.setattr(routes, "ask_in_session", refused)
    async with harness.factory() as db:
        response = await routes.stream_ask(
            uuid4(),
            uuid4(),
            routes.SessionAsk(question="test"),
            SimpleNamespace(app=harness.app),
            None,
            db,
        )
        frames = [frame async for frame in response.body_iterator]
    assert len(frames) == 2 and "event: error" in frames[-1]
    assert json.loads(frames[-1].split("data: ")[1])["code"] == "PAPER_NOT_SEARCHABLE"
    # A compressing proxy (Next.js's rewrite) holds back every event until the end otherwise.
    assert "no-transform" in response.headers["cache-control"]
