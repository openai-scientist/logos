import asyncio
import json
from uuid import UUID

import httpx

from management.explore import reports
from management.explore.models import ProjectExploreStep
from tests.integration.workspace.helpers import study
from tests.integration.workspace.test_project_explore import (
    REPLY,
    _ask,
    _frame,
    _looks,
    _model,  # noqa: F401
    _seal,
    _session,
    _upload,
    _url,
)

CHART = {
    "type": "chart",
    "chart_id": "chart-1",
    "title": "Counts",
    "chart": {"mark": "bar"},
    "rows": [{"n": 3}],
    "row_count": 1,
    "columns": ["n"],
    "code": "x",
    "insight": None,
}


def line(event):
    return (json.dumps(event) + "\n").encode()


class Stream(httpx.AsyncByteStream):
    def __init__(self, reached, resume):
        self.reached, self.resume = reached, resume

    async def __aiter__(self):
        yield line({"type": "progress", "phase": "explore", "label": "Exploring"})
        yield line({"type": "chart", "chart": CHART})
        self.reached.set()
        await self.resume.wait()
        yield line(
            {"type": "report", "report": {"title": "Report", "summary": "", "blocks": [CHART]}}
        )
        yield line({"type": "final", "status": "ok"})


async def start(client, s, session):
    return await client.post(
        _url(s, f"/sessions/{session['id']}/analyze"),
        json={"question": "Summarize"},
        headers=s.headers,
    )


def configure(harness, reached, resume, sent):
    harness.app.state.settings.explorer_url = "http://explorer.test"

    def respond(request):
        sent.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/insight":
            return httpx.Response(200, json={"title": "Finding", "takeaways": ["Three"]})
        return httpx.Response(200, stream=Stream(reached, resume))

    harness.app.state.explorer_transport = httpx.MockTransport(respond)


async def test_report_progress_conflict_and_insight_cache(harness):
    reached, resume, sent = asyncio.Event(), asyncio.Event(), []
    configure(harness, reached, resume, sent)
    async with harness.client() as client:
        s = await study(harness, client)
        session = await _session(client, s, [await _upload(client, s)])
        made = await start(client, s, session)
        assert made.status_code == 202, made.text
        step = made.json()["data"]
        assert (step["kind"], step["status"], step["progress"]) == ("report", "running", [])
        await asyncio.wait_for(reached.wait(), 10)
        conflict = await start(client, s, session)
        assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "REPORT_RUNNING"
        resume.set()
        await asyncio.wait_for(reports.running[UUID(step["id"])], 10)
        path = _url(s, f"/sessions/{session['id']}/steps/{step['id']}")
        got = (await client.get(path)).json()["data"]
        assert got["status"] == "ok" and [p["type"] for p in got["progress"]] == [
            "explore",
            "chart",
        ]
        assert got["report"]["blocks"] == [CHART]
        first = await client.post(
            path + "/insight", json={"chart_id": "chart-1"}, headers=s.headers
        )
        second = await client.post(
            path + "/insight", json={"chart_id": "chart-1"}, headers=s.headers
        )
        assert (
            first.json()["data"]
            == second.json()["data"]
            == {"title": "Finding", "takeaways": ["Three"]}
        )
        assert [path for path, _ in sent].count("/insight") == 1
        assert (await client.get(path)).json()["data"]["report"]["blocks"][0][
            "insight"
        ] == first.json()["data"]


async def test_cancel_keeps_partial_charts_and_sealed_input(harness):
    reached, resume, sent = asyncio.Event(), asyncio.Event(), []
    configure(harness, reached, resume, sent)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        ws = await _seal(harness, client, s, version)
        before = len(await _looks(harness, ws))
        session = await _session(client, s, [version])
        made = await start(client, s, session)
        step = made.json()["data"]
        await asyncio.wait_for(reached.wait(), 10)
        path = _url(s, f"/sessions/{session['id']}/steps/{step['id']}")
        cancelled = await client.post(path + "/cancel", headers=s.headers)
        assert cancelled.status_code == 202
        got = (await client.get(path)).json()["data"]
        assert got["status"] == "cancelled" and got["report"]["blocks"] == [CHART]
        assert len(await _looks(harness, ws)) == before + 1
        frame = _frame(sent[0][1]["tables"][0])
        assert "y" not in frame.columns and len(frame) < 1200


async def test_interrupted_running_reports(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        session = await _session(client, s)
    async with harness.factory() as db:
        step = ProjectExploreStep(
            session_id=UUID(session["id"]),
            question="q",
            status="running",
            kind="report",
            part="all",
            rows_read=0,
            with_outcome=False,
            tables=[],
            created_by=UUID(session["created_by"]),
        )
        db.add(step)
        await db.commit()
        step_id = step.id
    await reports.interrupt_stale(harness.factory)
    async with harness.factory() as db:
        step = await db.get(ProjectExploreStep, step_id)
        assert (step.status, step.message) == ("error", "interrupted")


async def test_answer_insight_is_cached_and_unavailable_without_chart(harness):
    sent = []
    harness.app.state.settings.explorer_url = "http://explorer.test"

    def respond(request):
        sent.append(request.url.path)
        if request.url.path == "/explore":
            return httpx.Response(200, json=REPLY)
        return httpx.Response(200, json={"title": "Finding", "takeaways": ["Three"]})

    harness.app.state.explorer_transport = httpx.MockTransport(respond)
    async with harness.client() as client:
        s = await study(harness, client)
        session = await _session(client, s, [await _upload(client, s)])
        step = (await _ask(client, s, session)).json()["data"]
        path = _url(s, f"/sessions/{session['id']}/steps/{step['id']}")
        first = await client.post(path + "/insight", json={}, headers=s.headers)
        second = await client.post(path + "/insight", json={}, headers=s.headers)
        assert first.status_code == second.status_code == 200
        assert first.json()["data"] == second.json()["data"]
        assert sent.count("/insight") == 1
        assert (await client.get(path)).json()["data"]["insight"] == first.json()["data"]
        missing = await client.post(
            path + "/insight", json={"chart_id": "missing"}, headers=s.headers
        )
        assert (
            missing.status_code == 422 and missing.json()["error"]["code"] == "INSIGHT_UNAVAILABLE"
        )


async def test_ask_returns_busy_when_report_holds_explorer(harness):
    harness.app.state.settings.explorer_url = "http://explorer.test"
    harness.app.state.explorer_transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"status": "error", "code": "EXPLORER_BUSY"})
    )
    async with harness.client() as client:
        s = await study(harness, client)
        session = await _session(client, s, [await _upload(client, s)])
        response = await _ask(client, s, session)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "EXPLORER_BUSY"
