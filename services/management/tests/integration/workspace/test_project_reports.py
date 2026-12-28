import asyncio
import json
from uuid import UUID, uuid4

import httpx

from management.explore import reports
from management.explore.models import ProjectExploreStep
from tests.integration.workspace.helpers import study
from tests.integration.workspace.test_project_explore import (
    _frame,
    _looks,
    _model,  # noqa: F401
    _seal,
    _session,
    _titles,  # noqa: F401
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


def configure(harness, reached, resume, sent):
    harness.app.state.settings.explorer_url = "http://explorer.test"

    def respond(request):
        sent.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/insight":
            return httpx.Response(200, json={"title": "Finding", "takeaways": ["Three"]})
        return httpx.Response(200, stream=Stream(reached, resume))

    harness.app.state.explorer_transport = httpx.MockTransport(respond)


async def test_a_cancelled_report_shows_no_chart_keeps_its_one_look_and_never_restarts(harness):
    reached, resume, sent = asyncio.Event(), asyncio.Event(), []
    configure(harness, reached, resume, sent)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        ws = await _seal(harness, client, s, version)
        before = len(await _looks(harness, ws))
        session = await _session(client, s, [version])
        url = _url(s, f"/sessions/{session['id']}/analyze")
        body = {"question": "Summarize", "request_id": str(uuid4())}
        made = await client.post(url, json=body, headers=s.headers)
        assert made.status_code == 202, made.text
        step = made.json()["data"]
        await asyncio.wait_for(reached.wait(), 10)
        path = _url(s, f"/sessions/{session['id']}/steps/{step['id']}")
        cancelled = await client.post(path + "/cancel", headers=s.headers)
        assert cancelled.status_code == 202
        got = (await client.get(path)).json()["data"]
        assert got["status"] == "cancelled" and got["report"] is None
        retry = await client.post(url, json=body, headers=s.headers)
        assert retry.status_code == 202, retry.text
        assert retry.json()["data"]["id"] == step["id"]
        assert retry.json()["data"]["status"] == "cancelled"
        assert [path for path, _ in sent].count("/analyze") == 1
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


async def test_report_rejects_a_numerically_wrong_chart(harness):
    harness.app.state.settings.explorer_url = "http://explorer.test"
    chart = {
        **CHART,
        "rows": [{"average": 10}],
        "columns": ["average"],
        "evidence": {"rows_complete": True, "source_use": "unverified"},
    }
    events = (
        line({"type": "chart", "chart": chart})
        + line({"type": "report", "report": {"title": "Report", "blocks": [chart]}})
        + line({"type": "final", "status": "ok"})
    )
    harness.app.state.explorer_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=events)
    )
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s, content=b"value_usd\n10\n20\n30\n")
        session = await _session(client, s, [version])
        made = await client.post(
            _url(s, f"/sessions/{session['id']}/analyze"),
            json={"question": "What is the average value_usd?"},
            headers=s.headers,
        )
        assert made.status_code == 202, made.text
        step = made.json()["data"]
        task = reports.running.get(UUID(step["id"]))
        if task:
            await asyncio.wait_for(task, 10)
        path = _url(s, f"/sessions/{session['id']}/steps/{step['id']}")
        saved = (await client.get(path)).json()["data"]
        assert saved["outcome"] == "insufficient_evidence"
        assert saved["verification"]["status"] == "blocked"
        assert saved["report"] is None


async def test_report_request_id_is_idempotent_across_concurrent_and_terminal_retries(harness):
    reached, resume, sent = asyncio.Event(), asyncio.Event(), []
    configure(harness, reached, resume, sent)
    async with harness.client() as client:
        s = await study(harness, client)
        session = await _session(client, s, [await _upload(client, s)])
        url = _url(s, f"/sessions/{session['id']}/analyze")
        request_id = str(uuid4())
        body = {"question": "Summarize", "request_id": request_id}
        first, retry = await asyncio.gather(
            client.post(url, json=body, headers=s.headers),
            client.post(url, json=body, headers=s.headers),
        )
        assert first.status_code == retry.status_code == 202
        assert first.json()["data"]["id"] == retry.json()["data"]["id"]
        await asyncio.wait_for(reached.wait(), 10)
        conflict = await client.post(url, json={**body, "question": "Different"}, headers=s.headers)
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "REPORT_REQUEST_CONFLICT"
        step_id = UUID(first.json()["data"]["id"])
        resume.set()
        await asyncio.wait_for(reports.running[step_id], 10)
        done = await client.post(url, json=body, headers=s.headers)
        assert done.status_code == 202 and done.json()["data"]["id"] == str(step_id)
        assert done.json()["data"]["status"] == "ok"
        assert len([path for path, _ in sent if path == "/analyze"]) == 1
        history = await client.get(_url(s, f"/sessions/{session['id']}"))
        assert len(history.json()["data"]["steps"]) == 1
        other = await _upload(client, s, "Other")
        changed = await client.patch(
            _url(s, f"/sessions/{session['id']}"),
            json={"dataset_version_ids": [other]},
            headers=s.headers,
        )
        assert changed.status_code == 200
        conflict = await client.post(url, json=body, headers=s.headers)
        assert (
            conflict.status_code == 409
            and conflict.json()["error"]["code"] == "REPORT_REQUEST_CONFLICT"
        )
        fresh = await client.post(url, json={**body, "request_id": str(uuid4())}, headers=s.headers)
        assert fresh.status_code == 202 and fresh.json()["data"]["id"] != str(step_id)
        fresh_task = reports.running.get(UUID(fresh.json()["data"]["id"]))
        if fresh_task:
            await asyncio.wait_for(fresh_task, 10)


