import asyncio
import json
from uuid import UUID, uuid4

import httpx
import pytest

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
        block = got["report"]["blocks"][0]
        assert {k: v for k, v in block.items() if k != "verification"} == CHART
        assert block["verification"]["status"] == "unverified"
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


async def test_cancel_hides_partial_charts_and_keeps_sealed_input(harness):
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
        assert got["status"] == "cancelled" and got["report"] is None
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


async def test_report_timeout_is_a_terminal_error(harness):
    harness.app.state.settings.explorer_url = "http://explorer.test"

    def timeout(request):
        raise httpx.ReadTimeout("timeout", request=request)

    harness.app.state.explorer_transport = httpx.MockTransport(timeout)
    async with harness.client() as client:
        s = await study(harness, client)
        session = await _session(client, s, [await _upload(client, s)])
        made = await start(client, s, session)
        assert made.status_code == 202, made.text
        step = made.json()["data"]
        task = reports.running.get(UUID(step["id"]))
        if task:
            await asyncio.wait_for(task, 10)
        path = _url(s, f"/sessions/{session['id']}/steps/{step['id']}")
        saved = (await client.get(path)).json()["data"]
        assert saved["error_code"] == "REPORT_TIMEOUT"
        assert (saved["status"], saved["outcome"], saved["message"], saved["report"]) == (
            "error",
            "execution_error",
            "REPORT_TIMEOUT",
            None,
        )


async def test_table_only_report_fallback_is_persisted(harness):
    harness.app.state.settings.explorer_url = "http://explorer.test"
    block = {
        "type": "table",
        "title": "Result 1",
        "rows": [{"average": 20}],
        "row_count": 1,
        "columns": ["average"],
        "code": "x",
        "evidence": {
            "chart_unavailable": True,
            "rows_complete": True,
            "source_use": "unverified",
            "refined_goal": {},
        },
    }
    events = line(
        {
            "type": "report",
            "report": {
                "title": "Report",
                "blocks": [block],
                "evidence": {"narrative_verified": False, "source_use": "unverified"},
            },
        }
    )
    events += line({"type": "final", "status": "ok"})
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
        assert saved["status"] == "ok"
        result = saved["report"]["blocks"][0]
        assert result["type"] == "table" and result["evidence"]["chart_unavailable"]
        assert any(
            c["code"] == "output" and c["status"] == "pass"
            for c in result["verification"]["checks"]
        )
        assert saved["report"]["evidence"]["narrative_verified"] is False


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


async def test_cancelled_report_retry_does_not_restart(harness):
    reached, resume, sent = asyncio.Event(), asyncio.Event(), []
    configure(harness, reached, resume, sent)
    async with harness.client() as client:
        s = await study(harness, client)
        session = await _session(client, s, [await _upload(client, s)])
        url = _url(s, f"/sessions/{session['id']}/analyze")
        body = {"question": "Summarize", "request_id": str(uuid4())}
        made = await client.post(url, json=body, headers=s.headers)
        assert made.status_code == 202
        step = made.json()["data"]
        await asyncio.wait_for(reached.wait(), 10)
        path = _url(s, f"/sessions/{session['id']}/steps/{step['id']}")
        assert (await client.post(path + "/cancel", headers=s.headers)).status_code == 202
        retry = await client.post(url, json=body, headers=s.headers)
        assert retry.status_code == 202
        assert retry.json()["data"]["id"] == step["id"]
        assert retry.json()["data"]["status"] == "cancelled"
        assert len([path for path, _ in sent if path == "/analyze"]) == 1


@pytest.mark.parametrize(
    "question",
    ["Compare mean value_usd for each file separately", "Compare mean value_usd by file"],
)
@pytest.mark.parametrize("reverse", [False, True])
async def test_separate_comparison_report_checks_blocks_and_history(harness, reverse, question):
    sent = []
    payload = {"rows": [], "row_count": 2}
    harness.app.state.settings.explorer_url = "http://explorer.test"

    def respond(request):
        sent.append(json.loads(request.content))
        block = {
            "type": "table",
            "rows": payload["rows"],
            "row_count": payload["row_count"],
            "evidence": {"rows_complete": payload["row_count"] == len(payload["rows"])},
        }
        events = line({"type": "report", "report": {"title": "Comparison", "blocks": [block]}})
        return httpx.Response(200, content=events + line({"type": "final", "status": "ok"}))

    harness.app.state.explorer_transport = httpx.MockTransport(respond)
    async with harness.client() as client:
        s = await study(harness, client)
        first = await _upload(client, s, "Sales A", b"value_usd\n10\n20\n")
        second = await _upload(client, s, "Sales B", b"value_usd\n100\n200\n")
        versions = [first, second]
        if reverse:
            versions.reverse()
        session = await _session(client, s, versions)
        rows = [{"source": f"{first}:", "average": 15}, {"source": f"{second}:", "average": 150}]
        payload["rows"] = rows
        url = _url(s, f"/sessions/{session['id']}/analyze")
        saved_steps = []
        for bad_rows, count in [
            (rows, 2),
            (rows[:1], 1),
            ([{"source": "wrong", "average": 15}, rows[1]], 2),
            ([{"average": 15}, {"average": 150}], 2),
            (rows[:1], 2),
        ]:
            payload["rows"], payload["row_count"] = bad_rows, count
            response = await client.post(url, json={"question": question}, headers=s.headers)
            assert response.status_code == 202, response.text
            step = response.json()["data"]
            task = reports.running.get(UUID(step["id"]))
            if task:
                await asyncio.wait_for(task, 10)
            path = _url(s, f"/sessions/{session['id']}/steps/{step['id']}")
            saved_steps.append((await client.get(path)).json()["data"])
        correct = saved_steps[0]
        check = correct["report"]["blocks"][0]["verification"]
        assert any(c["code"] == "output" and c["status"] == "pass" for c in check["checks"])
        assert check["status"] == "unverified" and correct["provenance"]["used_sources"] is None
        assert all(label in sent[0]["question"] for label in [f"{first}:", f"{second}:"])
        assert all(
            step["outcome"] == "insufficient_evidence" and step["report"] is None
            for step in saved_steps[1:]
        )
        history = (await client.get(_url(s, f"/sessions/{session['id']}"))).json()["data"]["steps"]
        assert history[0]["report"]["blocks"][0]["verification"] == check
